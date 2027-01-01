"""The 27B text encoder, read from the SSD layer by layer while it runs. It is used once per prompt, so nothing is
gained by holding its 52 GB in RAM: about 5 GB of GPU memory and 3 GB of RAM are enough, and accelerate is not needed.

It opens three kinds of files: the original (BF16), Qwen's own FP8, and the smaller ones made for ComfyUI (4 or 8 bits,
"comfy_quant"). Smaller ones are turned back into BF16 on the card, one layer at a time: the model itself runs as always."""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
import struct

import numpy as np
import torch

import magi2_winio as wio
from model_check import FOLDERS, files_missing, folder_of  # noqa: F401

_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn, "I8": torch.int8, "U8": torch.uint8}
_PARTS = ("comfy_quant", "weight_scale", "weight_scale_inv", "weight_s_rel", "weight_s_channel", "weight_codebook")  # what may lie next to a weight
_ROWS = 4096  # of a weight at a time while it is rebuilt
_GAP = 1 << 20  # read over small holes instead of starting a new read


def packing(folder: str) -> str:
    """How the weights are packed, for the key of finished prompts: another text encoder gives slightly other prompts."""
    where = _Files(folder).where
    return "comfy_quant" if any(n.endswith(".comfy_quant") for n in where) else "fp8" if any(n.endswith(".weight_scale_inv") for n in where) else ""


class _Files:
    """Where every weight is: file, position, shape."""

    def __init__(self, folder: str):
        index = os.path.join(folder, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, encoding="utf-8") as f:
                files = set(json.load(f)["weight_map"].values())
        else:
            files = {f for f in os.listdir(folder) if f.endswith(".safetensors")}
        if not files:
            raise FileNotFoundError(f"No text encoder in {folder}")
        self.where = {}
        for file in sorted(files):
            path = os.path.join(folder, file)
            with open(path, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(size))
            for name, info in header.items():
                if name != "__metadata__":
                    first, last = info["data_offsets"]
                    self.where[name] = (path, 8 + size + first, last - first, _DTYPES[info["dtype"]], info["shape"])

    def with_parts(self, names) -> list[str]:
        """These weights and what is needed to rebuild them."""
        return [n for name in names for n in (name, *self.parts(name).values())]

    def parts(self, name: str) -> dict[str, str]:
        owner = name.rpartition(".")[0]
        return {p: f"{owner}.{p}" for p in _PARTS if f"{owner}.{p}" in self.where} if name.endswith(".weight") else {}

    def runs(self, names) -> list[tuple[str, int, int, list[str]]]:
        """Weights that lie next to each other, as one read each: (file, start on a 4 KB border, bytes, names)."""
        out = []
        for name in sorted(names, key=lambda n: self.where[n][:2]):
            path, at, size, *_ = self.where[name]
            if out and out[-1][0] == path and at - (out[-1][1] + out[-1][2]) <= _GAP:
                _, start, _, members = out[-1]
                out[-1] = (path, start, at + size - start, [*members, name])
            else:
                start = at // 4096 * 4096
                out.append((path, start, at + size - start, [name]))
        return out


def _hadamard(size: int, device) -> torch.Tensor:
    four = torch.tensor([[1.0, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], device=device)
    h = four
    while h.shape[0] < size:
        h = torch.kron(h, four)
    if h.shape[0] != size:
        raise ValueError(f"The text encoder turns its weights in groups of {size}, which this version does not know")
    return h / size**0.5


def rebuild(weight: torch.Tensor, parts: dict[str, torch.Tensor], dtype=torch.bfloat16) -> torch.Tensor:
    """A weight as the model wants it. weight and parts on one device."""
    if "weight_scale_inv" in parts:  # Qwen's FP8: one scale for every block of 128 x 128
        scale = parts["weight_scale_inv"].float()
        if scale.ndim < 2:
            return (weight.float() * scale.reshape(-1, *[1] * (weight.ndim - 1))).to(dtype)
        high, wide = (-(-n // m) for n, m in zip(weight.shape, scale.shape))
        out = torch.empty(weight.shape, dtype=dtype, device=weight.device)
        for i in range(scale.shape[0]):
            rows = slice(i * high, (i + 1) * high)
            out[rows] = (weight[rows].float() * scale[i].repeat_interleave(wide)[: weight.shape[1]]).to(dtype)
        return out
    about = json.loads(bytes(parts["comfy_quant"].tolist()))
    kind, turned = about.get("format"), int(about.get("convrot_groupsize") or 0)
    if about.get("convrot") and not turned:
        turned = 256
    if kind == "asym_w4a8_int8" and "weight_codebook" in parts:
        fine, coarse, values = parts["weight_s_rel"].float(), parts["weight_s_channel"].float().view(-1, 1), parts["weight_codebook"].float()
        group = int(about["group_size"])
    elif kind == "int8_tensorwise":
        coarse = parts["weight_scale"].float().view(-1, 1)
    else:
        raise ValueError(f"This text encoder is packed as {kind}. The original, Qwen's FP8 and the ComfyUI files in W4A8 or INT8 can be used.")
    width = weight.shape[1] * (2 if kind == "asym_w4a8_int8" else 1)
    back = _hadamard(turned, weight.device) if turned else None
    out = torch.empty((weight.shape[0], width), dtype=dtype, device=weight.device)
    for a in range(0, weight.shape[0], _ROWS):
        rows = slice(a, a + _ROWS)
        w = weight[rows]
        if kind == "asym_w4a8_int8":  # two codes in a byte, the first in the lower half
            code = w.view(torch.uint8).int()
            w = values[torch.stack((code & 15, code >> 4), -1).flatten(1)].view(len(w), -1, group) * fine[rows, :, None]
            w = w.flatten(1).round().clamp(-127, 127)
        w = w.float() * (coarse[rows] if coarse.shape[0] > 1 else coarse)
        out[rows] = ((w.view(-1, turned) @ back).view(len(w), width) if turned else w).to(dtype)
    return out


def _room(runs) -> int:
    return sum((size // 4096 + 2) * 4096 for _, _, size, _ in runs)


class StreamedEncoder:
    """Wraps a model whose weights are still "meta": every layer gets its weights just before it runs, the next one is
    read meanwhile, and the weights are dropped right after."""

    def __init__(self, model, folder: str, layers, prefix: str = "model.", device="cuda"):
        self.model, self.device, self.files = model, torch.device(device), _Files(folder)
        name_of = {m: n for n, m in model.named_modules()}
        self.prefix, self.layers, self.names = prefix, list(layers), [name_of[layer] for layer in layers]
        inside = tuple(n + "." for n in self.names)
        always = [n for n, _ in model.named_parameters() if not n.startswith(inside)]
        persistent = set(model.state_dict())
        self.of_layer = [[f"{n}.{k}" for k in layer.state_dict()] for n, layer in zip(self.names, self.layers)]
        always += [n for n, _ in model.named_buffers() if n in persistent and not n.startswith(inside)]
        lost = [prefix + n for n in [*always, *sum(self.of_layer, [])] if prefix + n not in self.files.where]
        if lost:
            raise RuntimeError(f"The text encoder folder is not complete: {folder} has no {lost[0]} ({len(lost)} missing)")
        self.plans = [self.files.runs(self.files.with_parts([prefix + n for n in names])) for names in self.of_layer]
        first = self.files.runs(self.files.with_parts([prefix + n for n in always]))
        self.buffers = [wio.AlignedHostBuffer(max(map(_room, self.plans))) for _ in range(2)]
        self.reader = ThreadPoolExecutor(max_workers=1)
        self.pending = {}
        self.hooks = []
        try:
            big = wio.AlignedHostBuffer(_room(first))
            try:
                self._place(self._read(first, big))
            finally:
                big.close()
            for i, layer in enumerate(self.layers):
                self.hooks.append(layer.register_forward_pre_hook(lambda *_, i=i: self._bring(i)))
                self.hooks.append(layer.register_forward_hook(lambda *_, i=i: self._drop(i)))
        except BaseException:
            self.close()
            raise

    def _read(self, runs, buffer) -> dict:
        memory = torch.from_numpy(np.ctypeslib.as_array((ctypes.c_uint8 * buffer.size).from_address(buffer.ptr)))
        out, at = {}, 0
        for path, start, size, members in runs:
            wio.read_unbuffered_overlapped(path, start, size, buffer.ptr + at, chunk_bytes=8 * 1024 * 1024, qd=8)
            for name in members:
                _, begin, length, dtype, shape = self.files.where[name]
                raw = memory[at + begin - start : at + begin - start + length]
                # headers may leave a weight on an odd byte: then it cannot be viewed in place
                out[name] = (raw if (at + begin - start) % 4 == 0 else raw.clone()).view(dtype).view(shape)
            at += (size // 4096 + 2) * 4096
        return out

    def _place(self, tensors: dict) -> None:
        for name, host in tensors.items():
            if name.endswith(_PARTS):
                continue
            owner, _, leaf = name[len(self.prefix) :].rpartition(".")
            module = self.model.get_submodule(owner)
            old = module._parameters.get(leaf, module._buffers.get(leaf))
            new = host.to(self.device, copy=True)  # a copy always: the buffer is used again for a later layer
            parts = {p: tensors[n].to(self.device, copy=True) for p, n in self.files.parts(name).items()}
            new = rebuild(new, parts, old.dtype) if parts else new.to(old.dtype)
            if new.shape != old.shape:
                raise RuntimeError(f"The text encoder's {name} has the shape {tuple(new.shape)}, not {tuple(old.shape)}")
            if leaf in module._parameters:
                module._parameters[leaf] = torch.nn.Parameter(new, requires_grad=False)
            else:
                module._buffers[leaf] = new

    def _ask(self, i: int) -> None:
        if i < len(self.plans) and i not in self.pending:
            self.pending[i] = self.reader.submit(self._read, self.plans[i], self.buffers[i % 2])

    def _bring(self, i: int) -> None:
        for old in [k for k in self.pending if k != i]:  # started again from the front: let the old read end first
            self.pending.pop(old).result()
        self._ask(i)
        self._place(self.pending.pop(i).result())
        self._ask(i + 1)

    def _drop(self, i: int) -> None:
        for module in self.layers[i].modules():
            for store in (module._parameters, module._buffers):
                for leaf, t in store.items():
                    if t is not None and leaf not in module._non_persistent_buffers_set:
                        empty = torch.empty_like(t, device="meta")
                        store[leaf] = torch.nn.Parameter(empty, requires_grad=False) if store is module._parameters else empty

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.reader.shutdown(wait=True)
        for buffer in self.buffers:
            buffer.close()
        self.hooks, self.buffers, self.pending = [], [], {}


def _attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """transformers' own "sdpa" without its enable_gqa: with it torch 2.13 falls back to the slow kernel, which holds the whole
    tokens x tokens table: 14.6 GiB at 8,000 tokens instead of 0.4, and out of memory with one large character sheet."""
    groups = getattr(module, "num_key_value_groups", 1)
    if groups > 1:
        key, value = (t.repeat_interleave(groups, dim=1) for t in (key, value))
    causal = getattr(module, "is_causal", True) if is_causal is None else is_causal
    out = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=dropout, scale=scaling, is_causal=bool(causal and attention_mask is None and query.shape[2] > 1))
    return out.transpose(1, 2).contiguous(), None


def open_encoder(folder: str, device="cuda") -> StreamedEncoder:
    from transformers import AttentionInterface, AutoConfig, Qwen3_5Model
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register("magi2_sdpa", _attention)  # a name of our own: other nodes keep theirs
    AttentionMaskInterface.register("magi2_sdpa", sdpa_mask)
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    config._attn_implementation = "magi2_sdpa"
    before = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            model = Qwen3_5Model(config)
    finally:
        torch.set_default_dtype(before)
    model.eval().requires_grad_(False)
    # The rotary tables are not in the files: build those small modules again, with real numbers.
    persistent = collections.ChainMap(model.state_dict())
    for name, _ in list(model.named_buffers()):
        owner, _, leaf = name.rpartition(".")
        module = model.get_submodule(owner)
        if name in persistent or not module._buffers[leaf].is_meta:
            continue
        real = type(module)(module.config) if hasattr(module, "config") else type(module)(module.dim, module.theta)
        parent, _, child = owner.rpartition(".")
        setattr(model.get_submodule(parent), child, real.to(device))
    return StreamedEncoder(model, folder, model.language_model.layers, device=device)
