"""The 27B text encoder, read from the SSD layer by layer while it runs. It is used once per prompt, so nothing is
gained by holding its 52 GB in RAM: about 5 GB of GPU memory and 3 GB of RAM are enough, and accelerate is not needed."""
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

_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
_GAP = 1 << 20  # read over small holes instead of starting a new read


class _Files:
    """Where every weight is: file, position, shape."""

    def __init__(self, folder: str):
        with open(os.path.join(folder, "model.safetensors.index.json"), encoding="utf-8") as f:
            names = json.load(f)["weight_map"]
        self.where = {}
        for file in sorted(set(names.values())):
            path = os.path.join(folder, file)
            with open(path, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(size))
            for name, info in header.items():
                if name != "__metadata__":
                    first, last = info["data_offsets"]
                    self.where[name] = (path, 8 + size + first, last - first, _DTYPES[info["dtype"]], info["shape"])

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
        self.plans = [self.files.runs([prefix + n for n in names]) for names in self.of_layer]
        first = self.files.runs([prefix + n for n in always])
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
            owner, _, leaf = name[len(self.prefix) :].rpartition(".")
            module = self.model.get_submodule(owner)
            old = module._parameters.get(leaf, module._buffers.get(leaf))
            new = host.to(self.device, copy=True).to(old.dtype)  # a copy always: the buffer is used again for a later layer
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


def open_encoder(folder: str, device="cuda") -> StreamedEncoder:
    from transformers import AutoConfig, Qwen3_5Model

    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    config._attn_implementation = "sdpa"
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
