"""The experts of the 36 routed layers behind one door. The engine routes and streams the same way for every format;
only the files (expert_files) and the product (here) differ.

    experts = open_experts(...); experts.start(); experts.layer(5, heads, rw, rb, video, sound, out, 32768)"""
from __future__ import annotations

import numpy as np
import torch

import flash_kernels
import mmq_gpu
import packed_gpu
import triton_router
from expert_files import EXPERTS, HEADS, MmqFiles, Nvfp4Files, PackedFiles, PairedFiles
from expert_stream import ExpertStream

ROUTE_SCALE = 5.16
VERSION = 1  # raise it when a change here changes the picture


def _pieces(rows: torch.Tensor, size: int):
    for st in range(0, rows.numel(), size):
        yield rows[st : st + size]


class Nvfp4:
    """NVFP4 weights with 4-bit inputs (W4A4). Sound gets its own input scale: it is much louder or softer than the picture."""

    name = "nvfp4-fp8"

    def __init__(self, device, act):
        self.weigh = [torch.full((EXPERTS,), v, device=device, dtype=torch.float32) for v in (1 / 1024, 1 / 1024, 1.0)]
        self.one = torch.ones((), device=device, dtype=torch.float32)

    def head(self, weights, heads, h, rw, rb, video, sound, out, chunk) -> None:
        gate_up, scale, down, down_scale = weights
        w = (gate_up, flash_kernels.up_first(scale), down, down_scale)

        def run(rows, own_scale):
            x = heads[rows, h]
            ids, share = triton_router.triton_route_topk8(x, rw, rb, ROUTE_SCALE)
            scale = (x.float().abs().amax().clamp_min(1e-6) / (448.0 * 6.0)).to(torch.float32) if own_scale else self.one
            out[rows, h] = flash_kernels.experts(x, *w, ids, share, scale, *self.weigh)

        for rows in _pieces(video, chunk):
            run(rows, False)
        if sound.numel():
            run(sound, True)


class Mmq:
    """MAGI-MQ weights with bfloat16 inputs, so picture and sound need no input scale and go through together."""

    name = "mmq-bf16"

    def __init__(self, device, act):
        self.room, self.act = mmq_gpu.Unpacker(device), act

    def head(self, weights, heads, h, rw, rb, video, sound, out, chunk) -> None:
        rows = torch.cat([video, sound])
        x = heads[rows, h]
        routed = [triton_router.triton_route_topk8(p, rw, rb, ROUTE_SCALE) for p in x.split(chunk)]
        ids, share = (torch.cat(t) for t in zip(*routed))
        out[rows, h] = mmq_gpu.experts(*weights, self.room, self.act, x, ids, share).to(out.dtype)


class Packed:
    """Our own packed weights and inputs in 8 bits, scaled row by row, so picture and sound go through together."""

    name = "packed-int8"

    def __init__(self, device, act):
        # Tokens at a time. Larger pieces are a little faster and take more card memory.
        self.PIECE = 65536 if torch.cuda.get_device_properties(device).total_memory > 20 * 1024**3 else 16384
        self.room = packed_gpu.Experts8(device, self.PIECE)

    def head(self, weights, heads, h, rw, rb, video, sound, out, chunk) -> None:
        self.films(weights, h, [(heads, rw, rb, video, sound, out)], chunk)

    def films(self, weights, h, films, chunk) -> None:
        w = self.room.weights(*weights)  # once for all films
        for heads, rw, rb, video, sound, out in films:
            self._film(w, heads, h, rw, rb, video, sound, out, chunk)

    def _film(self, w, heads, h, rw, rb, video, sound, out, chunk) -> None:
        for rows in _pieces(torch.cat([video, sound]), min(chunk, self.PIECE)):
            x = heads[rows, h]
            ids, share = triton_router.triton_route_topk8(x, rw, rb, ROUTE_SCALE)
            out[rows, h] = self.room.experts(w, x, ids, share).to(out.dtype)


class Paired(Packed):
    """Packed experts in two copies: the good one of an expert is only read when it was busy in the step before."""

    name = "paired-int8"

    def __init__(self, device, act):
        super().__init__(device, act)
        self.last, self.now, self.did = {}, {}, torch.empty((self.PIECE, 8), dtype=torch.float32, device=device)

    def begin(self, files, first: bool) -> None:
        """Before the reads of a step are lined up. A step that broke off says nothing about the experts and is not counted."""
        if len(self.now) == len(files.layers) * HEADS:
            keys = list(self.now)
            did = torch.stack([self.now[k] for k in keys]).cpu().double().numpy()  # [layers * heads, picture | sound | text, experts]
            part = (did / np.maximum(did.sum(2, keepdims=True), 1)).sum(1)  # picture, sound and text count the same
            order = np.argsort(-part, axis=1, kind="stable")[:, : files.busy]
            busy = np.zeros(part.shape, bool)
            np.put_along_axis(busy, order, True, 1)
            self.last = dict(zip(keys, busy))
        self.now = {}
        files.begin(None if first or not self.last else self.last)

    def layer(self, layer: int, sound_tokens: int) -> None:
        self.at, self.sound_tokens = layer, sound_tokens

    def head(self, weights, heads, h, rw, rb, video, sound, out, chunk) -> None:
        w = self.room.paired(*weights)
        total = torch.zeros(3 * EXPERTS, dtype=torch.int64, device=heads.device)
        kinds = ((video, 0), (sound[: self.sound_tokens], 1), (sound[self.sound_tokens :], 2))
        for rows, kind in ((r, kind) for tokens, kind in kinds if tokens.numel() for r in _pieces(tokens, min(chunk, self.PIECE))):
            x, did = heads[rows, h], self.did[: rows.numel()]
            ids, share = triton_router.triton_route_topk8(x, rw, rb, ROUTE_SCALE)
            out[rows, h] = self.room.experts(w, x, ids, share, did).to(out.dtype)
            # Whole numbers add up to the same sum in any order, so the same film is drawn the same way again.
            total.index_add_(0, (ids.long() + kind * EXPERTS).view(-1), (did.double() * 2**20).clamp_max_(2.0**40).long().view(-1))
        self.now[self.at, h] = total.view(3, EXPERTS)


KINDS = {"nvfp4": Nvfp4, "mmqgpu": Mmq, "packed": Packed, "paired": Paired}


class Experts:
    def __init__(self, files, stream: ExpertStream, act, device="cuda"):
        self.files, self.stream, self.kind = files, stream, KINDS[files.codec](device, act)

    def start(self, first: bool = False) -> None:
        """first: the first step of a film."""
        if self.files.codec == "paired":
            self.kind.begin(self.files, first)
        self.stream.start()

    def layer(self, layer: int, heads, rw, rb, video, sound, out, chunk: int, sound_tokens: int = 0) -> None:
        """heads and out: [tokens, 16, 512]. video and sound: which tokens (text goes with sound, after the first ``sound_tokens``)."""
        if self.files.codec == "paired":
            self.kind.layer(layer, sound_tokens)
        for unit, block in self.stream.layer(layer):
            for h, weights in self.files.heads(layer, unit, block):
                self.kind.head(weights, heads, h, rw[h], rb[h], video, sound, out, chunk)

    def together(self, layer: int, films, chunk: int) -> None:
        """One layer for several films, each (heads, rw, rb, video, sound, out): every unit is read and unpacked once."""
        for unit, block in self.stream.layer(layer):
            for h, weights in self.files.heads(layer, unit, block):
                mine = [(heads, rw[h], rb[h], video, sound, out) for heads, rw, rb, video, sound, out in films]
                if hasattr(self.kind, "films"):
                    self.kind.films(weights, h, mine, chunk)
                else:
                    for heads, r, b, video, sound, out in mine:
                        self.kind.head(weights, heads, h, r, b, video, sound, out, chunk)

    def close(self) -> None:
        self.stream.close()
        self.kind = None


def identity(files) -> dict:
    """Everything about the experts that changes the picture. A saved draft or film is only used again if all of it matches."""
    return {**files.identity(), "backend": f"{KINDS[files.codec].name}/{VERSION}"}
