"""The experts of the 36 routed layers behind one door. The engine routes and streams the same way for every format;
only the files (expert_files) and the product (here) differ.

    experts = open_experts(...); experts.start(); experts.layer(5, heads, rw, rb, video, sound, out, 32768)"""
from __future__ import annotations

import torch

import flash_kernels
import mmq_gpu
import packed_gpu
import triton_router
from expert_files import EXPERTS, MmqFiles, Nvfp4Files, PackedFiles
from expert_stream import ExpertStream

ROUTE_SCALE = 5.16
VERSION = 1  # raise it when a change here changes the picture


def _pieces(rows: torch.Tensor, size: int):
    for st in range(0, rows.numel(), size):
        yield rows[st : st + size]


class _Kind:
    def room_for(self, tokens: int) -> int:
        """Card memory a layer needs beyond what every format needs. Kept experts must leave it free."""
        return 0


class Nvfp4(_Kind):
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


class Mmq(_Kind):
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


class Packed(_Kind):
    """Our own packed weights with 8-bit inputs, scaled row by row, so picture and sound go through together."""

    name = "packed-fp8"
    PIECE = 16384  # tokens at a time

    def __init__(self, device, act):
        self.room = packed_gpu.Experts8(device)

    def room_for(self, tokens: int) -> int:
        return min(tokens, self.PIECE) * 64 * 1024

    def head(self, weights, heads, h, rw, rb, video, sound, out, chunk) -> None:
        w = self.room.weights(*weights)
        for rows in _pieces(torch.cat([video, sound]), min(chunk, self.PIECE)):
            x = heads[rows, h]
            ids, share = triton_router.triton_route_topk8(x, rw, rb, ROUTE_SCALE)
            out[rows, h] = packed_gpu.experts(w, x, ids, share).to(out.dtype)


KINDS = {"nvfp4": Nvfp4, "mmqgpu": Mmq, "packed": Packed}


class Experts:
    def __init__(self, files, stream: ExpertStream, act, device="cuda"):
        self.files, self.stream, self.kind = files, stream, KINDS[files.codec](device, act)

    def start(self) -> None:
        self.stream.start()

    def layer(self, layer: int, heads, rw, rb, video, sound, out, chunk: int) -> None:
        """heads and out: [tokens, 16, 512]. video and sound: which tokens (text goes with sound)."""
        for unit, block in self.stream.layer(layer):
            for h, weights in self.files.heads(layer, unit, block):
                self.kind.head(weights, heads, h, rw[h], rb[h], video, sound, out, chunk)

    def close(self) -> None:
        self.stream.close()
        self.kind = None


def identity(files) -> dict:
    """Everything about the experts that changes the picture. A saved draft or film is only used again if all of it matches."""
    return {**files.identity(), "backend": f"{KINDS[files.codec].name}/{VERSION}"}
