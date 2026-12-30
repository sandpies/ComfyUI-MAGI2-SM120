"""MAGI-MQ on the card: a head's packed weights are unpacked a block of experts at a time and multiplied in bfloat16.
Values are never rounded to 8 bits here, neither the picture's nor the sound's.

    weight = table[code] * group scale * row scale, in a basis rotated by a Hadamard matrix of 256
    code   = two bits, then one plane each for the third, fourth and fifth bit (an expert may lack a plane)"""
from __future__ import annotations

import torch

import gpu_code
from expert_files import EXPERTS, INNER, V2, WIDTH
from gpu_code import tl

BLOCK = 64  # experts unpacked at a time: 384 MiB
ROUTES = 65536  # token-expert pairs multiplied at a time: 512 MiB for gate and up
LONG_FILM = 150_000  # tokens; from here half as many at a time: 8% slower, but the card needs the room
TOP_BYTE = 56  # 1.0 as an 8-bit float; a stored nibble counts down from it
_TYPES = {"uint8": torch.uint8, "int32": torch.int32, "float16": torch.float16, "float32": torch.float32, "float8_e4m3fn": torch.float8_e4m3fn}


@gpu_code.jit
def _mmq_unpack_kernel(
    OUT, BASE, HI, R1, R2,  # [experts, rows, width] bf16; planes of bytes, lowest bits first
    HI_AT, R1_AT, R2_AT,  # [experts] which row of the plane, -1 = this expert has none
    REL, CH, LUT,  # [experts, rows, width / GROUP] bf16, [experts, rows] fp32, [experts, 32] fp32
    ROWS, WIDTH: tl.constexpr, GROUP: tl.constexpr, SPAN: tl.constexpr,
):  # fmt: skip
    """One program unpacks SPAN weights of one row."""
    e = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    part = tl.program_id(2).to(tl.int64)
    first = row * WIDTH + part * SPAN
    two = tl.load(BASE + e * (ROWS * WIDTH // 4) + first // 4 + tl.arange(0, SPAN // 4)).to(tl.int32)
    q = tl.reshape((two[:, None] >> (tl.arange(0, 4) * 2)[None, :]) & 3, (SPAN,))
    byte = first // 8 + tl.arange(0, SPAN // 8)
    bit = tl.arange(0, 8)[None, :]
    plane = ROWS * WIDTH // 8
    at = tl.load(HI_AT + e).to(tl.int64)
    one = tl.load(HI + at * plane + byte, mask=at >= 0, other=0).to(tl.int32)
    q = q | (tl.reshape((one[:, None] >> bit) & 1, (SPAN,)) << 2)
    at = tl.load(R1_AT + e).to(tl.int64)
    one = tl.load(R1 + at * plane + byte, mask=at >= 0, other=0).to(tl.int32)
    q = tl.where(at >= 0, (q << 1) | tl.reshape((one[:, None] >> bit) & 1, (SPAN,)), q)
    at = tl.load(R2_AT + e).to(tl.int64)
    one = tl.load(R2 + at * plane + byte, mask=at >= 0, other=0).to(tl.int32)
    q = tl.where(at >= 0, (q << 1) | tl.reshape((one[:, None] >> bit) & 1, (SPAN,)), q)
    w = tl.load(LUT + e * 32 + q)
    rel = tl.load(REL + (e * ROWS + row) * (WIDTH // GROUP) + part * (SPAN // GROUP) + tl.arange(0, SPAN // GROUP)).to(tl.float32)
    rel = tl.reshape(tl.broadcast_to(rel[:, None], (SPAN // GROUP, GROUP)), (SPAN,))
    w = w * (rel * tl.load(CH + e * ROWS + row))
    tl.store(OUT + e * ROWS * WIDTH + first + tl.arange(0, SPAN), w.to(tl.bfloat16))


def hadamard(device) -> torch.Tensor:
    h = torch.ones(1, 1, device=device)
    for _ in range(8):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    return h / 16


def fields(header: dict, block: torch.Tensor) -> dict[str, torch.Tensor]:
    out = {}
    for name, (offset, length, shape, kind) in header["layout"].items():
        if kind in _TYPES:
            out[name] = block[offset : offset + length].view(_TYPES[kind]).view(shape)
    return out


def group_scales(f: dict, name: str, schema: str, part: slice) -> torch.Tensor:
    """The group scales of some experts as bf16 (every 8-bit float fits exactly): [experts, everything]."""
    if schema != V2:
        return f[f"{name}_s_rel"][part].flatten(1).to(torch.bfloat16)
    nib = f[f"{name}_s_nib"][part]
    u8 = TOP_BYTE - torch.stack([nib & 15, nib >> 4], dim=-1).flatten(1)
    at = f[f"{name}_s_raw_idx"][part].long()
    u8 = torch.where((at >= 0)[:, None], f[f"{name}_s_raw"][at.clamp_min(0)], u8)  # no question to the card, so no wait
    return u8.view(torch.float8_e4m3fn).to(torch.bfloat16)


class Unpacker:
    """Fixed room for one block of experts, used again for every head."""

    def __init__(self, device):
        self.h = hadamard(device).to(torch.bfloat16)
        self.gate_up = torch.empty((BLOCK, 2 * INNER, WIDTH), dtype=torch.bfloat16, device=device)
        self.down = torch.empty((BLOCK, WIDTH, INNER), dtype=torch.bfloat16, device=device)
        self.half = torch.empty((BLOCK, WIDTH * INNER), dtype=torch.bfloat16, device=device)

    def _unpack(self, out, base, hi, r1, r2, hi_at, r1_at, r2_at, rel, ch, lut, rows: int, width: int, group: int) -> None:
        span = 512
        _mmq_unpack_kernel[(out.shape[0], rows, width // span)](
            out, base, hi, r1, r2, hi_at, r1_at, r2_at, rel, ch, lut, rows, WIDTH=width, GROUP=group, SPAN=span, num_warps=4)  # fmt: skip

    def block(self, header: dict, f: dict, first: int) -> tuple[torch.Tensor, torch.Tensor]:
        """gate|up [64, 4096, 512], still rotated (the input is rotated to match), and down [64, 512, 2048], rotated back."""
        part, gs, schema = slice(first, first + BLOCK), header["gs"], header["schema"]
        n = f["gu_base_2b"][part].shape[0]
        rel, ch = group_scales(f, "gu", schema, part), f["gu_s_ch"][part].float()
        # Gate and up lie one after the other, in the file and in the room: to the kernel they are twice as many experts.
        self._unpack(
            self.gate_up[:n].view(2 * n, -1), f["gu_base_2b"][part], f["gu_base_hi1b"], f["gu_ref1"], f["gu_ref2"],
            *(f[f"gu_{p}_idx"][part] for p in ("hi1b", "ref1", "ref2")), rel, ch, f["gu_lut"][part], INNER, WIDTH, gs)  # fmt: skip
        lut = f["dn_lut"][part]
        lut = torch.cat([lut, lut.new_zeros(n, 32 - lut.shape[1])], 1) if lut.shape[1] < 32 else lut
        none = torch.full((n,), -1, dtype=torch.int32, device=lut.device)
        self._unpack(
            self.half[:n], f["dn_base_2b"][part], f["dn_base_hi1b"], f["dn_ref1"], f["dn_ref1"],
            f["dn_hi1b_idx"][part], f["dn_ref1_idx"][part], none,
            group_scales(f, "dn", schema, part), f["dn_s_ch"][part].float(), lut, WIDTH, INNER, gs)  # fmt: skip
        torch.matmul(self.half[:n].view(n, -1, 256), self.h, out=self.down[:n].view(n, -1, 256))
        return self.gate_up[:n], self.down[:n]


def experts(header: dict, block, room: Unpacker, act, x, ids, share) -> torch.Tensor:
    f = fields(header, block)
    return multiply(lambda first: room.block(header, f, first), room.h, act, x, ids, share)


def multiply(block_of, h, act, x, ids, share) -> torch.Tensor:
    """x [n, 512] bf16, ids and share [n, 8] -> the weighted sum of each token's experts, [n, 512] float32.
    block_of(first) gives BLOCK experts: gate|up still rotated by h, down rotated back."""
    n, k = ids.shape
    x = torch.matmul(x.view(n, -1, 256), h).view(n, WIDTH)
    flat, order = ids.flatten().sort(stable=True)
    token, weight = order // k, share.flatten()[order].float()
    ends = torch.searchsorted(flat, torch.arange(EXPERTS, device=x.device, dtype=flat.dtype), right=True)
    known = [0, *ends.tolist()]  # the one wait for the card per head
    out = torch.zeros((n, WIDTH), dtype=torch.float32, device=x.device)
    size = ROUTES if n < LONG_FILM else ROUTES // 2
    for first in range(0, EXPERTS, BLOCK):
        a, b = known[first], known[first + BLOCK]
        if a == b:
            continue
        gate_up, down = block_of(first)
        for st in range(a, b, size):
            ed = min(b, st + size)
            to = (ends[first : first + BLOCK].clamp(st, ed) - st).to(torch.int32)  # where each expert ends in this piece
            t = token[st:ed]
            hidden = act(torch._grouped_mm(x[t], gate_up.transpose(1, 2), offs=to))
            y = torch._grouped_mm(hidden, down.transpose(1, 2), offs=to)
            out.index_add_(0, t, y.float().mul_(weight[st:ed, None]))
            del hidden, y
    return out
