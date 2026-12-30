"""The two large GPU kernels of FlashInfer 0.7.8 (Apache-2.0) that this model needs, started from compiled files:
block-sparse attention (SAGE, 64-token blocks) and the NVFP4 expert layer. Neither FlashInfer nor CUTLASS is needed.
The argument blocks below follow what FlashInfer passes; dev/check_flash.py compares both."""
from __future__ import annotations

import struct

import torch

import gpu_code
from gpu_code import texture

_ATTENTION = {
    False: gpu_code.Program("attention.cubin", 41088, 128),
    True: gpu_code.Program("attention_short_block.cubin", 41088, 128),
}
# rows per tile -> kernel
_EXPERTS = {
    16: gpu_code.Program("experts_16.cubin", 60416, 96),
    32: gpu_code.Program("experts_32.cubin", 65536, 160),
    64: gpu_code.Program("experts_64.cubin", 74752, 288),
    128: gpu_code.Program("experts_128.cubin", 91136, 160),
}


def _pack(parts: dict[int, bytes]) -> bytes:
    out = bytearray(max(at + len(b) for at, b in parts.items()))
    for at, b in parts.items():
        out[at : at + len(b)] = b
    return bytes(out)


def attention_block(q, k, v, q_scale, k_scale, v_scale, q2k, keep, out, lse, block_sizes=None) -> bytes:
    heads, rows, width = q.shape[1:]
    blocks, groups = k_scale.shape[2], q_scale.shape[2]
    p = [t.data_ptr() for t in (q, k, v, out)]
    size = rows * width
    parts = {
        0: struct.pack("<12i", rows, heads, 1, rows, 1, 1, rows, 1, 1, rows, heads, 1),
        48: struct.pack("<Q4i2q", lse.data_ptr(), rows, heads, 1, 0, rows, rows * heads),
        88: struct.pack("<Q4i2q", q_scale.data_ptr(), groups, heads, 1, 0, groups, groups * heads),
        128: struct.pack("<Q4i2q", k_scale.data_ptr(), blocks, 1, 1, 0, blocks, blocks),
        168: struct.pack("<Q2i2q", v_scale.data_ptr(), 1, 1, width, width),
        256: texture(p[0], 0, (width, rows, heads, 1), (width, size, size * heads), (128, 64), 3),
        384: texture(p[1], 0, (width, rows, 1, 1), (width, size, size), (128, 64), 3),
        512: texture(p[2], 0, (rows, width, 1, 1), (rows, size, size), (64, 128), 2),
        640: texture(p[3], 9, (width, rows, heads, 1), (2 * width, 2 * size, 2 * size * heads), (64, 64), 3),
        768: struct.pack("<Q4i3q", q2k.data_ptr(), keep, blocks, heads, 1, keep, keep * blocks, keep * blocks * heads),
        816: struct.pack("<i", keep),
    }
    # softmax scale 1/sqrt(128), times log2(e) as the kernel works with powers of two
    scale = bytes.fromhex("ee93023e")
    if block_sizes is None:
        parts[820] = scale
    else:
        parts[824] = struct.pack("<Q2i", block_sizes.data_ptr(), blocks, 0)
        parts[840] = scale
    return _pack(parts)


def attention(q, k, v, q_scale, k_scale, v_scale, q2k, keep: int, block_sizes=None):
    """q [1, 8, S, 128] int8, k [1, 1, S, 128] int8, v [1, 1, 128, S] fp8, S a multiple of 64.
    q2k [1, 8, S/64, keep] int32: which key blocks each query block sees. Returns (out bf16, log-sum-exp fp32)."""
    batch, heads, rows, width = q.shape
    if batch != 1 or width != 128 or rows % 64 or k.shape != (1, 1, rows, 128) or v.shape != (1, 1, 128, rows):
        raise ValueError(f"attention: unexpected shapes {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}")
    if q2k.shape != (1, heads, rows // 64, keep) or q2k.dtype != torch.int32:
        raise ValueError(f"attention: unexpected block list {tuple(q2k.shape)} {q2k.dtype}")
    if not all(t.is_contiguous() for t in (q, k, v, q_scale, k_scale, v_scale, q2k)):
        raise ValueError("attention: inputs must be contiguous")
    out = torch.empty((1, heads, rows, 128), dtype=torch.bfloat16, device=q.device)
    lse = torch.empty((1, heads, rows), dtype=torch.float32, device=q.device)
    block = attention_block(q, k, v, q_scale, k_scale, v_scale, q2k, keep, out, lse, block_sizes)
    _ATTENTION[block_sizes is not None].launch((rows // 64, heads, 1), block)
    return out, lse


class _Room:
    """Working memory of the expert kernel for up to `rows` routed rows (a token counts once per expert it visits)."""

    def __init__(self, tile: int, rows: int, experts: int, width: int, inner: int, device):
        self.capacity, self.tile = rows, tile
        tiles = -(-rows // tile) + min(experts, rows) - 1
        self.rows = tiles * tile
        self.tasks = tiles * (inner // 128)
        self.atoms = -(-self.rows // 128)
        ints = lambda n: torch.zeros(n, dtype=torch.int32, device=device)  # noqa: E731
        self.packed = torch.empty(self.rows * width // 2, dtype=torch.uint8, device=device)
        self.scale = torch.empty(self.atoms * 128 * (width // 16), dtype=torch.uint8, device=device)
        self.counters = [ints(1) for _ in range(5)]  # barrier count and epoch, pair head, task head and tail
        self.task_expert, self.task_rows = ints(self.tasks), ints(self.tasks)
        self.counts, self.cursors, self.tile_base = ints(experts), ints(experts), ints(experts + 1)
        self.token = ints(self.rows)
        self.token_weight = torch.zeros(self.rows, dtype=torch.float32, device=device)


_ROOMS: dict[tuple, _Room] = {}


def forget_rooms() -> None:
    _ROOMS.clear()


def _tile(rows: int, experts: int) -> int:
    return 16 if rows < 15 * experts else 32 if rows < 48 * experts else 64 if rows < 96 * experts else 128


def experts_block(x, up, gate, up_gate_scale, down, down_scale, ids, share, in_scale, alpha1, alpha2, fc2_scale, out, room) -> bytes:
    tokens, width = x.shape
    n_experts, _, inner = down.shape
    inner *= 2
    routed, k16, n16 = ids.numel(), width // 16, inner // 16
    ptr = [t.data_ptr() for t in (x, ids, share)]
    parts = {
        0: struct.pack("<QqQqQq", ptr[0], tokens, ptr[1], routed, ptr[2], routed),
        48: struct.pack("<QqQq", room.packed.data_ptr(), room.packed.numel(), room.scale.data_ptr(), room.scale.numel()),
        80: struct.pack("<5Q", *[t.data_ptr() for t in room.counters]),
        120: struct.pack("<QqQq", room.task_expert.data_ptr(), room.tasks, room.task_rows.data_ptr(), room.tasks),
        192: texture(room.packed.data_ptr(), 13, (width, room.rows), (width // 2,), (128, 128), 2),
        320: struct.pack("<i", room.rows),
        384: texture(room.scale.data_ptr(), 1, (256, k16 // 4, room.atoms), (512, 128 * k16), (256, 2), 0),
        512: struct.pack("<i", room.atoms),
        1248: struct.pack("<Qi", room.counts.data_ptr(), inner // 128),
        1264: struct.pack("<2Q", room.cursors.data_ptr(), room.tile_base.data_ptr()),
        1280: struct.pack("<4Q", *[t.data_ptr() for t in (in_scale, alpha1, alpha2, fc2_scale)]),
        1312: struct.pack("<QqQqQq", out.data_ptr(), tokens, room.token.data_ptr(), room.rows, room.token_weight.data_ptr(), room.rows),
    }
    whole = 2 * inner * width // 2
    for at, first in ((576, gate), (704, up)):
        parts[at] = texture(first, 13, (width, inner, n_experts), (width // 2, whole), (128, 128), 2)
    parts[832] = texture(up_gate_scale.data_ptr(), 1, (256, k16 // 4, 2 * inner // 128, n_experts), (512, 128 * k16, 2 * inner * k16), (256, 2), 0)
    parts[960] = texture(down.data_ptr(), 13, (inner, width, n_experts), (inner // 2, width * inner // 2), (128, 128), 2)
    parts[1088] = texture(down_scale.data_ptr(), 1, (256, n16 // 4, width // 128, n_experts), (512, 128 * n16, width * n16), (256, 2), 0)
    return _pack(parts)


def up_first(gate_up_scale):
    """The scales of the gate and up rows, in the order the kernel wants (on disk the gate comes first)."""
    half = gate_up_scale.shape[1] // 2
    return torch.cat([gate_up_scale[:, half:], gate_up_scale[:, :half]], dim=1)


def experts(x, gate_up, up_gate_scale, down, down_scale, ids, share, in_scale, alpha1, alpha2, fc2_scale):
    """One head of the expert layer. x [N, 512] bf16; gate_up [E, 2 I, 256] and down [E, 512, I/2] packed 4-bit, the gate
    rows first; the scales in the swizzled order they have on disk, up_gate_scale after up_first(); ids / share [N, 8]; in_scale a scalar tensor."""
    n_experts, rows2, _ = gate_up.shape
    tokens, width = x.shape
    if not tokens:
        return torch.empty_like(x)
    if (n_experts, rows2, width, ids.shape[1]) != (256, 4096, 512, 8) or ids.dtype != torch.int32 or share.dtype != torch.float32:
        raise ValueError(f"experts: unexpected input {tuple(gate_up.shape)} {tuple(x.shape)} {tuple(ids.shape)} {ids.dtype}")
    half = rows2 // 2
    x, ids, share = x.contiguous(), ids.contiguous(), share.contiguous()
    if not all(t.is_contiguous() for t in (gate_up, up_gate_scale, down, down_scale)):
        raise ValueError("experts: weights must be contiguous")
    each = in_scale.to(torch.float32).reshape(1).expand(n_experts).contiguous()
    alpha1 = alpha1 * in_scale.to(torch.float32)
    routed = ids.numel()
    tile = _tile(routed, n_experts)
    room = _ROOMS.get((tile, x.device))
    if room is None or room.capacity < routed:
        room = _ROOMS[(tile, x.device)] = _Room(tile, routed, n_experts, width, half, x.device)
    out = torch.empty_like(x)
    gate = gate_up.data_ptr()
    up = gate + half * width // 2
    block = experts_block(x, up, gate, up_gate_scale, down, down_scale, ids, share, each, alpha1, alpha2, fc2_scale, out, room)
    workers = torch.cuda.get_device_properties(x.device).multi_processor_count
    _EXPERTS[tile].launch((1, 1, workers), block)
    return out
