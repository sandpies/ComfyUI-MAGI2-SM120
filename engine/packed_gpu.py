"""Our packed experts on the card, multiplied in 8-bit floats. Those hold every value (-15 to 15) exactly; only the inputs are rounded,
each row by its own largest value, after the rotation has spread it evenly.
The unpacker is compiled by the graphics driver's own compiler, so nobody needs a C++ one.

    weight = (value - 15) * scale, in a basis rotated by a Hadamard matrix of 256
    value  = a code of 1 to 12 bits; 1024 values to a block, every block starts at a 32-bit word"""
from __future__ import annotations

import gpu_code
import torch
from expert_files import EXPERTS, INNER, WIDTH
from gpu_code import tl

PEEK, SPAN = 12, 1024  # bits looked up at a time, values in a block
TILE = 64  # rows of one expert multiplied at a time
ROUTES = 8
_TYPES = {"U8": torch.uint8, "U16": torch.uint16, "U32": torch.uint32, "F32": torch.float32}
_SOURCE = r"""
extern "C" __global__ void unpack(const unsigned int* words, const unsigned int* start, const unsigned long long* table, unsigned char* out, int blocks) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= blocks) return;
  const unsigned int* w = words + start[b];
  unsigned long long buf = ((unsigned long long)w[0] << 32) | w[1];
  w += 2;
  int have = 64, i = 0, held = 0;
  unsigned int hold = 0, *o = (unsigned int*)(out + (size_t)b * 1024);
  while (i < 1024) {
    unsigned long long t = table[buf >> 52];  // up to five values: how many bits, how many values, then 8 bits each
    int used = t & 15, got = (t >> 4) & 15;
    buf <<= used; have -= used;
    if (have <= 32) { buf |= (unsigned long long)(*w++) << (32 - have); have += 32; }
    t >>= 8;
    for (int k = 0; k < got && i < 1024; k++, i++, t >>= 8) {
      hold |= (unsigned int)(t & 255) << (8 * held);
      if (++held == 4) { *o++ = hold; hold = 0; held = 0; }
    }
  }
}"""
_kernel = None


def _codes(lengths: list[int]) -> list[int]:
    """Canonical codes, first bit highest."""
    out, code, last = [0] * len(lengths), 0, 0
    for i in sorted(range(len(lengths)), key=lambda i: (lengths[i], i)):
        code <<= lengths[i] - last
        out[i], last = code, lengths[i]
        code += 1
    return out


def table(lengths: list[int]) -> torch.Tensor:
    """For every next 12 bits: bits used | how many values << 4 | the values from bit 8 on, as 8-bit floats."""
    floats = torch.arange(-15.0, 16.0).to(torch.float8_e4m3fn).view(torch.uint8).tolist()
    first = [None] * (1 << PEEK)
    for i, (code, n) in enumerate(zip(_codes(lengths), lengths)):
        first[code << (PEEK - n) : (code + 1) << (PEEK - n)] = [(i, n)] * (1 << (PEEK - n))
    if None in first or len(first) != 1 << PEEK:
        raise ValueError("damaged code table")
    out = []
    for z in range(1 << PEEK):
        used = got = value = 0
        while got < 5:
            i, n = first[(z << used) & ((1 << PEEK) - 1)]
            if used + n > PEEK:
                break
            value |= floats[i] << (8 + 8 * got)
            used, got = used + n, got + 1
        out.append(value | got << 4 | used)
    return torch.tensor(out, dtype=torch.int64)


@gpu_code.jit
def _packed_rotate_kernel(inp, out, scales, WIDTH: tl.constexpr):
    r = tl.program_id(0)
    j = r * WIDTH + tl.arange(0, WIDTH)
    x = tl.load(inp + j).to(tl.float32)
    for b in tl.static_range(8):
        y = tl.reshape(x, (WIDTH // (2 << b), 2, 1 << b))
        a, c = tl.split(tl.permute(y, (0, 2, 1)))
        x = tl.reshape(tl.permute(tl.join(a + c, a - c), (0, 2, 1)), (WIDTH,))
    z = x * 0.0625
    s = tl.maximum(tl.max(tl.abs(z), axis=0), 1e-12) / 448.0
    tl.store(out + j, tl.clamp(z / s, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(scales + r, s)

@gpu_code.jit
def _packed_gate_up_kernel(x, w, sa, sb, te, lo, hi, out, M: tl.constexpr, N: tl.constexpr):
    t = tl.program_id(0)
    e = tl.load(te + t).to(tl.int64)
    i = tl.load(lo + t) + tl.arange(0, M)
    mask = i < tl.load(hi + t)
    j = tl.program_id(1) * N + tl.arange(0, N)
    g = tl.zeros((M, N), tl.float32)
    u = tl.zeros((M, N), tl.float32)
    for c in range(0, 8):
        k = c * 64 + tl.arange(0, 64)
        a = tl.load(x + i[:, None] * 512 + k[None, :], mask=mask[:, None], other=0.0)
        b = w + (e * 4096 + j[:, None]) * 512 + k[None, :]
        s = sb + (e * 4096 + j) * 8 + c
        g += tl.dot(a, tl.trans(tl.load(b))) * tl.load(s)[None, :]
        u += tl.dot(a, tl.trans(tl.load(b + 2048 * 512))) * tl.load(s + 2048 * 8)[None, :]
    s = tl.load(sa + i, mask=mask, other=0.0)[:, None]
    g = tl.minimum(g * s, 7.0)
    r = g * tl.sigmoid(1.702 * g) * (tl.clamp(u * s, -7.0, 7.0) + 1.0)
    tl.store(out + i[:, None] * 2048 + j[None, :], r.to(tl.bfloat16), mask=mask[:, None])

@gpu_code.jit
def _packed_down_kernel(x, w, sa, sb, te, lo, hi, out, M: tl.constexpr, N: tl.constexpr):
    t = tl.program_id(0)
    e = tl.load(te + t).to(tl.int64)
    i = tl.load(lo + t) + tl.arange(0, M)
    mask = i < tl.load(hi + t)
    j = tl.program_id(1) * N + tl.arange(0, N)
    y = tl.zeros((M, N), tl.float32)
    for c in range(0, 32):
        k = c * 64 + tl.arange(0, 64)
        a = tl.load(x + i[:, None] * 2048 + k[None, :], mask=mask[:, None], other=0.0)
        b = tl.load(w + (e * 512 + j[:, None]) * 2048 + k[None, :])
        y += tl.dot(a, tl.trans(b)) * tl.load(sb + (e * 512 + j) * 32 + c)[None, :]
    tl.store(out + i[:, None] * 512 + j[None, :], (y * tl.load(sa + i, mask=mask, other=0.0)[:, None]).to(tl.bfloat16), mask=mask[:, None])

@gpu_code.jit
def _packed_gather_kernel(dn, inv, share, out):
    t = tl.program_id(0)
    r = t * 8 + tl.arange(0, 8)
    d = tl.arange(0, 512)
    y = tl.load(dn + tl.load(inv + r)[:, None] * 512 + d[None, :]).to(tl.float32)
    tl.store(out + t * 512 + d, tl.sum(y * tl.load(share + r)[:, None], axis=0).to(tl.bfloat16))


class Experts8:
    """Room for one head's weights, used again for every head."""

    def __init__(self, device):
        global _kernel
        if _kernel is None:
            _kernel = torch.cuda._compile_kernel(_SOURCE, "unpack")
        self.tables, self.device = {}, device
        self.room = {n: torch.empty((EXPERTS, *s), dtype=torch.float8_e4m3fn, device=device) for n, s in (("gate_up", (2 * INNER, WIDTH)), ("down", (WIDTH, INNER)))}

    def weights(self, fields: dict, block: torch.Tensor) -> list[torch.Tensor]:
        """One head: gate|up and its scales, down and its scales. Still rotated; the inputs are rotated to match."""
        f, out = {name: block[at : at + size].view(_TYPES[kind]).view(shape) for name, (at, size, kind, shape) in fields.items()}, []
        for n, w in self.room.items():
            size, blocks = f[f"{n}.lengths"].to(torch.int64), w.numel() // SPAN
            key = bytes(f[f"{n}.code"].tolist())
            if key not in self.tables:
                self.tables[key] = table(list(key)).to(self.device)
            _kernel(((blocks + 255) // 256, 1, 1), (256, 1, 1), [f[f"{n}.words"], (size.cumsum(0) - size).to(torch.uint32), self.tables[key], w.view(torch.uint8), blocks])
            low, step = f[f"{n}.scale_range"]
            out += [w, torch.exp2(low + step * torch.arange(256, device=self.device, dtype=torch.float32))[f[f"{n}.scale"].int()]]
        return out


def _rotated(x: torch.Tensor, warps: int) -> tuple[torch.Tensor, torch.Tensor]:
    out, scale = torch.empty_like(x, dtype=torch.float8_e4m3fn), torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    _packed_rotate_kernel[(x.shape[0],)](x, out, scale, WIDTH=x.shape[1], num_warps=warps)
    return out, scale


def experts(weights, x, ids, share) -> torch.Tensor:
    """x [n, 512] bf16, ids and share [n, 8] -> the weighted sum of each token's experts, [n, 512] bf16. Never waits for the card."""
    gate_up, gate_up_scale, down, down_scale = weights
    n, dev = x.shape[0], x.device
    routed = n * ROUTES
    q, q_scale = _rotated(x.contiguous(), 1)
    flat, order = ids.flatten().sort(stable=True)
    token = order // ROUTES
    where = torch.empty_like(order, dtype=torch.int32)
    where[order] = torch.arange(routed, device=dev, dtype=torch.int32)
    # Tiles of up to TILE rows, all of one expert. Their number is only known on the card, so there are as many as could be needed; spare ones are empty.
    end = torch.searchsorted(flat, torch.arange(EXPERTS, device=dev, dtype=flat.dtype), right=True, out_int32=True)
    start = torch.nn.functional.pad(end[:-1], (1, 0))
    last = ((end - start + TILE - 1) // TILE).cumsum(0, dtype=torch.int32)
    tile = torch.arange((routed + TILE - 1) // TILE + EXPERTS - 1, device=dev, dtype=torch.int32)
    e = torch.searchsorted(last, tile, right=True, out_int32=True).clamp_max(EXPERTS - 1)
    lo = start[e] + (tile - torch.nn.functional.pad(last[:-1], (1, 0))[e]) * TILE
    tiles = (e, lo, torch.minimum(end[e], lo + TILE))
    hidden = torch.empty((routed, INNER), dtype=torch.bfloat16, device=dev)
    _packed_gate_up_kernel[(tile.numel(), INNER // 128)](
        q.view(torch.uint8)[token].view(q.dtype), gate_up, q_scale[token], gate_up_scale, *tiles, hidden, M=TILE, N=128, num_warps=8)  # fmt: skip
    q, q_scale = _rotated(hidden, 2)
    del hidden
    y = torch.empty((routed, WIDTH), dtype=torch.bfloat16, device=dev)
    _packed_down_kernel[(tile.numel(), WIDTH // 128)](q, down, q_scale, down_scale, *tiles, y, M=TILE, N=128, num_warps=8)
    out = torch.empty((n, WIDTH), dtype=torch.bfloat16, device=dev)
    _packed_gather_kernel[(n,)](y, where, share.contiguous(), out, num_warps=4)
    return out
