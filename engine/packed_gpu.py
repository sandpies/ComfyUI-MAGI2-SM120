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
THREADS = 128
_SOURCE = r"""
// Two things make this fast: the table lies in the memory of the compute unit, and 32 threads write their values out side by side.
extern "C" __global__ void unpack(const unsigned int* words, const unsigned int* start, const unsigned long long* table, unsigned long long* out, int blocks) {
  __shared__ unsigned long long T[4096], S[16 * 128];
  for (int q = threadIdx.x; q < 4096; q += blockDim.x) T[q] = table[q];
  __syncthreads();
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= blocks) return;
  const unsigned int* w = words + start[b];
  unsigned long long buf = ((unsigned long long)w[0] << 32) | w[1], hold = 0;
  w += 2;
  int have = 64, held = 0, lane = threadIdx.x & 31, base = (threadIdx.x & ~31) * 16;
  unsigned long long* mine = S + base + lane * 16;
  size_t first = (size_t)(b & ~31) * 128;
  for (int part = 0; part < 8; part++) {  // 128 of a block's 1024 values at a time
    int n = 0;
    while (n < 16) {
      unsigned long long t = T[buf >> 52];  // up to seven values: how many bits, how many values, then 8 bits each
      int used = t & 15, got = (t >> 4) & 15;
      t >>= 8;
      buf <<= used; have -= used;
      if (have <= 32) { buf |= (unsigned long long)(*w++) << (32 - have); have += 32; }
      hold |= t << (8 * held);
      held += got;
      if (held >= 8) { mine[n++] = hold; held -= 8; hold = held ? t >> (8 * (got - held)) : 0; }
    }
    __syncwarp();
    for (int c = 0; c < 8; c++) {
      int at = c * 32 + lane, who = at / 8, k = at % 8;
      *(ulonglong2*)(out + first + who * 128 + part * 16 + 2 * k) = *(ulonglong2*)(S + base + who * 16 + 2 * k);
    }
    __syncwarp();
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
        while got < 7:
            i, n = first[(z << used) & ((1 << PEEK) - 1)]
            if used + n > PEEK:
                break
            value |= floats[i] << (8 + 8 * got)
            used, got = used + n, got + 1
        value |= got << 4 | used
        out.append(value - (1 << 64) if value >> 63 else value)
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
def _packed_gate_up_kernel(x, w, sa, sb, te, lo, hi, out, so, M: tl.constexpr):
    t = tl.program_id(0)
    e = tl.load(te + t).to(tl.int64)
    i = tl.load(lo + t) + tl.arange(0, M)
    mask = i < tl.load(hi + t)
    j = tl.program_id(1) * 256 + tl.arange(0, 256)
    g = tl.zeros((M, 256), tl.float32)
    u = tl.zeros((M, 256), tl.float32)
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
    for b in tl.static_range(8):  # rotated the way down is, each 256 with its own scale; no trip through the card's memory
        y = tl.reshape(r, (M, 128 >> b, 2, 1 << b))
        p, n = tl.split(tl.permute(y, (0, 1, 3, 2)))
        r = tl.reshape(tl.permute(tl.join(p + n, p - n), (0, 1, 3, 2)), (M, 256))
    top = tl.maximum(tl.max(tl.abs(r), axis=1), 1e-12) / 448.0
    tl.store(out + i[:, None] * 2048 + j[None, :], tl.clamp(r / top[:, None], -448.0, 448.0).to(tl.float8e4nv), mask=mask[:, None])
    tl.store(so + i * 8 + tl.program_id(1), top * 0.0625, mask=mask)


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
        y += tl.dot(a, tl.trans(b)) * tl.load(sa + i * 8 + c // 4, mask=mask, other=0.0)[:, None] * tl.load(sb + (e * 512 + j) * 32 + c)[None, :]
    tl.store(out + i[:, None] * 512 + j[None, :], y.to(tl.bfloat16), mask=mask[:, None])


@gpu_code.jit
def _packed_gather_kernel(dn, inv, share, out):
    t = tl.program_id(0)
    r = t * 8 + tl.arange(0, 8)
    d = tl.arange(0, 512)
    y = tl.load(dn + tl.load(inv + r)[:, None] * 512 + d[None, :]).to(tl.float32)
    tl.store(out + t * 512 + d, tl.sum(y * tl.load(share + r)[:, None], axis=0).to(tl.bfloat16))


class Experts8:
    """Room for one head's weights and for `piece` tokens on their way through it. Taken once, so nothing is asked for during a step."""

    def __init__(self, device, piece: int = 16384):
        global _kernel
        if _kernel is None:
            _kernel = torch.cuda._compile_kernel(_SOURCE, "unpack")
        self.tables, self.device, self.piece = {}, device, piece
        self.room = {n: torch.empty((EXPERTS, *s), dtype=torch.float8_e4m3fn, device=device) for n, s in (("gate_up", (2 * INNER, WIDTH)), ("down", (WIDTH, INNER)))}
        self.hidden = torch.empty((piece * ROUTES, INNER), dtype=torch.float8_e4m3fn, device=device)
        self.hidden_scale = torch.empty((piece * ROUTES, INNER // 256), dtype=torch.float32, device=device)
        self.each = torch.empty((piece * ROUTES, WIDTH), dtype=torch.bfloat16, device=device)

    def weights(self, fields: dict, block: torch.Tensor) -> list[torch.Tensor]:
        """One head: gate|up and its scales, down and its scales. Still rotated; the inputs are rotated to match."""
        f, out = {name: block[at : at + size].view(_TYPES[kind]).view(shape) for name, (at, size, kind, shape) in fields.items()}, []
        for n, w in self.room.items():
            size, blocks = f[f"{n}.lengths"].to(torch.int64), w.numel() // SPAN
            key = bytes(f[f"{n}.code"].tolist())
            if key not in self.tables:
                self.tables[key] = table(list(key)).to(self.device)
            _kernel(((blocks + THREADS - 1) // THREADS, 1, 1), (THREADS, 1, 1), [f[f"{n}.words"], (size.cumsum(0) - size).to(torch.uint32), self.tables[key], w.view(torch.uint8), blocks])
            low, step = f[f"{n}.scale_range"]
            out += [w, torch.exp2(low + step * torch.arange(256, device=self.device, dtype=torch.float32))[f[f"{n}.scale"].int()]]
        return out

    def experts(self, weights, x, ids, share) -> torch.Tensor:
        """x [n, 512] bf16, ids and share [n, 8], n up to piece -> the weighted sum of each token's experts, [n, 512] bf16.
        Never waits for the card."""
        gate_up, gate_up_scale, down, down_scale = weights
        n, dev = x.shape[0], x.device
        routed = n * ROUTES
        q, q_scale = torch.empty_like(x, dtype=torch.float8_e4m3fn), torch.empty(n, dtype=torch.float32, device=dev)
        _packed_rotate_kernel[(n,)](x.contiguous(), q, q_scale, WIDTH=WIDTH, num_warps=1)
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
        _packed_gate_up_kernel[(tile.numel(), INNER // 256)](
            q.view(torch.uint8)[token].view(q.dtype), gate_up, q_scale[token], gate_up_scale, *tiles, self.hidden, self.hidden_scale, M=TILE, num_warps=8, num_stages=3)  # fmt: skip
        _packed_down_kernel[(tile.numel(), WIDTH // 256)](
            self.hidden, down, self.hidden_scale, down_scale, *tiles, self.each, M=TILE, N=256, num_warps=8, num_stages=2)  # fmt: skip
        out = torch.empty((n, WIDTH), dtype=torch.bfloat16, device=dev)
        _packed_gather_kernel[(n,)](self.each, where, share.contiguous(), out, num_warps=4)
        return out
