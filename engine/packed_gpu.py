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
TILE = 128  # rows of one expert multiplied at a time
ROUTES = 8
_TYPES = {"U8": torch.uint8, "U16": torch.uint16, "U32": torch.uint32, "F32": torch.float32}
THREADS = 128
_SOURCE = r"""
// Two things make this fast: the table lies in the memory of the compute unit, and 32 threads write their values out side by side.
extern "C" __global__ void unpack(const unsigned int* words, const unsigned int* start, const unsigned long long* table, unsigned long long* out, const float* factor, int blocks) {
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
      if ((b & ~31) + who >= blocks) continue;
      // The scales of a row's 64s go into its values here, once. The multiply then needs a single scale for a row.
      float f = factor[((b & ~31) + who) * 16 + part * 2 + (k >> 2)];
      ulonglong2 v = *(ulonglong2*)(S + base + who * 16 + 2 * k);
      unsigned long long y[2] = {v.x, v.y}, z[2] = {0, 0};
      for (int n = 0; n < 16; n++) z[n >> 3] |= (unsigned long long)(__float2int_rn((float)(signed char)(y[n >> 3] >> (8 * (n & 7))) * f) & 255) << (8 * (n & 7));
      *(ulonglong2*)(out + first + who * 128 + part * 16 + 2 * k) = make_ulonglong2(z[0], z[1]);
    }
    __syncwarp();
  }
}"""
# The multiply, in whole 8-bit numbers: tiles of up to 128 rows of one expert, sums that stay in registers.
_MULTIPLY = r"""#define DEV static __device__ __forceinline__
#define U_ _Pragma("unroll")
typedef unsigned int u32; typedef signed char i8; typedef unsigned long long u64;
extern __shared__ __align__(128) i8 smem[];
// A step is 64 values deep: 128 rows of inputs (8 KB) and 256 rows of weights (16 KB). Three steps are in shared memory at once:
// one in use, two on their way. A row is 4 pieces of 16 bytes, placed so that eight rows never ask the same bank.
DEV int place(int r, int q) { return ((r >> 1) << 7) + (((((r & 1) << 2) | q) ^ ((r >> 1) & 3)) << 4); }
DEV void cp(i8* to, const i8* from) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((u32)__cvta_generic_to_shared(to)), "l"(from)); }
DEV void commit() { asm volatile("cp.async.commit_group;"); }
template <int N> DEV void landed() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
DEV void ld4(u32* v, const i8* base, int row, int q) {  // 16 rows x 32 bytes: v0 rows 0-7 and v1 rows 8-15 of the first 16 bytes, v2 and v3 of the next 16
  int l = threadIdx.x & 31; const i8* p = base + place(row + (l & 15), q + (l >> 4));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"((u32)__cvta_generic_to_shared(p)));
}
DEV void mma(int* c, const u32* a, u32 b0, u32 b1) {  // 16 rows x 8 columns x 32 deep
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV u32 half1(float x) { unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
DEV float full(u32 h) { float x; unsigned short s = (unsigned short)h; asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(s)); return x; }
DEV float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float inv(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV int whole(float x) { return __float2int_rn(x); }
DEV float swap(float x, int with) { return __shfl_xor_sync(0xffffffff, x, with); }
DEV u32 bf(float x) { u32 b; memcpy(&b, &x, 4); u32 r = (b + 0x7fff + ((b >> 16) & 1)) >> 16; return r; }

// A block works through every gridDim.x-th unit (a tile and 256 columns), and the next one is on its way while it finishes the last.
struct Unit { int e, first, rows, col; };
DEV bool unit(Unit& u, int& at, int total, int tiles, const int* te, const int* lo, const int* hi) {
  for (; at < total; at += gridDim.x) { int t = at % tiles, f = lo[t], r = hi[t] - f; if (r > 0) { u.e = te[t]; u.first = f; u.rows = r; u.col = at / tiles * 256; at += gridDim.x; return true; } }
  u.rows = 0; return false;
}
DEV void inputs(i8* b, const i8* x, int rows, int width) { U_ for (int i = 0; i < 2; i++) { int m = threadIdx.x + i * 256, r = m >> 2, q = m & 3; if (r < rows) cp(b + place(r, q), x + (size_t)r * width + q * 16); } }
// x [R, 512] and its scale for each row; w [256, 4096, 512], sw [256, 4096]: first the gates, then the ups. out [R, 2048] and 8 scales a row.
extern "C" __global__ void gate_up(const i8* __restrict__ x, const float* __restrict__ sx, const i8* __restrict__ w, const float* __restrict__ sw,
    const int* __restrict__ te, const int* __restrict__ lo, const int* __restrict__ hi, i8* __restrict__ out, float* __restrict__ so, int tiles) {
  int T = threadIdx.x, L = T & 31, W = T >> 5, R0 = (W & 3) * 32, H = W >> 2, at = blockIdx.x, step = 0; Unit u, next; const int total = tiles * 8;
  i8* trade = smem + 73728;
  auto load = [&](const Unit& v, int n, int s) {
    if (v.rows > 0) {
      int k = (s & 7) * 64, c = v.col + (s >> 3) * 128; i8* b = smem + (n % 3) * 24576; const i8* we = w + (size_t)v.e * 4096 * 512 + k;
      inputs(b, x + (size_t)v.first * 512 + k, v.rows, 512);
      U_ for (int i = 0; i < 4; i++) { int m = T + i * 256, r = m >> 2, q = m & 3; cp(b + 8192 + place(r, q), we + (size_t)(r < 128 ? c + r : 1920 + c + r) * 512 + q * 16); }
    }
    commit();
  };
  if (!unit(u, at, total, tiles, te, lo, hi)) return;
  load(u, 0, 0); load(u, 1, 1);
  while (true) {
    bool more = unit(next, at, total, tiles, te, lo, hi);
    const float* se = sw + (size_t)u.e * 4096 + u.col + H * 64; float sr[4]; U_ for (int i = 0; i < 4; i++) { int r = R0 + (L >> 2) + 8 * i; sr[i] = r < u.rows ? sx[u.first + r] : 0.f; }
    u32 kept[8][2][2]; float v[8][2][4];
    for (int h = 0; h < 2; h++) {
      int c[2][2][8][4]; U_ for (int i = 0; i < 128; i++) ((int*)c)[i] = 0;
      for (int k = 0; k < 8; k++, step++) {
        int s = h * 8 + k; landed<1>(); __syncthreads();
        if (s < 14) load(u, step + 2, s + 2); else load(next, step + 2, s - 14);
        const i8* b = smem + (step % 3) * 24576;
        U_ for (int q = 0; q < 4; q += 2) {
          u32 a[2][4]; ld4(a[0], b, R0, q); ld4(a[1], b, R0 + 16, q);
          U_ for (int g = 0; g < 2; g++) U_ for (int p = 0; p < 4; p++) { u32 y[4]; ld4(y, b + 8192 + g * 8192, H * 64 + p * 16, q); U_ for (int r = 0; r < 2; r++) { mma(c[g][r][2 * p], a[r], y[0], y[2]); mma(c[g][r][2 * p + 1], a[r], y[1], y[3]); } }
        }
      }
      U_ for (int n = 0; n < 8; n++) U_ for (int p = 0; p < 2; p++) {
        int j = h * 128 + n * 8 + (L & 3) * 2 + p; float sg = se[j], su = se[2048 + j];
        U_ for (int i = 0; i < 4; i++) {
          float g = fminf(c[0][i >> 1][n][2 * (i & 1) + p] * sg * sr[i], 7.f), z = fmaxf(fminf(c[1][i >> 1][n][2 * (i & 1) + p] * su * sr[i], 7.f), -7.f);
          v[n][p][i] = g * inv(1.f + ex2(-2.45546696f * g)) * (z + 1.f);  // 1.702 / ln 2
        }
      }
      // Rotation: adding and subtracting pairs of columns, for each bit of the column number. Any order gives the same.
      U_ for (int n = 0; n < 8; n++) U_ for (int i = 0; i < 4; i++) { float a = v[n][0][i], b = v[n][1][i]; v[n][0][i] = a + b; v[n][1][i] = a - b; }
      U_ for (int b = 1; b < 8; b *= 2) U_ for (int n = 0; n < 8; n++) if (!(n & b)) U_ for (int p = 0; p < 2; p++) U_ for (int i = 0; i < 4; i++) { float y = v[n][p][i], z = v[n | b][p][i]; v[n][p][i] = y + z; v[n | b][p][i] = y - z; }
      float s1 = (L & 1) ? -1.f : 1.f, s2 = (L & 2) ? -1.f : 1.f;
      U_ for (int n = 0; n < 8; n++) U_ for (int p = 0; p < 2; p++) U_ for (int i = 0; i < 4; i++) { float y = v[n][p][i]; y = swap(y, 1) + s1 * y; v[n][p][i] = swap(y, 2) + s2 * y; }
      if (h == 0) U_ for (int n = 0; n < 8; n++) U_ for (int p = 0; p < 2; p++) U_ for (int i = 0; i < 2; i++) kept[n][p][i] = half1(v[n][p][2 * i]) | half1(v[n][p][2 * i + 1]) << 16;
    }
    // The last bit is between two groups of four warps: row by row through shared memory.
    float s3 = H ? -1.f : 1.f; int me = L & 3; u32* give = (u32*)trade + T; const u32* take = (u32*)trade + (T ^ 128);
    U_ for (int i = 0; i < 4; i++) {
      u32 mine[16];
      U_ for (int n = 0; n < 8; n++) U_ for (int p = 0; p < 2; p++) { float y = full(kept[n][p][i >> 1] >> (16 * (i & 1))), z = v[n][p][i]; mine[2 * n + p] = half1(y + z) | half1(y - z) << 16; }
      __syncthreads(); U_ for (int n = 0; n < 16; n++) give[n * 256] = mine[n]; __syncthreads();
      float o[2][16], top = 1e-3f;
      U_ for (int n = 0; n < 16; n++) { u32 z = take[n * 256]; U_ for (int h = 0; h < 2; h++) { float a = full(mine[n] >> (16 * h)), b = full(z >> (16 * h)); o[h][n] = b + s3 * a; top = fmaxf(top, fmaxf(fabsf(a + b), fabsf(a - b))); } }
      top = fmaxf(top, swap(top, 1)); top = fmaxf(top, swap(top, 2)); float f = 127.f * inv(top); int r = R0 + (L >> 2) + 8 * i;
      size_t row = (size_t)(u.first + r);
      U_ for (int h = 0; h < 2; h++) {  // a thread has 2 of every 8 columns: four threads trade, so that each writes 16 in a row
        u32 g[4], m[4]; U_ for (int q = 0; q < 4; q++) m[q] = (whole(o[h][4 * q] * f) & 255) | (whole(o[h][4 * q + 1] * f) & 255) << 8 | (whole(o[h][4 * q + 2] * f) & 255) << 16 | whole(o[h][4 * q + 3] * f) << 24;
        U_ for (int d = 0; d < 4; d++) { int to = me ^ d; u32 y = to == 0 ? m[0] : to == 1 ? m[1] : to == 2 ? m[2] : m[3]; y = d ? __shfl_xor_sync(0xffffffff, y, d) : y; g[0] = to == 0 ? y : g[0]; g[1] = to == 1 ? y : g[1]; g[2] = to == 2 ? y : g[2]; g[3] = to == 3 ? y : g[3]; }
        if (r < u.rows) *(uint4*)(out + row * 2048 + u.col + h * 128 + H * 64 + me * 16) = make_uint4((g[0] & 65535) | g[1] << 16, (g[2] & 65535) | g[3] << 16, g[0] >> 16 | (g[1] & 0xffff0000u), g[2] >> 16 | (g[3] & 0xffff0000u));
      }
      if (r < u.rows && me == 0 && !H) so[row * 8 + (u.col >> 8)] = top * (0.0625f / 127.f);
    }
    if (!more) return;
    u = next;
  }
}
// x [R, 2048] with 8 scales a row; w [256, 512, 2048], sw [256, 512]. out [R, 512] in BF16.
extern "C" __global__ void down(const i8* __restrict__ x, const float* __restrict__ sx, const i8* __restrict__ w, const float* __restrict__ sw,
    const int* __restrict__ te, const int* __restrict__ lo, const int* __restrict__ hi, u32* __restrict__ out, int tiles) {
  int T = threadIdx.x, L = T & 31, W = T >> 5, R0 = (W & 3) * 32, H = W >> 2, at = blockIdx.x, step = 0; Unit u, next; const int total = tiles * 2;
  auto load = [&](const Unit& v, int n, int s) {
    if (v.rows > 0) {
      int k = s * 64; i8* b = smem + (n % 3) * 24576; const i8* we = w + ((size_t)v.e * 512 + v.col) * 2048 + k;
      inputs(b, x + (size_t)v.first * 2048 + k, v.rows, 2048);
      U_ for (int i = 0; i < 4; i++) { int m = T + i * 256, r = m >> 2, q = m & 3; cp(b + 8192 + place(r, q), we + (size_t)r * 2048 + q * 16); }
    }
    commit();
  };
  if (!unit(u, at, total, tiles, te, lo, hi)) return;
  load(u, 0, 0); load(u, 1, 1);
  while (true) {
    bool more = unit(next, at, total, tiles, te, lo, hi);
    const float* se = sw + (size_t)u.e * 512 + u.col + H * 128;
    int c[2][16][4]; U_ for (int i = 0; i < 128; i++) ((int*)c)[i] = 0;
    int ro[4]; float cur[4]; U_ for (int i = 0; i < 4; i++) { ro[i] = R0 + (L >> 2) + 8 * i; cur[i] = ro[i] < u.rows ? sx[(size_t)(u.first + ro[i]) * 8] : 0.f; }
    for (int s = 0; s < 32; s++, step++) {
      landed<1>(); __syncthreads();
      if (s < 30) load(u, step + 2, s + 2); else load(next, step + 2, s - 30);
      if (s && !(s & 3)) {  // the next 256 have another scale: the sums so far move over to it
        U_ for (int i = 0; i < 4; i++) { float n = ro[i] < u.rows ? sx[(size_t)(u.first + ro[i]) * 8 + (s >> 2)] : 1.f, f = cur[i] / n; cur[i] = n; U_ for (int m = 0; m < 16; m++) U_ for (int p = 0; p < 2; p++) { int& y = c[i >> 1][m][(i & 1) * 2 + p]; y = whole(y * f); } }
      }
      const i8* b = smem + (step % 3) * 24576;
      U_ for (int q = 0; q < 4; q += 2) {
        u32 a[2][4]; ld4(a[0], b, R0, q); ld4(a[1], b, R0 + 16, q);
        U_ for (int p = 0; p < 8; p++) { u32 y[4]; ld4(y, b + 8192, H * 128 + p * 16, q); U_ for (int g = 0; g < 2; g++) { mma(c[g][2 * p], a[g], y[0], y[2]); mma(c[g][2 * p + 1], a[g], y[1], y[3]); } }
      }
    }
    U_ for (int m = 0; m < 16; m++) { int j = m * 8 + (L & 3) * 2; float s0 = se[j], s1 = se[j + 1];
      U_ for (int i = 0; i < 4; i++) if (ro[i] < u.rows) { const int* y = c[i >> 1][m] + (i & 1) * 2; out[((size_t)(u.first + ro[i]) * 512 + u.col + H * 128 + j) >> 1] = bf(y[0] * cur[i] * s0) | bf(y[1] * cur[i] * s1) << 16; } }
    if (!more) return;
    u = next;
  }
}
// x [n, 512] in BF16 -> each 256 rotated, in whole numbers, one scale a row
extern "C" __global__ void rotate(const unsigned short* __restrict__ x, i8* __restrict__ out, float* __restrict__ scale, int n) {
  int L = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); if (r >= n) return;
  float v[16];  // a warp has a row, a thread 16 columns in a row
  const uint4* from = (const uint4*)(x + (size_t)r * 512 + L * 16);
  U_ for (int i = 0; i < 2; i++) { uint4 y = from[i]; u32 z[4] = {y.x, y.y, y.z, y.w}; U_ for (int k = 0; k < 4; k++) { v[i * 8 + 2 * k] = __uint_as_float(z[k] << 16); v[i * 8 + 2 * k + 1] = __uint_as_float(z[k] & 0xffff0000u); } }
  U_ for (int b = 1; b < 16; b *= 2) U_ for (int k = 0; k < 16; k++) if (!(k & b)) { float y = v[k], z = v[k | b]; v[k] = y + z; v[k | b] = y - z; }
  U_ for (int b = 1; b < 16; b *= 2) { float s = (L & b) ? -1.f : 1.f; U_ for (int k = 0; k < 16; k++) v[k] = swap(v[k], b) + s * v[k]; }
  float top = 1e-12f; U_ for (int k = 0; k < 16; k++) top = fmaxf(top, fabsf(v[k]));
  U_ for (int b = 1; b < 32; b *= 2) top = fmaxf(top, swap(top, b));
  float f = 127.f / top; u32 o[4]; U_ for (int k = 0; k < 4; k++) o[k] = (whole(v[4 * k] * f) & 255) | (whole(v[4 * k + 1] * f) & 255) << 8 | (whole(v[4 * k + 2] * f) & 255) << 16 | whole(v[4 * k + 3] * f) << 24;
  *(uint4*)(out + (size_t)r * 512 + L * 16) = make_uint4(o[0], o[1], o[2], o[3]); if (!L) scale[r] = top * (0.0625f / 127.f);
}
"""
SHARED = 73728 + 16384  # bytes: three steps of inputs and weights, and room to trade columns


def _run(name: str, grid: int, threads: int, args: list, shared: int = 0) -> None:
    if name not in _made:
        _made[name] = torch.cuda._compile_kernel(_SOURCE if name == "unpack" else _MULTIPLY, name)
        if shared:
            _made[name].set_shared_memory_config(shared)
    _made[name]((grid, 1, 1), (threads, 1, 1), args, shared)


_made = {}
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
    floats = [v & 255 for v in range(-15, 16)]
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
def _packed_gather_kernel(dn, inv, share, out):
    t = tl.program_id(0)
    r = t * 8 + tl.arange(0, 8)
    d = tl.arange(0, 512)
    y = tl.load(dn + tl.load(inv + r)[:, None] * 512 + d[None, :]).to(tl.float32)
    tl.store(out + t * 512 + d, tl.sum(y * tl.load(share + r)[:, None], axis=0).to(tl.bfloat16))


class Experts8:
    """Room for one head's weights and for `piece` tokens on their way through it. Taken once, so nothing is asked for during a step."""

    def __init__(self, device, piece: int = 16384):
        self.tables, self.device, self.piece = {}, device, piece
        self.blocks = torch.cuda.get_device_properties(device).multi_processor_count  # one block for each compute unit does all of its work
        self.room = {n: torch.empty((EXPERTS, *s), dtype=torch.int8, device=device) for n, s in (("gate_up", (2 * INNER, WIDTH)), ("down", (WIDTH, INNER)))}
        self.hidden = torch.empty((piece * ROUTES, INNER), dtype=torch.int8, device=device)
        self.hidden_scale = torch.empty((piece * ROUTES, INNER // 256), dtype=torch.float32, device=device)
        self.each = torch.empty((piece * ROUTES, WIDTH), dtype=torch.bfloat16, device=device)
        self.steps = torch.arange(256, device=device, dtype=torch.float32)

    def weights(self, fields: dict, block: torch.Tensor) -> list[torch.Tensor]:
        """One head: gate|up and a scale for each row, down and a scale for each row. Still rotated; the inputs are rotated to match."""
        f, out = {name: block[at : at + size].view(_TYPES[kind]).view(shape) for name, (at, size, kind, shape) in fields.items()}, []
        for n, w in self.room.items():
            size, blocks = f[f"{n}.lengths"].to(torch.int64), w.numel() // SPAN
            code = f[f"{n}.code"].tolist()
            if bytes(code) not in self.tables:
                self.tables[bytes(code)] = table(code).to(self.device)
            most = max(abs(i - 15) for i, bits in enumerate(code) if bits) or 1  # the largest value this head uses
            low, step = f[f"{n}.scale_range"]
            scale = torch.exp2(low + step * self.steps)[f[f"{n}.scale"].int()].view(EXPERTS * w.shape[1], -1)
            top = scale.amax(1, keepdim=True)
            _run("unpack", (blocks + THREADS - 1) // THREADS, THREADS, [f[f"{n}.words"], (size.cumsum(0) - size).to(torch.uint32), self.tables[bytes(code)], w, (scale / top * (127 / most)).contiguous(), blocks])
            out += [w, (top * (most / 127)).view(-1)]
        return out

    def experts(self, weights, x, ids, share) -> torch.Tensor:
        """x [n, 512] bf16, ids and share [n, 8], n up to piece -> the weighted sum of each token's experts, [n, 512] bf16.
        Never waits for the card."""
        gate_up, gate_up_scale, down, down_scale = weights
        n, dev = x.shape[0], x.device
        routed = n * ROUTES
        q, q_scale = torch.empty((n, WIDTH), dtype=torch.int8, device=dev), torch.empty(n, dtype=torch.float32, device=dev)
        _run("rotate", (n + 3) // 4, 128, [x.contiguous(), q, q_scale, n])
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
        lo = (start[e] + (tile - torch.nn.functional.pad(last[:-1], (1, 0))[e]) * TILE).int()
        tiles = (e.int(), lo, torch.minimum(end[e], lo + TILE).int())
        _run("gate_up", self.blocks, 256, [q[token], q_scale[token], gate_up, gate_up_scale, *tiles, self.hidden, self.hidden_scale, tile.numel()], SHARED)
        _run("down", self.blocks, 256, [self.hidden, self.hidden_scale, down, down_scale, *tiles, self.each, tile.numel()], SHARED)
        out = torch.empty((n, WIDTH), dtype=torch.bfloat16, device=dev)
        _packed_gather_kernel[(n,)](self.each, where, share.contiguous(), out, num_warps=4)
        return out
