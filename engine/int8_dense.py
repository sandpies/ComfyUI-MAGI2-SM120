"""The dense layers in whole numbers, for cards without 8-bit float maths (RTX 30). Same weights file.
Inputs and weights are turned with a Hadamard matrix over every 256 values, which spreads the few large ones, and rounded to
INT8 with one scale for each row. The turn cancels in the multiply. That is closer to the full weights than FP8 with one scale."""
from __future__ import annotations

import struct

import torch

import gpu_code

_SOURCE = r"""#define DEV static __device__ __forceinline__
#define U_ _Pragma("unroll")
typedef unsigned int u32; typedef signed char i8; typedef unsigned short u16;
extern __shared__ __align__(128) i8 smem[];
DEV float bits(u32 b) { float x; memcpy(&x, &b, 4); return x; }
DEV u32 bf(float x) { u32 b; memcpy(&b, &x, 4); return (b + 0x7fff + ((b >> 16) & 1)) >> 16; }

// One row in a block, [rows, width] with width a multiple of 256. kind 0: BF16, 1: FP8 (E4M3).
extern "C" __global__ __launch_bounds__(256) void turn(const void* __restrict__ x, i8* __restrict__ out, float* __restrict__ scale, long long times_bits, int width, long long stride, int kind) {
  const float times = bits((u32)times_bits);
  int l = threadIdx.x & 31, w = threadIdx.x >> 5, parts = width >> 8; size_t at = blockIdx.x * (size_t)stride; float v[4][8], most = 0;
  float* tops = (float*)smem;
  U_ for (int p = 0; p < 4; p++) {
    int part = p * 8 + w; if (part >= parts) break;
    U_ for (int i = 0; i < 8; i++) {
      size_t j = at + part * 256 + i * 32 + l;
      if (kind) { u32 b = ((const unsigned char*)x)[j]; v[p][i] = bits((b & 127) << 20) * 0x1p120f; if (b & 128) v[p][i] = -v[p][i]; }
      else v[p][i] = bits((u32)((const u16*)x)[j] << 16);
    }
    U_ for (int s = 1; s < 8; s *= 2) U_ for (int i = 0; i < 8; i++) if (!(i & s)) { float a = v[p][i], b = v[p][i + s]; v[p][i] = a + b; v[p][i + s] = a - b; }
    U_ for (int s = 1; s < 32; s *= 2) U_ for (int i = 0; i < 8; i++) { float o = __shfl_xor_sync(0xffffffff, v[p][i], s); v[p][i] = l & s ? o - v[p][i] : o + v[p][i]; }
    U_ for (int i = 0; i < 8; i++) most = fmaxf(most, fabsf(v[p][i]));
  }
  U_ for (int s = 1; s < 32; s *= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, s));
  if (!l) tops[w] = most;
  __syncthreads();
  most = 1e-20f; U_ for (int i = 0; i < 8; i++) most = fmaxf(most, tops[i]);
  float f = 127.f / most; if (!threadIdx.x) scale[blockIdx.x] = most * (float)times * (0.0625f / 127.f);
  U_ for (int p = 0; p < 4; p++) {
    int part = p * 8 + w; if (part >= parts) break;
    U_ for (int i = 0; i < 8; i++) out[blockIdx.x * (size_t)width + part * 256 + i * 32 + l] = (i8)__float2int_rn(v[p][i] * f);
  }
}

// A step is 64 values deep: 128 rows of inputs (8 KB) and 256 rows of weights (16 KB). Four steps are in shared memory at once:
// one in use, three on their way. A row is 4 pieces of 16 bytes, placed so that eight rows never ask the same bank.
DEV int place(int r, int q) { return ((r >> 1) << 7) + (((((r & 1) << 2) | q) ^ ((r >> 1) & 3)) << 4); }
DEV void cp(i8* to, const i8* from) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((u32)__cvta_generic_to_shared(to)), "l"(from)); }
DEV void ld4(u32* v, const i8* base, int row, int q) {  // 16 rows x 32 bytes: v0 rows 0-7 and v1 rows 8-15 of the first 16 bytes, v2 and v3 of the next 16
  int l = threadIdx.x & 31; const i8* p = base + place(row + (l & 15), q + (l >> 4));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"((u32)__cvta_generic_to_shared(p)));
}
DEV void mma(int* c, const u32* a, u32 b0, u32 b1) {  // 16 rows x 8 columns x 32 deep
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// out [rows, cols] = (or +=) x [rows, width] * w [cols, width], each row with its scale. 8 groups of 32 threads, 64 x 64 results each: 128 registers of a
// thread hold results, so there can be no more threads than this.
extern "C" __global__ __launch_bounds__(256) void multiply(const i8* __restrict__ x, const float* __restrict__ sx, const i8* __restrict__ w, const float* __restrict__ sw,
    u16* __restrict__ out, long long stride, int rows, int cols, int width, int add) {
  int T = threadIdx.x, l = T & 31, W = T >> 5, R0 = (W & 1) * 64, C0 = (W >> 1) * 64, down = (rows + 127) >> 7;
  int row0 = (blockIdx.x % down) * 128, col0 = (blockIdx.x / down) * 256, steps = width >> 6;  // neighbours share their weights: they come from the card's cache
  auto fetch = [&](int s) {
    i8* b = smem + (s & 3) * 24576;
    U_ for (int i = 0; i < 4; i++) {
      int m = T + i * 256, r = m >> 2, q = m & 3;
      if (i < 2 && row0 + r < rows) cp(b + place(r, q), x + (size_t)(row0 + r) * width + s * 64 + q * 16);
      if (col0 + r < cols) cp(b + 8192 + place(r, q), w + (size_t)(col0 + r) * width + s * 64 + q * 16);
    }
    asm volatile("cp.async.commit_group;");
  };
  int c[4][8][4]; U_ for (int i = 0; i < 128; i++) ((int*)c)[i] = 0;
  fetch(0); fetch(1); if (steps > 2) fetch(2);
  for (int s = 0; s < steps; s++) {
    if (s + 2 < steps) asm volatile("cp.async.wait_group 2;"); else if (s + 1 < steps) asm volatile("cp.async.wait_group 1;"); else asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    if (s + 3 < steps) fetch(s + 3);
    const i8* b = smem + (s & 3) * 24576;
    U_ for (int h = 0; h < 4; h += 2) {
      u32 a[4][4], v[4][4];
      U_ for (int i = 0; i < 4; i++) { ld4(a[i], b, R0 + i * 16, h); ld4(v[i], b + 8192, C0 + i * 16, h); }
      U_ for (int i = 0; i < 4; i++) U_ for (int j = 0; j < 4; j++) { mma(c[i][j * 2], a[i], v[j][0], v[j][2]); mma(c[i][j * 2 + 1], a[i], v[j][1], v[j][3]); }
    }
  }
  U_ for (int i = 0; i < 4; i++) U_ for (int half = 0; half < 2; half++) {
    int r = row0 + R0 + i * 16 + half * 8 + (l >> 2); if (r >= rows) continue;
    float f = sx[r];
    U_ for (int j = 0; j < 8; j++) {
      int k = col0 + C0 + j * 8 + (l & 3) * 2; if (k >= cols) break;
      u32* to = (u32*)(out + r * (size_t)stride + k); float p = c[i][j][half * 2] * (f * sw[k]), q = c[i][j][half * 2 + 1] * (f * sw[k + 1]);
      if (add) { u32 o = *to; p += bits(o << 16); q += bits(o & 0xffff0000u); }
      *to = bf(p) | bf(q) << 16;
    }
  }
}
"""
SHARED = 98304  # every card since the RTX 30 series has that
_made = {}


def _run(name: str, grid: int, threads: int, args: list, shared: int) -> None:
    if name not in _made:
        _made[name] = torch.cuda._compile_kernel("\n" + _SOURCE, name)
        gpu_code.allow_shared(_made[name], shared)
    _made[name]((grid, 1, 1), (threads, 1, 1), args, shared)


def turned(x: torch.Tensor, times: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """x [rows, width] in BF16 or FP8 -> INT8 of the same shape and the scale of each row, already with `times` in it."""
    rows, width = x.shape
    q, scale = torch.empty((rows, width), dtype=torch.int8, device=x.device), torch.empty(rows, dtype=torch.float32, device=x.device)
    # The factor goes over as whole-number bits: PyTorch 2.8 passes decimals in 4 bytes, later ones in 8.
    _run("turn", rows, 256, [x, q, scale, struct.unpack("I", struct.pack("f", times))[0], width, x.stride(0), int(x.dtype == torch.float8_e4m3fn)], 128)
    return q, scale


def fits(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> bool:
    return x.shape[1] % 256 == 0 and x.shape[1] <= 8192 and w.shape[0] % 2 == 0 and x.dtype == out.dtype == torch.bfloat16 and out.stride(1) == 1 and out.stride(0) % 2 == 0 and out.data_ptr() % 4 == 0 and x.stride(1) == w.stride(1) == 1


def linear(x: torch.Tensor, w_fp8: torch.Tensor, w_scale, out: torch.Tensor, chunk: int, add: bool) -> None:
    """out = (or +=) x @ (w_fp8 * w_scale).t()"""
    w, sw = turned(w_fp8, float(w_scale))
    cols, width = w.shape
    for st in range(0, x.shape[0], chunk):
        q, sq = turned(x[st : st + chunk])
        rows, part = q.shape[0], out[st : st + chunk]
        _run("multiply", ((rows + 127) // 128) * ((cols + 255) // 256), 256, [q, sq, w, sw, part, part.stride(0), rows, cols, width, int(add)], SHARED)
        del q, sq
