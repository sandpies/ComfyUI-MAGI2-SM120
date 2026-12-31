"""Our packed experts on the card, multiplied in 8-bit floats. Those hold every value (-15 to 15) exactly; only the inputs are rounded,
each row by its own largest value, after the rotation has spread it evenly.
The unpacker is compiled by the graphics driver's own compiler, so nobody needs a C++ one.

    weight = (value - 15) * scale, in a basis rotated by a Hadamard matrix of 256
    value  = a code of 1 to 12 bits; 1024 values to a block, every block starts at a 32-bit word"""
from __future__ import annotations

import gpu_code
import numpy as np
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
extern "C" __global__ void unpack(const unsigned int* words, const unsigned int* start, const unsigned long long* table, unsigned long long* out, const float* factor, int blocks, const unsigned char* kind, int groups) {
  __shared__ unsigned long long T[4096], S[16 * 128];
  // 128 blocks belong to one expert, and an expert has one code
  const unsigned long long* from = table + (size_t)kind[blockIdx.x / groups] * 4096;
  for (int q = threadIdx.x; q < 4096; q += blockDim.x) T[q] = from[q];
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
_MULTIPLY = r"""#define PIECES 8
#define DEV static __device__ __forceinline__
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
// Two half-precision numbers in one register, worked on together.
#define TWO1(name, op) DEV u32 name(u32 a) { u32 r; asm(op " %0, %1;" : "=r"(r) : "r"(a)); return r; }
#define TWO2(name, op) DEV u32 name(u32 a, u32 b) { u32 r; asm(op " %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
TWO1(tanh2, "tanh.approx.f16x2") TWO1(abs2, "abs.f16x2") TWO2(add2, "add.rn.f16x2") TWO2(mul2, "mul.rn.f16x2") TWO2(min2, "min.f16x2") TWO2(max2, "max.f16x2")
DEV u32 fma2(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV u32 sub2(u32 a, u32 b) { return add2(a, b ^ 0x80008000u); }
DEV u32 swap2(u32 x, int with) { return __shfl_xor_sync(0xffffffff, x, with); }
DEV u32 two(float lo, float hi) {
#if __CUDA_ARCH__ >= 900
  u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
#else
  return half1(lo) | half1(hi) << 16;
#endif
}
DEV int whole(float x) { return __float2int_rn(x); }
DEV float swap(float x, int with) { return __shfl_xor_sync(0xffffffff, x, with); }
DEV u32 bf(float x) { u32 b; memcpy(&b, &x, 4); u32 r = (b + 0x7fff + ((b >> 16) & 1)) >> 16; return r; }

struct Unit { int e, first, rows, col; };
DEV void inputs(i8* b, const i8* x, int rows, int width) { U_ for (int i = 0; i < 2; i++) { int m = threadIdx.x + i * 256, r = m >> 2, q = m & 3; if (r < rows) cp(b + place(r, q), x + (size_t)r * width + q * 16); } }
// A tile's inputs stay in shared memory whole (64 KB) for PIECES times 256 columns. Two steps of weights take turns beside them;
// the one just used also serves to trade columns. 96 KB: every card since the RTX 30 series has that.
#define INPUT(k) (smem + (k) * 8192)
#define WEIGHT(step) (smem + 65536 + ((step) & 1) * 16384)
// Both multiplies of a tile, one after the other. What lies between them goes to a room of the block's own, used again for every tile:
// it stays in the card's cache instead of travelling to its memory and back.
// x [n, 512] and its scale for each token, token [R]; gw [256, 4096, 512], gs [256, 4096]: first the gates, then the ups; dw [256, 512, 2048], ds [256, 512].
// each [R, 512] in BF16. mid: 128 x 2048 and mids: 128 x 8 for every block.
extern "C" __global__ void experts(const i8* __restrict__ x, const float* __restrict__ sx, const int* __restrict__ token, const i8* __restrict__ w, const float* __restrict__ sw,
    const i8* __restrict__ dw, const float* __restrict__ ds, const int* __restrict__ te, const int* __restrict__ lo, const int* __restrict__ hi, i8* mid, float* mids, u32* __restrict__ each, int tiles) {
  int T = threadIdx.x, L = T & 31, W = T >> 5, R0 = (W & 3) * 32, H = W >> 2; const int last = PIECES * 16; i8* out = mid + (size_t)blockIdx.x * 128 * 2048; float* so = mids + blockIdx.x * 128 * 8;
  auto rows_in = [&](const Unit& v, i8* b, int k) {
    U_ for (int i = 0; i < 2; i++) { int m = T + i * 256, r = m >> 2, q = m & 3; if (r < v.rows) cp(b + place(r, q), x + (size_t)token[v.first + r] * 512 + k * 64 + q * 16); }
  };
  auto weights_in = [&](const Unit& v, int n, int pos) {  // pos: step of this unit
    if (v.rows > 0) {
      int k = pos & 7, c = v.col + (pos >> 3) * 128; i8* b = WEIGHT(n); const i8* we = w + (size_t)v.e * 4096 * 512 + k * 64;
      U_ for (int i = 0; i < 4; i++) { int m = T + i * 256, r = m >> 2, q = m & 3; cp(b + place(r, q), we + (size_t)(r < 128 ? c + r : 1920 + c + r) * 512 + q * 16); }
    }
  };
  for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
    Unit u; u.e = te[t]; u.first = lo[t]; u.rows = hi[t] - u.first; u.col = 0; int step = 0; if (u.rows <= 0) continue;
    for (int k = 0; k < 8; k++) rows_in(u, INPUT(k), k);
    weights_in(u, step, 0); commit(); weights_in(u, step + 1, 1); commit();
    float sr[4]; U_ for (int i = 0; i < 4; i++) { int r = R0 + (L >> 2) + 8 * i; sr[i] = r < u.rows ? sx[token[u.first + r]] : 0.f; }
    for (int piece = 0; piece < PIECES; piece++, u.col += 256) {
    const float* se = sw + (size_t)u.e * 4096 + u.col + H * 64;
    u32 kept[8][2][2], v[8][2][2];  // the last: rows i and i + 8 together
    for (int h = 0; h < 2; h++) {
      int c[2][2][8][4]; U_ for (int i = 0; i < 128; i++) ((int*)c)[i] = 0;
      for (int k = 0; k < 8; k++, step++) {
        int s = h * 8 + k; int pos = piece * 16 + s;
        if (pos + 1 < last) landed<1>(); else landed<0>();
        __syncthreads();
        const i8 *a_ = INPUT(k), *b_ = WEIGHT(step);
        U_ for (int q = 0; q < 4; q += 2) {
          u32 a[2][4]; ld4(a[0], a_, R0, q); ld4(a[1], a_, R0 + 16, q);
          u32 y[2][4][4]; U_ for (int g = 0; g < 2; g++) U_ for (int p = 0; p < 4; p++) ld4(y[g][p], b_ + g * 8192, H * 64 + p * 16, q);
          U_ for (int g = 0; g < 2; g++) U_ for (int p = 0; p < 4; p++) U_ for (int r = 0; r < 2; r++) { mma(c[g][r][2 * p], a[r], y[g][p][0], y[g][p][2]); mma(c[g][r][2 * p + 1], a[r], y[g][p][1], y[g][p][3]); }
        }
        if (pos + 2 < last && s < 15) { __syncthreads(); weights_in(u, step + 2, s + 2); commit(); }  // u.col moves on with the pieces
      }
      U_ for (int n = 0; n < 8; n++) U_ for (int p = 0; p < 2; p++) {
        int j = h * 128 + n * 8 + (L & 3) * 2 + p; float sg = se[j], su = se[2048 + j];
        U_ for (int i = 0; i < 2; i++) {
          const int *cg = c[0][i][n], *cu = c[1][i][n]; float a = sr[2 * i], b = sr[2 * i + 1];
          u32 g = min2(two(cg[p] * (sg * a), cg[2 + p] * (sg * b)), 0x47004700u), z = max2(min2(two(cu[p] * (su * a), cu[2 + p] * (su * b)), 0x47004700u), 0xc700c700u);  // 7, -7
          // g * sigmoid(1.702 g) * (z + 1), and sigmoid(y) = (1 + tanh(y / 2)) / 2
          v[n][p][i] = mul2(fma2(g, tanh2(mul2(g, 0x3acf3acfu)), g), fma2(z, 0x38003800u, 0x38003800u));  // 0.851, 0.5
        }
      }
      // Rotation: adding and subtracting pairs of columns, for each bit of the column number. Any order gives the same.
      U_ for (int n = 0; n < 8; n++) U_ for (int i = 0; i < 2; i++) { u32 a = v[n][0][i], b = v[n][1][i]; v[n][0][i] = add2(a, b); v[n][1][i] = sub2(a, b); }
      U_ for (int b = 1; b < 8; b *= 2) U_ for (int n = 0; n < 8; n++) if (!(n & b)) U_ for (int p = 0; p < 2; p++) U_ for (int i = 0; i < 2; i++) { u32 y = v[n][p][i], z = v[n | b][p][i]; v[n][p][i] = add2(y, z); v[n | b][p][i] = sub2(y, z); }
      u32 s1 = (L & 1) ? 0x80008000u : 0, s2 = (L & 2) ? 0x80008000u : 0;
      U_ for (int n = 0; n < 8; n++) U_ for (int p = 0; p < 2; p++) U_ for (int i = 0; i < 2; i++) { u32 y = v[n][p][i]; y = add2(swap2(y, 1), y ^ s1); v[n][p][i] = add2(swap2(y, 2), y ^ s2); }
      if (h == 0) U_ for (int n = 0; n < 8; n++) U_ for (int p = 0; p < 2; p++) U_ for (int i = 0; i < 2; i++) kept[n][p][i] = v[n][p][i];
    }
    // The last bit is between two groups of four warps: row by row through shared memory.
    u32 s3 = H ? 0x80008000u : 0; int me = L & 3; i8* trade = WEIGHT(step - 1); u32* give = (u32*)trade + T; const u32* take = (u32*)trade + (T ^ 128);
    U_ for (int i = 0; i < 2; i++) {
      u32 o[2][16], top = 0;
      U_ for (int h = 0; h < 2; h++) {  // two times 16 columns a thread, 16 KB each time
        __syncthreads();
        U_ for (int n = 0; n < 8; n++) U_ for (int p = 0; p < 2; p++) { u32 y = kept[n][p][i], z = v[n][p][i]; o[h][2 * n + p] = h ? sub2(y, z) : add2(y, z); give[(2 * n + p) * 256] = o[h][2 * n + p]; }
        __syncthreads();
        U_ for (int n = 0; n < 16; n++) { u32 a = o[h][n], b = take[n * 256]; o[h][n] = add2(b, a ^ s3); top = max2(top, abs2(o[h][n])); }
      }
      // the other four warps have the other 128 columns: the largest of all goes through shared memory with the rest
      top = max2(top, swap2(top, 1)); top = max2(top, swap2(top, 2));
      __syncthreads(); give[0] = top; __syncthreads(); top = max2(top, take[0]);
      u32 f = two(127.f * inv(fmaxf(full(top), 0.02f)), 127.f * inv(fmaxf(full(top >> 16), 0.02f)));
      u32 g[2][2][4];  // [row][half][16 columns]
      U_ for (int h = 0; h < 2; h++) {  // a thread has 2 of every 8 columns: four threads trade, so that each writes 16 in a row
        u32 m[2][4];
        U_ for (int q = 0; q < 4; q++) {  // 1536 + n: the low 8 bits of the half are n, rounded
          u32 a = fma2(o[h][4 * q], f, 0x66006600u), b = fma2(o[h][4 * q + 1], f, 0x66006600u), c = fma2(o[h][4 * q + 2], f, 0x66006600u), d = fma2(o[h][4 * q + 3], f, 0x66006600u);
          u32 ab = (a & 0x00ff00ffu) | (b & 0x00ff00ffu) << 8, cd = (c & 0x00ff00ffu) | (d & 0x00ff00ffu) << 8;
          m[0][q] = (ab & 0xffff) | cd << 16; m[1][q] = ab >> 16 | (cd & 0xffff0000u);
        }
        U_ for (int k = 0; k < 2; k++) U_ for (int d = 0; d < 4; d++) { int to = me ^ d; u32 y = to == 0 ? m[k][0] : to == 1 ? m[k][1] : to == 2 ? m[k][2] : m[k][3]; y = d ? swap2(y, d) : y; U_ for (int z = 0; z < 4; z++) g[k][h][z] = to == z ? y : g[k][h][z]; }
      }
      U_ for (int k = 0; k < 2; k++) {
        int r = R0 + (L >> 2) + 8 * (2 * i + k); if (r >= u.rows) continue;
        size_t row = r;
        U_ for (int h = 0; h < 2; h++) { const u32* z = g[k][h]; *(uint4*)(out + row * 2048 + u.col + h * 128 + H * 64 + me * 16) = make_uint4((z[0] & 65535) | z[1] << 16, (z[2] & 65535) | z[3] << 16, z[0] >> 16 | (z[1] & 0xffff0000u), z[2] >> 16 | (z[3] & 0xffff0000u)); }
        if (me == 0 && !H) so[row * 8 + (u.col >> 8)] = 0.0625f * inv(full(f >> (16 * k)));
      }
    }
      if (piece + 1 < PIECES) { __syncthreads(); weights_in(u, step + 1, 17); commit(); }
    }
    __threadfence(); __syncthreads();
    auto load = [&](int s) {
      int k = s * 64; i8* b = smem + (s % 3) * 24576; const i8* we = dw + ((size_t)u.e * 512 + u.col) * 2048 + k;
      inputs(b, out + k, u.rows, 2048);
      U_ for (int i = 0; i < 4; i++) { int m = T + i * 256, r = m >> 2, q = m & 3; cp(b + 8192 + place(r, q), we + (size_t)r * 2048 + q * 16); }
      commit();
    };
    for (u.col = 0; u.col < 512; u.col += 256) {
    const float* se = ds + (size_t)u.e * 512 + u.col + H * 128; load(0); load(1); step = 0;
    int c[2][16][4]; U_ for (int i = 0; i < 128; i++) ((int*)c)[i] = 0;
    int ro[4]; float cur[4]; U_ for (int i = 0; i < 4; i++) { ro[i] = R0 + (L >> 2) + 8 * i; cur[i] = ro[i] < u.rows ? so[ro[i] * 8] : 0.f; }
    for (int s = 0; s < 32; s++, step++) {
      if (s < 31) landed<1>(); else landed<0>();
      __syncthreads();
      if (s < 30) load(s + 2);
      if (s && !(s & 3)) {  // the next 256 have another scale: the sums so far move over to it
        U_ for (int i = 0; i < 4; i++) { float n = ro[i] < u.rows ? so[ro[i] * 8 + (s >> 2)] : 1.f, f = cur[i] / n; cur[i] = n; U_ for (int m = 0; m < 16; m++) U_ for (int p = 0; p < 2; p++) { int& y = c[i >> 1][m][(i & 1) * 2 + p]; y = whole(y * f); } }
      }
      const i8* b = smem + (step % 3) * 24576;
      U_ for (int q = 0; q < 4; q += 2) {
        u32 a[2][4]; ld4(a[0], b, R0, q); ld4(a[1], b, R0 + 16, q);
        u32 y[8][4]; U_ for (int p = 0; p < 8; p++) ld4(y[p], b + 8192, H * 128 + p * 16, q);
        U_ for (int p = 0; p < 8; p++) U_ for (int g = 0; g < 2; g++) { mma(c[g][2 * p], a[g], y[p][0], y[p][2]); mma(c[g][2 * p + 1], a[g], y[p][1], y[p][3]); }
      }
    }
    U_ for (int m = 0; m < 16; m++) { int j = m * 8 + (L & 3) * 2; float s0 = se[j], s1 = se[j + 1];
      U_ for (int i = 0; i < 4; i++) if (ro[i] < u.rows) { const int* y = c[i >> 1][m] + (i & 1) * 2; each[((size_t)(u.first + ro[i]) * 512 + u.col + H * 128 + j) >> 1] = bf(y[0] * cur[i] * s0) | bf(y[1] * cur[i] * s1) << 16; } }
    __syncthreads();
    }
    __syncthreads();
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
// How much an expert adds to a token: the square of the length of share * result, for every row [512] in BF16
extern "C" __global__ void weigh(const unsigned short* __restrict__ each, const int* __restrict__ where, const float* __restrict__ share, float* __restrict__ out, int n) {
  int L = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); if (r >= n) return;
  const uint4* from = (const uint4*)(each + (size_t)where[r] * 512 + L * 16); float sum = 0.f;
  U_ for (int i = 0; i < 2; i++) { uint4 y = from[i]; u32 z[4] = {y.x, y.y, y.z, y.w}; U_ for (int k = 0; k < 4; k++) { float a = __uint_as_float(z[k] << 16), b = __uint_as_float(z[k] & 0xffff0000u); sum += a * a + b * b; } }
  U_ for (int b = 1; b < 32; b *= 2) sum += swap(sum, b);
  if (!L) out[r] = sum * share[r] * share[r];
}
"""
SHARED = 98304  # bytes: a tile's inputs and two steps of weights


def _run(name: str, grid: int, threads: int, args: list, shared: int = 0) -> None:
    if name not in _made:
        _made[name] = torch.cuda._compile_kernel("\n" + (_SOURCE if name == "unpack" else _MULTIPLY), name)  # PyTorch 2.8 writes in front of the first line
        if shared:
            gpu_code.allow_shared(_made[name], shared)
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
    """For every next 12 bits: bits used | how many values << 4 | the values from bit 8 on. 31 codes: one value each, 225: two values each."""
    values = [(i - 15,) for i in range(31)] if len(lengths) == 31 else [(i // 15 - 7, i % 15 - 7) for i in range(225)]
    codes = np.array(_codes(lengths))
    long, start = np.array(lengths), codes << (PEEK - np.array(lengths).clip(max=PEEK))
    order = np.argsort(start, kind="stable")
    symbol = np.repeat(order, 1 << (PEEK - long[order]))
    if long.min() < 1 or long.max() > PEEK or symbol.size != 1 << PEEK:
        raise ValueError("damaged code table")
    each, pack = len(values[0]), np.array([sum((v & 255) << (8 * k) for k, v in enumerate(vs)) for vs in values], dtype=np.uint64)
    ahead = np.arange(1 << PEEK)
    used, got, out, on = np.zeros_like(ahead), np.zeros_like(ahead), np.zeros(1 << PEEK, dtype=np.uint64), np.ones(1 << PEEK, bool)
    for _ in range(7 // each):
        i = symbol[(ahead << used) & ((1 << PEEK) - 1)]
        on &= used + long[i] <= PEEK
        out |= np.where(on, pack[i] << (8 + 8 * got).astype(np.uint64), np.uint64(0))
        used, got = used + long[i] * on, got + each * on
    return torch.from_numpy((out | (got << 4 | used).astype(np.uint64)).view(np.int64).copy())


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
        self.hidden = torch.empty((self.blocks, TILE, INNER), dtype=torch.int8, device=device)  # one tile for each compute unit: stays in the card's cache
        self.hidden_scale = torch.empty((self.blocks, TILE, INNER // 256), dtype=torch.float32, device=device)
        self.each = torch.empty((piece * ROUTES, WIDTH), dtype=torch.bfloat16, device=device)
        self.steps = torch.arange(256, device=device, dtype=torch.float32)
        self.one_kind = torch.zeros(EXPERTS, dtype=torch.uint8, device=device)

    def weights(self, fields: dict, block: torch.Tensor, codes: dict | None = None) -> list[torch.Tensor]:
        """One head: gate|up and a scale for each row, down and a scale for each row. Still rotated; the inputs are rotated to match."""
        f, out = {name: block[at : at + size].view(_TYPES[kind]).view(shape) for name, (at, size, kind, shape) in fields.items()}, []
        for n, w in self.room.items():
            size, blocks = f[f"{n}.lengths"].to(torch.int64), w.numel() // SPAN
            key = codes[n] if codes else bytes(f[f"{n}.code"].flatten().tolist())  # the second way waits for the card
            if key not in self.tables:
                code = [list(key[i : i + 31]) for i in range(0, len(key), 31)]  # one for the whole head, or one for each step size
                most = [max(abs(i - 15) for i, bits in enumerate(c) if bits) or 1 for c in code]  # the largest value a code has
                self.tables[key] = (torch.stack([table(c) for c in code]).to(self.device), torch.tensor(most, device=self.device, dtype=torch.float32))
            tables, most = self.tables[key]
            kind = f.get(f"{n}.kind", self.one_kind).contiguous()  # which code an expert has
            most = most[kind.int()].repeat_interleave(w.shape[1])[:, None]
            low, step = f[f"{n}.scale_range"]
            scale = torch.exp2(low + step * self.steps)[f[f"{n}.scale"].int()].view(EXPERTS * w.shape[1], -1)
            top = scale.amax(1, keepdim=True)
            _run("unpack", (blocks + THREADS - 1) // THREADS, THREADS, [f[f"{n}.words"], (size.cumsum(0) - size).to(torch.uint32), tables, w, (scale / top * (127 / most)).contiguous(), blocks, kind, blocks // THREADS // EXPERTS])
            out += [w, (top * (most / 127)).view(-1)]
        return out

    def paired(self, places, busy, rough: dict, good: dict, block: torch.Tensor) -> list[torch.Tensor]:
        """The same from two files (expert_files.PairedFiles): each expert from the copy that was read for it."""
        out, dev = [], self.device
        send = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev, non_blocking=True)  # noqa: E731  small: the driver takes a copy at once
        words = block[: block.numel() // 4 * 4].view(torch.uint32)
        for p, (n, w) in enumerate(self.room.items()):
            key = (n, *(bytes(c) for c in (*good[n]["code"], *rough[n]["code"])))
            if key not in self.tables:
                codes = [*good[n]["code"], *rough[n]["code"]]
                ones = [self._one(tuple(c)) for c in codes]
                self.tables[key] = [t for t, _ in ones], [m for _, m in ones]
            tables, most = self.tables[key]
            kind = np.where(busy, good[n]["kind"], len(tables) - 1).astype(np.uint8)
            top_value = send(np.array(most, dtype=np.float32)[kind])[:, None, None]
            at_words, at_lengths, at_scale = places[3 * p : 3 * p + 3]
            blocks, rows, cols = w.numel() // SPAN, w.shape[1], w.shape[2] // 64
            if (at_words % 4).any() or (at_lengths % 2).any():
                raise ValueError("expert words do not start on a word")
            shorts = block[: block.numel() // 2 * 2].view(torch.int16)
            size = shorts[send(at_lengths // 2)[:, None] + torch.arange(blocks // EXPERTS, device=dev)].to(torch.int64) & 0xFFFF
            start = (send(at_words // 4)[:, None] + size.cumsum(1) - size).to(torch.uint32).contiguous()
            low, step = send(np.array([(good if b else rough)[n]["range"] for b in busy], dtype=np.float32)).unbind(1)
            scale = block[send(at_scale)[:, None] + torch.arange(rows * cols, device=dev)].view(EXPERTS, rows, cols)
            scale = torch.exp2(low[:, None, None] + step[:, None, None] * scale.float())
            top = scale.amax(2, keepdim=True)
            _run("unpack", (blocks + THREADS - 1) // THREADS, THREADS, [words, start, torch.stack(tables), w, (scale / top * (127 / top_value)).contiguous(), blocks, send(kind), blocks // THREADS // EXPERTS])
            out += [w, (top * (top_value / 127)).reshape(-1)]
        return out

    def _one(self, code: tuple):
        """One code's table on the card and the largest value it has. The good files share a handful of codes."""
        if code not in self.tables:
            values = range(-15, 16) if len(code) == 31 else [max(abs(i // 15 - 7), abs(i % 15 - 7)) for i in range(225)]
            self.tables[code] = table(list(code)).to(self.device), float(max(abs(v) for v, bits in zip(values, code) if bits) or 1)
        return self.tables[code]

    def experts(self, weights, x, ids, share, did=None) -> torch.Tensor:
        """x [n, 512] bf16, ids and share [n, 8], n up to piece -> the weighted sum of each token's experts, [n, 512] bf16.
        did [n, 8]: filled with how much each of them added (the square of its length). Never waits for the card."""
        gate_up, gate_up_scale, down, down_scale = weights
        n, dev = x.shape[0], x.device
        routed = n * ROUTES
        q, q_scale = torch.empty((n, WIDTH), dtype=torch.int8, device=dev), torch.empty(n, dtype=torch.float32, device=dev)
        _run("rotate", (n + 3) // 4, 128, [x.contiguous(), q, q_scale, n])
        flat, order = ids.flatten().to(torch.uint8).sort(stable=True)  # 256 experts: one byte sorts faster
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
        _run("experts", self.blocks, 256, [q, q_scale, token.int(), gate_up, gate_up_scale, down, down_scale, *tiles, self.hidden, self.hidden_scale, self.each, tile.numel()], SHARED)
        out = torch.empty((n, WIDTH), dtype=torch.bfloat16, device=dev)
        _packed_gather_kernel[(n,)](self.each, where, share.contiguous(), out, num_warps=4)
        if did is not None:
            _run("weigh", (routed + 3) // 4, 128, [self.each, where, share.contiguous(), did, routed])
        return out
