"""Block-sparse attention for every card since the RTX 30 series: 64 tokens a block, each query block sees its own list of key blocks.
Our own code, compiled on the PC it runs on. Queries and keys meet in INT8 (the scales sage_quant makes); the values stay BF16."""
from __future__ import annotations

import os

import torch

import gpu_code

STAGES = 2  # key blocks in shared memory at once: one in use, one on its way. 24 KB each; more was slower
_SOURCE = r"""#define DEV static __device__ __forceinline__
#define U_ _Pragma("unroll")
typedef unsigned int u32; typedef signed char i8; typedef unsigned short u16;
extern __shared__ __align__(128) i8 smem[];
// A line is 128 bytes in 8 pieces, turned so that eight lines next to each other never ask the same bank.
DEV int place(int r, int q) { return (r << 7) + ((q ^ (r & 7)) << 4); }
DEV void cp(i8* to, const i8* from) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((u32)__cvta_generic_to_shared(to)), "l"(from)); }
DEV void commit() { asm volatile("cp.async.commit_group;"); }
template <int N> DEV void landed() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
DEV void ld4(u32* v, const i8* base, int row, int q) {  // 16 lines x 32 bytes: v0 lines 0-7 and v1 lines 8-15 of the first 16 bytes, v2 and v3 of the next 16
  int l = threadIdx.x & 31; const i8* p = base + place(row + (l & 15), q + (l >> 4));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"((u32)__cvta_generic_to_shared(p)));
}
DEV void mma8(int* c, const u32* a, u32 b0, u32 b1) {  // 16 rows x 8 columns x 32 deep
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mma16(float* c, const u32* a, u32 b0, u32 b1) {  // 16 rows x 8 columns x 16 deep
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float lg2(float x) { float r; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float swap(float x, int with) { return __shfl_xor_sync(0xffffffff, x, with); }
DEV u32 bits(float x) { union { float f; u32 u; } z; z.f = x; return z.u; }
DEV u32 pair(float lo, float hi) { u32 a = bits(lo), b = bits(hi); a += 0x7fff + ((a >> 16) & 1); b += 0x7fff + ((b >> 16) & 1); return (a >> 16) | (b & 0xffff0000u); }

// q [heads, rows, 128], k [rows, 128], v [blocks, 128, 64] (keys last), qs [heads, groups] for 32 rows each, ks [blocks], sees [heads, blocks, keep], count [blocks].
// One compute block per 64 queries of a head; each of its 4 warps holds 16 of them.
extern "C" __global__ void attention(const i8* __restrict__ q, const i8* __restrict__ k, const u16* __restrict__ v, const float* __restrict__ qs, const float* __restrict__ ks,
    const int* __restrict__ sees, const int* __restrict__ count, u32* __restrict__ out, float* __restrict__ lse, int blocks, int groups, int keep) {
  const int T = threadIdx.x, L = T & 31, W = T >> 5, head = blockIdx.x / blocks, block = blockIdx.x % blocks, row = block * 64 + W * 16 + (L >> 2);
  const int* mine = sees + ((size_t)head * blocks + block) * keep;
  auto load = [&](int i) {
    if (i < keep) {
      int kb = mine[i]; i8* b = smem + (i % STAGES) * 24576; const i8* fk = k + (size_t)kb * 8192; const i8* fv = (const i8*)(v + (size_t)kb * 8192);
      U_ for (int n = 0; n < 4; n++) { int m = T + n * 128; cp(b + place(m >> 3, m & 7), fk + m * 16); }
      U_ for (int n = 0; n < 8; n++) { int m = T + n * 128; cp(b + 8192 + place(m >> 3, m & 7), fv + m * 16); }
    }
    commit();
  };
  for (int i = 0; i < STAGES - 1; i++) load(i);
  u32 a[4][4]; const u32* mq = (const u32*)(q + ((size_t)head * blocks * 64 + row) * 128) + (L & 3);
  U_ for (int d = 0; d < 4; d++) { a[d][0] = mq[d * 8]; a[d][1] = mq[d * 8 + 256]; a[d][2] = mq[d * 8 + 4]; a[d][3] = mq[d * 8 + 260]; }
  const float mys = qs[head * groups + block * 2 + (W >> 1)] * (1.4426950408889634f * 0.08838834764831845f);  // log2(e) / sqrt(128)
  float o[16][4]; U_ for (int i = 0; i < 64; i++) ((float*)o)[i] = 0.f;
  float top[2] = {-1e30f, -1e30f}, sum[2] = {0.f, 0.f};
  for (int i = 0; i < keep; i++) {
    landed<STAGES - 2>(); __syncthreads();
    load(i + STAGES - 1);
    const int kb = mine[i], n = count[kb]; const float s = mys * ks[kb]; const i8* b = smem + (i % STAGES) * 24576;
    int c[8][4]; U_ for (int x = 0; x < 32; x++) ((int*)c)[x] = 0;
    U_ for (int d = 0; d < 4; d++) U_ for (int j = 0; j < 8; j += 2) { u32 w[4]; ld4(w, b, j * 8, d * 2); mma8(c[j], a[d], w[0], w[2]); mma8(c[j + 1], a[d], w[1], w[3]); }
    float f[8][4], best[2] = {-1e30f, -1e30f};
    U_ for (int j = 0; j < 8; j++) U_ for (int x = 0; x < 4; x++) { int col = j * 8 + (L & 3) * 2 + (x & 1); f[j][x] = col < n ? c[j][x] * s : -1e30f; best[x >> 1] = fmaxf(best[x >> 1], f[j][x]); }
    U_ for (int r = 0; r < 2; r++) {
      best[r] = fmaxf(best[r], swap(best[r], 1)); best[r] = fmaxf(best[r], swap(best[r], 2));
      if (best[r] > top[r]) { float less = ex2(top[r] - best[r]); top[r] = best[r]; sum[r] *= less; U_ for (int j = 0; j < 16; j++) { o[j][r * 2] *= less; o[j][r * 2 + 1] *= less; } }
    }
    u32 p[8][2];
    U_ for (int j = 0; j < 8; j++) U_ for (int r = 0; r < 2; r++) { float x = ex2(f[j][r * 2] - top[r]), y = ex2(f[j][r * 2 + 1] - top[r]); sum[r] += x + y; p[j][r] = pair(x, y); }
    U_ for (int d = 0; d < 4; d++) { u32 e[4] = {p[d * 2][0], p[d * 2][1], p[d * 2 + 1][0], p[d * 2 + 1][1]};
      U_ for (int j = 0; j < 16; j += 2) { u32 w[4]; ld4(w, b + 8192, j * 8, d * 2); mma16(o[j], e, w[0], w[2]); mma16(o[j + 1], e, w[1], w[3]); } }
  }
  U_ for (int r = 0; r < 2; r++) {
    float all = sum[r] + swap(sum[r], 1); all += swap(all, 2); const float one = 1.f / all; const size_t at = (size_t)head * blocks * 64 + row + r * 8;
    if ((L & 3) == 0) lse[at] = (top[r] + lg2(all)) * 0.6931471805599453f;
    U_ for (int j = 0; j < 16; j++) out[at * 64 + j * 4 + (L & 3)] = pair(o[j][r * 2] * one, o[j][r * 2 + 1] * one);
  }
}
"""
_made = {}


def wanted() -> bool:
    """The RTX 50 series has a faster one, which no other card can run. MAGI2_ANY_CARD=1 uses this one there too, to test it."""
    return os.environ.get("MAGI2_ANY_CARD", "") == "1" or torch.cuda.get_device_capability()[0] != 12


def attention(q, k, v, q_scale, k_scale, q2k, keep: int, block_sizes=None):
    """q [1, H, S, 128] int8, k [1, 1, S, 128] int8, v [1, 1, S, 128] BF16 as it comes, S a multiple of 64; q2k [1, H, S/64, keep] int32.
    Returns (out BF16 [1, H, S, 128], log-sum-exp FP32 [1, H, S])."""
    _, heads, rows, width = q.shape
    blocks = rows // 64
    if width != 128 or rows % 64 or k.shape != (1, 1, rows, 128) or v.shape != k.shape or q2k.shape != (1, heads, blocks, keep):
        raise ValueError(f"attention: unexpected shapes {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)} {tuple(q2k.shape)}")
    if (q.dtype, k.dtype, v.dtype, q2k.dtype) != (torch.int8, torch.int8, torch.bfloat16, torch.int32) or k_scale.numel() != blocks:
        raise ValueError(f"attention: unexpected kinds {q.dtype} {k.dtype} {v.dtype} {q2k.dtype}")
    if not all(t.is_contiguous() for t in (q, k, q_scale, k_scale, q2k)):
        raise ValueError("attention: inputs must be contiguous")
    if block_sizes is None:
        block_sizes = torch.full((blocks,), 64, dtype=torch.int32, device=q.device)
    v = v.reshape(blocks, 64, 128).transpose(1, 2).contiguous()
    out = torch.empty((1, heads, rows, 128), dtype=torch.bfloat16, device=q.device)
    lse = torch.empty((1, heads, rows), dtype=torch.float32, device=q.device)
    shared = STAGES * 24576
    if STAGES not in _made:
        _made[STAGES] = torch.cuda._compile_kernel(f"\n#define STAGES {STAGES}\n" + _SOURCE, "attention")
        gpu_code.allow_shared(_made[STAGES], shared)
    _made[STAGES]((heads * blocks, 1, 1), (128, 1, 1), [q, k, v, q_scale, k_scale, q2k, block_sizes, out, lse, blocks, q_scale.shape[-1], keep], shared)
    return out, lse
