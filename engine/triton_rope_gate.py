"""Fused Triton gather+RoPE and gather+sigmoid-gate kernels for MAGI-2 (HD=128, rope=96).

Replaces chunked eager PyTorch:
  1. q_seq[st:ed] = apply_rope(q_n[inv_perm[st:ed]].float(), rope[st:ed])
     (eliminates FP32 gather tensor + cat + 2 intermediate copies!)
  2. attn_gated[st:ed] = (attn_out_seq[perm[st:ed]].float() * sigmoid(g_gate[st:ed].float())).flatten(1).bfloat16()
     (eliminates FP32 gather + sigmoid + broadcast intermediates!)
"""
from __future__ import annotations

import torch
import gpu_code
from gpu_code import tl


@gpu_code.jit
def _gather_rope_kernel(
    X_ptr,       # [S, H, 128] bf16 (in perm order)
    IDX_ptr,     # [S] int64 (inv_perm)
    ROPE_ptr,    # [S, 96] fp32 (sin[48], cos[48])
    OUT_ptr,     # [S, H, 128] bf16 (in seq order)
    S,
    H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    if row >= S:
        return
    src_row = tl.load(IDX_ptr + row).to(tl.int64)
    x_base = X_ptr + (src_row * H + h) * 128
    o_base = OUT_ptr + (row * H + h) * 128
    r_base = ROPE_ptr + row * 96

    offs48 = tl.arange(0, 64)
    m48 = offs48 < 48
    sin = tl.load(r_base + offs48, mask=m48, other=0.0).to(tl.float32)
    cos = tl.load(r_base + 48 + offs48, mask=m48, other=1.0).to(tl.float32)
    x1 = tl.load(x_base + offs48, mask=m48, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + 48 + offs48, mask=m48, other=0.0).to(tl.float32)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    tl.store(o_base + offs48, y1.to(tl.bfloat16), mask=m48)
    tl.store(o_base + 48 + offs48, y2.to(tl.bfloat16), mask=m48)

    # Passthrough tail dims [96..128)
    offs32 = tl.arange(0, 32)
    tail = tl.load(x_base + 96 + offs32)
    tl.store(o_base + 96 + offs32, tail)


@gpu_code.jit
def _gather_sigmoid_gate_kernel(
    AO_ptr,      # [S, HQ, 128] bf16 (in seq order)
    IDX_ptr,     # [S] int64 (perm)
    G_ptr,       # [S, HQ] bf16
    OUT_ptr,     # [S, HQ, 128] bf16 (in perm order)
    S,
    HQ: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1)
    if row >= S:
        return
    src_row = tl.load(IDX_ptr + row).to(tl.int64)
    # Process 1 head per program (128 contiguous bf16 = 256 bytes, fully coalesced!)
    g = tl.sigmoid(tl.load(G_ptr + row * HQ + h_blk).to(tl.float32))
    offs = tl.arange(0, 128)
    val = tl.load(AO_ptr + (src_row * HQ + h_blk) * 128 + offs).to(tl.float32)
    tl.store(OUT_ptr + (row * HQ + h_blk) * 128 + offs, (val * g).to(tl.bfloat16))


@gpu_code.jit
def _rmsnorm_gather_rope_kernel(
    X_ptr,       # [S, H, 128] bf16 (possibly strided view into qkv!)
    W_ptr,       # [128] or [3, 128] bf16/fp32
    IDX_ptr,     # [S] int64 (inv_perm)
    ROPE_ptr,    # [S, 96] fp32 (sin[48], cos[48])
    OUT_ptr,     # [S, H, 128] bf16 (seq order, contiguous)
    S,
    ROW_STRIDE,
    SZ0,
    SZ01,
    IS_MM: tl.constexpr,
    EPS: tl.constexpr,
    H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    if row >= S:
        return
    src_row = tl.load(IDX_ptr + row).to(tl.int64)
    x_base = X_ptr + src_row * ROW_STRIDE + h * 128
    o_base = OUT_ptr + (row * H + h) * 128
    r_base = ROPE_ptr + row * 96

    offs128 = tl.arange(0, 128)
    xv = tl.load(x_base + offs128).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(xv * xv, axis=0) / 128.0 + EPS)
    if IS_MM:
        mi = tl.where(src_row < SZ0, 0, tl.where(src_row < SZ01, 1, 2))
        wv = tl.load(W_ptr + mi * 128 + offs128).to(tl.float32)
    else:
        wv = tl.load(W_ptr + offs128).to(tl.float32)
    # Match magi2: rms_norm returns bf16, then apply_rope reads bf16 -> fp32
    xn = (xv * inv_rms * wv).to(tl.bfloat16).to(tl.float32)

    offs48 = tl.arange(0, 64)
    m48 = offs48 < 48
    sin = tl.load(r_base + offs48, mask=m48, other=0.0).to(tl.float32)
    cos = tl.load(r_base + 48 + offs48, mask=m48, other=1.0).to(tl.float32)
    # Load normalized halves from registers? Re-use x_base compute cleanly via masks:
    x1 = tl.load(x_base + offs48, mask=m48, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + ((tl.where(src_row < SZ0, 0, tl.where(src_row < SZ01, 1, 2)) * 128) if IS_MM else 0) + offs48, mask=m48, other=0.0).to(tl.float32)
    x1n = (x1 * inv_rms * w1).to(tl.bfloat16).to(tl.float32)
    x2 = tl.load(x_base + 48 + offs48, mask=m48, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + ((tl.where(src_row < SZ0, 0, tl.where(src_row < SZ01, 1, 2)) * 128) if IS_MM else 0) + 48 + offs48, mask=m48, other=0.0).to(tl.float32)
    x2n = (x2 * inv_rms * w2).to(tl.bfloat16).to(tl.float32)

    y1 = x1n * cos - x2n * sin
    y2 = x2n * cos + x1n * sin
    tl.store(o_base + offs48, y1.to(tl.bfloat16), mask=m48)
    tl.store(o_base + 48 + offs48, y2.to(tl.bfloat16), mask=m48)

    offs32 = tl.arange(0, 32)
    xt = tl.load(x_base + 96 + offs32).to(tl.float32)
    wt = tl.load(W_ptr + ((tl.where(src_row < SZ0, 0, tl.where(src_row < SZ01, 1, 2)) * 128) if IS_MM else 0) + 96 + offs32).to(tl.float32)
    tl.store(o_base + 96 + offs32, (xt * inv_rms * wt).to(tl.bfloat16))


def triton_rmsnorm_gather_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    inv_perm: torch.Tensor,
    rope: torch.Tensor,
    sizes: list[int] | None = None,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused RMSNorm + gather(inv_perm) + RoPE in 1 launch (accepts strided q/k view into qkv!)."""
    S, H, D = x.shape
    assert D == 128 and rope.shape[-1] == 96 and x.stride(1) == 128 and x.stride(2) == 1
    rf = rope if (rope.dtype == torch.float32 and rope.is_contiguous()) else rope.float().contiguous()
    if out is None:
        out = torch.empty((S, H, D), dtype=torch.bfloat16, device=x.device)
    is_mm = weight.numel() > 128
    sz0 = sizes[0] if (is_mm and sizes) else 0
    sz01 = (sizes[0] + sizes[1]) if (is_mm and sizes) else 0
    _rmsnorm_gather_rope_kernel[(S, H)](
        x, weight, inv_perm, rf, out, S, x.stride(0), sz0, sz01,
        IS_MM=is_mm, EPS=eps, H=H, num_warps=2,
    )
    return out


def triton_gather_rope(x: torch.Tensor, inv_perm: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """x: [S, H, 128] bf16, inv_perm: [S] int64, rope: [S, 96] (fp32/bf16) -> [S, H, 128] bf16."""
    S, H, D = x.shape
    assert D == 128 and rope.shape[-1] == 96
    rf = rope if (rope.dtype == torch.float32 and rope.is_contiguous()) else rope.float().contiguous()
    out = torch.empty_like(x)
    _gather_rope_kernel[(S, H)](x, inv_perm, rf, out, S, H=H, num_warps=2)
    return out


def triton_gather_sigmoid_gate(attn_out_seq: torch.Tensor, perm: torch.Tensor, g_gate: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """attn_out_seq: [S, HQ, 128] bf16, perm: [S] int64, g_gate: [S, HQ] bf16 -> [S, HQ*128] bf16."""
    S, HQ, D = attn_out_seq.shape
    assert D == 128
    if out is None:
        out = torch.empty((S, HQ, D), dtype=attn_out_seq.dtype, device=attn_out_seq.device)
    _gather_sigmoid_gate_kernel[(S, HQ)](attn_out_seq, perm, g_gate, out, S, HQ=HQ, num_warps=2)
    return out.view(S, HQ * D)


def _bench():
    import time

    torch.manual_seed(0)
    S, HQ, HKV, HD = 119713, 64, 8, 128
    q = torch.randn((S, HQ, HD), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((S, HKV, HD), dtype=torch.bfloat16, device="cuda")
    rope = torch.randn((S, 96), dtype=torch.float32, device="cuda")
    perm = torch.randperm(S, device="cuda")
    inv_perm = torch.argsort(perm)
    g = torch.randn((S, HQ), dtype=torch.bfloat16, device="cuda")

    def apply_rope_eager(x, r):
        sin, cos = r.float()[:, None].tensor_split(2, -1)
        x1, x2, rest = x[..., :48], x[..., 48:96], x[..., 96:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()

    def eager_rope():
        qo = torch.empty_like(q)
        ko = torch.empty_like(k)
        for st in range(0, S, 16384):
            ed = min(S, st + 16384)
            ip, rp = inv_perm[st:ed], rope[st:ed]
            qo[st:ed] = apply_rope_eager(q[ip].float(), rp)
            ko[st:ed] = apply_rope_eager(k[ip].float(), rp)
        return qo, ko

    def tri_rope():
        return triton_gather_rope(q, inv_perm, rope), triton_gather_rope(k, inv_perm, rope)

    qe, ke = eager_rope()
    qt, kt = tri_rope()
    torch.cuda.synchronize()
    print(f"[rope] parity q_maxdiff={(qe-qt).abs().max().item():.5f} k_maxdiff={(ke-kt).abs().max().item():.5f}", flush=True)

    for nm, fn in (("eager", eager_rope), ("triton", tri_rope)):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / 10
        print(f"[rope] {nm:6s}: {ms:.2f} ms/layer -> {ms*40/1000:.2f} s/step (40L)", flush=True)

    def eager_gate():
        out = torch.empty((S, HQ * HD), dtype=torch.bfloat16, device="cuda")
        for st in range(0, S, 16384):
            ed = min(S, st + 16384)
            ao = q[perm[st:ed]].float()
            gt = torch.sigmoid(g[st:ed].float()).view(ed - st, HQ, 1)
            out[st:ed] = (ao * gt).flatten(1).bfloat16()
        return out

    def tri_gate():
        return triton_gather_sigmoid_gate(q, perm, g)

    ge, gt = eager_gate(), tri_gate()
    torch.cuda.synchronize()
    print(f"[gate] parity maxdiff={(ge-gt).abs().max().item():.5f}", flush=True)
    for nm, fn in (("eager", eager_gate), ("triton", tri_gate)):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / 10
        print(f"[gate] {nm:6s}: {ms:.2f} ms/layer -> {ms*40/1000:.2f} s/step (40L)", flush=True)


if __name__ == "__main__":
    _bench()
