"""Fused Triton mHC (HyperConnection) kernels for MAGI-2 (4-stream, hidden=6144).

Replaces 20 eager PyTorch Sinkhorn iterations + norm + stream mixing with 1 kernel launch
for mhc_pre and 1 kernel launch for mhc_post_inplace.
"""
from __future__ import annotations

import torch
import gpu_code
from gpu_code import tl


@gpu_code.jit
def _mhc_sinkhorn_pre_kernel(
    H_ptr,       # [T, 24] fp32 (pre[4], post[4], res[16])
    S_ptr,       # [T, 4, C] bf16
    HPOST_ptr,   # [T, 4] bf16
    HRES_ptr,    # [T, 4, 4] bf16
    MIX_ptr,     # [T, C] bf16
    T,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    h_base = H_ptr + row * 24

    # Load pre[4] and post[4]
    idx4 = tl.arange(0, 4)
    pre = tl.sigmoid(tl.load(h_base + idx4)).to(tl.bfloat16).to(tl.float32)
    post = (2.0 * tl.sigmoid(tl.load(h_base + 4 + idx4))).to(tl.bfloat16)
    tl.store(HPOST_ptr + row * 4 + idx4, post)

    # Load res[4, 4], softmax along last dim + eps, then 20 Sinkhorn iters in registers!
    r_offs = tl.arange(0, 4)
    c_offs = tl.arange(0, 4)
    res_raw = tl.load(h_base + 8 + r_offs[:, None] * 4 + c_offs[None, :])
    r_max = tl.max(res_raw, axis=1)[:, None]
    m = tl.exp(res_raw - r_max)
    m = m / tl.sum(m, axis=1)[:, None] + 1e-12
    for _ in range(20):
        m = m / (tl.sum(m, axis=0)[None, :] + 1e-12)
        m = m / (tl.sum(m, axis=1)[:, None] + 1e-12)
    m_bf16 = m.to(tl.bfloat16)
    tl.store(HRES_ptr + row * 16 + r_offs[:, None] * 4 + c_offs[None, :], m_bf16)

    # Weighted sum over 4 streams -> MIX[row, :]
    w0 = tl.load(h_base + 0)
    w1 = tl.load(h_base + 1)
    w2 = tl.load(h_base + 2)
    w3 = tl.load(h_base + 3)
    p0 = tl.sigmoid(w0).to(tl.bfloat16).to(tl.float32)
    p1 = tl.sigmoid(w1).to(tl.bfloat16).to(tl.float32)
    p2 = tl.sigmoid(w2).to(tl.bfloat16).to(tl.float32)
    p3 = tl.sigmoid(w3).to(tl.bfloat16).to(tl.float32)
    s_base = S_ptr + row * 4 * C
    m_base = MIX_ptr + row * C
    for c0 in range(0, C, BLOCK_C):
        cc = c0 + tl.arange(0, BLOCK_C)
        mask = cc < C
        v0 = tl.load(s_base + 0 * C + cc, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(s_base + 1 * C + cc, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(s_base + 2 * C + cc, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(s_base + 3 * C + cc, mask=mask, other=0.0).to(tl.float32)
        out = p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3
        tl.store(m_base + cc, out.to(tl.bfloat16), mask=mask)


@gpu_code.jit
def _mhc_post_inplace_kernel(
    S_ptr,       # [T, 4, C] bf16 (in-place updated!)
    O_ptr,       # [T, C] bf16
    HPOST_ptr,   # [T, 4] bf16
    HRES_ptr,    # [T, 4, 4] bf16
    T,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    hp_base = HPOST_ptr + row * 4
    hr_base = HRES_ptr + row * 16
    p0 = tl.load(hp_base + 0).to(tl.float32)
    p1 = tl.load(hp_base + 1).to(tl.float32)
    p2 = tl.load(hp_base + 2).to(tl.float32)
    p3 = tl.load(hp_base + 3).to(tl.float32)

    r00 = tl.load(hr_base + 0).to(tl.float32); r01 = tl.load(hr_base + 1).to(tl.float32)
    r02 = tl.load(hr_base + 2).to(tl.float32); r03 = tl.load(hr_base + 3).to(tl.float32)
    r10 = tl.load(hr_base + 4).to(tl.float32); r11 = tl.load(hr_base + 5).to(tl.float32)
    r12 = tl.load(hr_base + 6).to(tl.float32); r13 = tl.load(hr_base + 7).to(tl.float32)
    r20 = tl.load(hr_base + 8).to(tl.float32); r21 = tl.load(hr_base + 9).to(tl.float32)
    r22 = tl.load(hr_base + 10).to(tl.float32); r23 = tl.load(hr_base + 11).to(tl.float32)
    r30 = tl.load(hr_base + 12).to(tl.float32); r31 = tl.load(hr_base + 13).to(tl.float32)
    r32 = tl.load(hr_base + 14).to(tl.float32); r33 = tl.load(hr_base + 15).to(tl.float32)

    s_base = S_ptr + row * 4 * C
    o_base = O_ptr + row * C
    for c0 in range(0, C, BLOCK_C):
        cc = c0 + tl.arange(0, BLOCK_C)
        mask = cc < C
        ov = tl.load(o_base + cc, mask=mask, other=0.0).to(tl.float32)
        s0 = tl.load(s_base + 0 * C + cc, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + 1 * C + cc, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + 2 * C + cc, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(s_base + 3 * C + cc, mask=mask, other=0.0).to(tl.float32)
        n0 = r00 * s0 + r01 * s1 + r02 * s2 + r03 * s3 + p0 * ov
        n1 = r10 * s0 + r11 * s1 + r12 * s2 + r13 * s3 + p1 * ov
        n2 = r20 * s0 + r21 * s1 + r22 * s2 + r23 * s3 + p2 * ov
        n3 = r30 * s0 + r31 * s1 + r32 * s2 + r33 * s3 + p3 * ov
        tl.store(s_base + 0 * C + cc, n0.to(tl.bfloat16), mask=mask)
        tl.store(s_base + 1 * C + cc, n1.to(tl.bfloat16), mask=mask)
        tl.store(s_base + 2 * C + cc, n2.to(tl.bfloat16), mask=mask)
        tl.store(s_base + 3 * C + cc, n3.to(tl.bfloat16), mask=mask)


@gpu_code.jit
def _mhc_sinkhorn_pre_rmsnorm_kernel(
    H_ptr,       # [T, 24] fp32 (pre[4], post[4], res[16])
    S_ptr,       # [T, 4, C] bf16
    NW_ptr,      # [C] bf16/fp32 (rms_norm weight for this chunk's modality)
    HPOST_ptr,   # [T, 4] bf16
    HRES_ptr,    # [T, 4, 4] bf16
    OUT_ptr,     # [T, C] bf16 (rms_norm(mix) directly!)
    T,
    EPS: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    h_base = H_ptr + row * 24

    idx4 = tl.arange(0, 4)
    post = (2.0 * tl.sigmoid(tl.load(h_base + 4 + idx4))).to(tl.bfloat16)
    tl.store(HPOST_ptr + row * 4 + idx4, post)

    r_offs = tl.arange(0, 4)
    c_offs = tl.arange(0, 4)
    res_raw = tl.load(h_base + 8 + r_offs[:, None] * 4 + c_offs[None, :])
    r_max = tl.max(res_raw, axis=1)[:, None]
    m = tl.exp(res_raw - r_max)
    m = m / tl.sum(m, axis=1)[:, None] + 1e-12
    for _ in range(20):
        m = m / (tl.sum(m, axis=0)[None, :] + 1e-12)
        m = m / (tl.sum(m, axis=1)[:, None] + 1e-12)
    tl.store(HRES_ptr + row * 16 + r_offs[:, None] * 4 + c_offs[None, :], m.to(tl.bfloat16))

    p0 = tl.sigmoid(tl.load(h_base + 0)).to(tl.bfloat16).to(tl.float32)
    p1 = tl.sigmoid(tl.load(h_base + 1)).to(tl.bfloat16).to(tl.float32)
    p2 = tl.sigmoid(tl.load(h_base + 2)).to(tl.bfloat16).to(tl.float32)
    p3 = tl.sigmoid(tl.load(h_base + 3)).to(tl.bfloat16).to(tl.float32)
    s_base = S_ptr + row * 4 * C
    o_base = OUT_ptr + row * C

    # Pass 1: accumulate sum(mix^2) without materializing mix in HBM
    acc_sq = 0.0
    for c0 in range(0, C, BLOCK_C):
        cc = c0 + tl.arange(0, BLOCK_C)
        mask = cc < C
        v0 = tl.load(s_base + 0 * C + cc, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(s_base + 1 * C + cc, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(s_base + 2 * C + cc, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(s_base + 3 * C + cc, mask=mask, other=0.0).to(tl.float32)
        mv = (p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3).to(tl.bfloat16).to(tl.float32)
        acc_sq += tl.sum(mv * mv, axis=0)
    inv_rms = tl.rsqrt(acc_sq / C + EPS)

    # Pass 2: emit rms_norm(mix) * nw directly to OUT
    for c0 in range(0, C, BLOCK_C):
        cc = c0 + tl.arange(0, BLOCK_C)
        mask = cc < C
        v0 = tl.load(s_base + 0 * C + cc, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(s_base + 1 * C + cc, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(s_base + 2 * C + cc, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(s_base + 3 * C + cc, mask=mask, other=0.0).to(tl.float32)
        mv = (p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3).to(tl.bfloat16).to(tl.float32)
        nw = tl.load(NW_ptr + cc, mask=mask, other=0.0).to(tl.float32)
        tl.store(o_base + cc, (mv * inv_rms * nw).to(tl.bfloat16), mask=mask)


@gpu_code.jit
def _row_inv_rms_kernel(
    X_ptr,       # [T, D] bf16
    OUT_ptr,     # [T, 1] fp32
    T,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    base = X_ptr + row * D
    acc = 0.0
    for c0 in range(0, D, BLOCK_D):
        cc = c0 + tl.arange(0, BLOCK_D)
        mask = cc < D
        v = tl.load(base + cc, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(v * v, axis=0)
    tl.store(OUT_ptr + row, tl.rsqrt(acc / D + EPS))


def triton_mhc_pre_chunked(
    s: torch.Tensor,
    proj_w: torch.Tensor,
    bias: torch.Tensor,
    sizes: list[int] | None,
    num_mod: int,
    chunk: int = 16384,
    norm_w: torch.Tensor | None = None,
    norm_sizes: list[int] | None = None,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
):
    """mHC pre-pass with zero FP32 [chunk, 24576] allocation and optional fused RMSNorm.

    Uses `(x @ W^T) * inv_rms + b` (1024x less memory traffic than scaling x before GEMM!).
    """
    T, _, C = s.shape
    D_FLAT = 4 * C
    h_post = torch.empty((T, 4), dtype=s.dtype, device=s.device)
    h_res = torch.empty((T, 4, 4), dtype=s.dtype, device=s.device)
    mixed = out if out is not None else torch.empty((T, C), dtype=s.dtype, device=s.device)
    pw_bf = proj_w.to(torch.bfloat16)
    bf = bias.float()

    def _compute_h(sc, wi_t):
        n = sc.shape[0]
        xf = sc.reshape(n, D_FLAT)
        inv_r = torch.empty((n, 1), dtype=torch.float32, device=s.device)
        _row_inv_rms_kernel[(n,)](xf, inv_r, n, D=D_FLAT, BLOCK_D=1024, EPS=eps, num_warps=8)
        return torch.mm(xf, wi_t).float().mul_(inv_r).add_(bf)

    # Multi-modality norm split requires iterating over norm_sizes when norm_w has 3*C elements
    nw_is_mm = (norm_w is not None) and (norm_w.numel() > C)
    if num_mod == 1 and not nw_is_mm:
        pw_t = pw_bf.t().contiguous()
        for st in range(0, T, chunk):
            ed = min(T, st + chunk)
            n = ed - st
            sc = s[st:ed]
            h = _compute_h(sc, pw_t)
            if norm_w is not None:
                _mhc_sinkhorn_pre_rmsnorm_kernel[(n,)](h, sc, norm_w, h_post[st:ed], h_res[st:ed], mixed[st:ed], n, EPS=eps, C=C, BLOCK_C=1024, num_warps=8)
            else:
                _mhc_sinkhorn_pre_kernel[(n,)](h, sc, h_post[st:ed], h_res[st:ed], mixed[st:ed], n, C=C, BLOCK_C=512, num_warps=4)
    else:
        seg_sizes = sizes if num_mod > 1 else norm_sizes
        wv = pw_bf.view(num_mod, 24, D_FLAT)
        nwv = norm_w.view(-1, C) if norm_w is not None else None
        off = 0
        for i, sz in enumerate(seg_sizes):
            if sz == 0:
                continue
            wi_t = wv[i if num_mod > 1 else 0].t().contiguous()
            nwi = nwv[i if nw_is_mm else 0] if nwv is not None else None
            for st in range(off, off + sz, chunk):
                ed = min(off + sz, st + chunk)
                n = ed - st
                sc = s[st:ed]
                h = _compute_h(sc, wi_t)
                if nwi is not None:
                    _mhc_sinkhorn_pre_rmsnorm_kernel[(n,)](h, sc, nwi, h_post[st:ed], h_res[st:ed], mixed[st:ed], n, EPS=eps, C=C, BLOCK_C=1024, num_warps=8)
                else:
                    _mhc_sinkhorn_pre_kernel[(n,)](h, sc, h_post[st:ed], h_res[st:ed], mixed[st:ed], n, C=C, BLOCK_C=512, num_warps=4)
            off += sz
    return h_post, h_res, mixed


def triton_mhc_post_inplace(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor):
    T, _, C = s.shape
    _mhc_post_inplace_kernel[(T,)](s, out, h_post, h_res, T, C=C, BLOCK_C=512, num_warps=4)
