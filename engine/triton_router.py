"""Fused Triton MoE router epilogue for MAGI-2 (E=256, TOP_K=8, ROUTE_SCALE=5.16).

Replaces eager PyTorch:
    sc = torch.sigmoid(F.linear(x.float(), rw))
    ids = (sc + rb).topk(8, dim=-1).indices.to(torch.int32)
    pr = F.normalize(sc.gather(-1, ids.long()), p=1, dim=-1, eps=1e-12) * 5.16
with cuBLAS GEMM (`logits = torch.mm(x.float(), rw.t())`) + 1 fused Triton kernel
that performs `sigmoid`, `+ bias`, exact top-8 selection in registers, and L1
normalization * ROUTE_SCALE with zero intermediate global tensors.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import gpu_code
from gpu_code import tl


@gpu_code.jit
def _router_sigmoid_topk8_kernel(
    LOGITS_ptr,  # [M, 256] fp32
    BIAS_ptr,    # [256] fp32
    IDS_ptr,     # [M, 8] int32
    PR_ptr,      # [M, 8] fp32
    M,
    ROUTE_SCALE: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    offs = tl.arange(0, E)
    logits = tl.load(LOGITS_ptr + row * E + offs).to(tl.float32)
    bias = tl.load(BIAS_ptr + offs).to(tl.float32)
    sc = tl.sigmoid(logits)
    biased = sc + bias

    # Iterative exact argmax masking for K=8 in registers (256 fits in 1 warp-group vector!)
    neg_inf = -1.0e30
    cur_b = biased
    w_sum = 0.0
    for ki in tl.static_range(0, K):
        best_val, best_idx = tl.max(cur_b, axis=0, return_indices=True)
        # Mask out selected index for next pass
        cur_b = tl.where(offs == best_idx, neg_inf, cur_b)
        # Retrieve un-biased sigmoid score of selected expert
        sel_sc = tl.sum(tl.where(offs == best_idx, sc, 0.0), axis=0)
        tl.store(IDS_ptr + row * K + ki, best_idx.to(tl.int32))
        tl.store(PR_ptr + row * K + ki, sel_sc)
        w_sum += sel_sc

    # Normalize the K stored weights in place
    inv_norm = ROUTE_SCALE / tl.maximum(w_sum, 1.0e-12)
    k_offs = tl.arange(0, K)
    pvals = tl.load(PR_ptr + row * K + k_offs)
    tl.store(PR_ptr + row * K + k_offs, pvals * inv_norm)


@gpu_code.jit
def _router_all_heads_kernel(
    LOGITS_ptr,  # [H, M, 256] fp32
    BIAS_ptr,    # [H, 256] fp32
    IDS_ptr,     # [H, M, 8] int32
    PR_ptr,      # [H, M, 8] fp32
    M,
    ROUTE_SCALE: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    if row >= M:
        return
    offs = tl.arange(0, E)
    logits = tl.load(LOGITS_ptr + (h * M + row) * E + offs).to(tl.float32)
    bias = tl.load(BIAS_ptr + h * E + offs).to(tl.float32)
    sc = tl.sigmoid(logits)
    biased = sc + bias

    neg_inf = -1.0e30
    cur_b = biased
    w_sum = 0.0
    base_o = (h * M + row) * K
    for ki in tl.static_range(0, K):
        best_val, best_idx = tl.max(cur_b, axis=0, return_indices=True)
        cur_b = tl.where(offs == best_idx, neg_inf, cur_b)
        sel_sc = tl.sum(tl.where(offs == best_idx, sc, 0.0), axis=0)
        tl.store(IDS_ptr + base_o + ki, best_idx.to(tl.int32))
        tl.store(PR_ptr + base_o + ki, sel_sc)
        w_sum += sel_sc

    inv_norm = ROUTE_SCALE / tl.maximum(w_sum, 1.0e-12)
    k_offs = tl.arange(0, K)
    pvals = tl.load(PR_ptr + base_o + k_offs)
    tl.store(PR_ptr + base_o + k_offs, pvals * inv_norm)


def triton_route_all_heads(
    x_mh: torch.Tensor, rw: torch.Tensor, rb: torch.Tensor, route_scale: float = 5.16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route ALL 16 MoE heads in 1 batched GEMM + 1 Triton kernel launch (576 -> 36 launches/step).

    x_mh: [M, H, D] bf16, rw: [H, E, D] fp32, rb: [H, E] fp32 -> ids/pr: [H, M, 8].
    """
    M, H, D = x_mh.shape
    E = rw.shape[1]
    xh = x_mh.permute(1, 0, 2).contiguous().float()
    logits = torch.bmm(xh, rw.transpose(1, 2))
    ids = torch.empty((H, M, 8), dtype=torch.int32, device=x_mh.device)
    pr = torch.empty((H, M, 8), dtype=torch.float32, device=x_mh.device)
    _router_all_heads_kernel[(M, H)](logits, rb, ids, pr, M, ROUTE_SCALE=route_scale, E=E, K=8, num_warps=4)
    return ids, pr


def triton_route_topk8(
    x: torch.Tensor, rw: torch.Tensor, rb: torch.Tensor, route_scale: float = 5.16
) -> tuple[torch.Tensor, torch.Tensor]:
    M = x.shape[0]
    logits = F.linear(x.float(), rw)
    ids = torch.empty((M, 8), dtype=torch.int32, device=x.device)
    pr = torch.empty((M, 8), dtype=torch.float32, device=x.device)
    _router_sigmoid_topk8_kernel[(M,)](logits, rb, ids, pr, M, ROUTE_SCALE=route_scale, E=256, K=8, num_warps=4)
    return ids, pr


def _bench():
    import time

    torch.manual_seed(0)
    M, D, E, K = 16384, 512, 256, 8
    x = torch.randn((M, D), dtype=torch.bfloat16, device="cuda")
    rw = torch.randn((E, D), dtype=torch.float32, device="cuda") * 0.05
    rb = torch.randn((E,), dtype=torch.float32, device="cuda") * 0.02

    def eager():
        sc = torch.sigmoid(F.linear(x.float(), rw))
        ids = (sc + rb).topk(K, dim=-1).indices.to(torch.int32)
        pr = F.normalize(sc.gather(-1, ids.long()), p=1, dim=-1, eps=1e-12) * 5.16
        return ids, pr

    # Warmup & parity
    id_e, pr_e = eager()
    id_t, pr_t = triton_route_topk8(x, rw, rb, 5.16)
    torch.cuda.synchronize()
    exact_match = (id_e == id_t).float().mean().item()
    pr_diff = (pr_e - pr_t).abs().max().item()
    print(f"[router] parity: exact_id_match={exact_match*100:.4f}% max_pr_diff={pr_diff:.2e}", flush=True)

    iters = 50
    for name, fn in (("eager", eager), ("triton", lambda: triton_route_topk8(x, rw, rb, 5.16))):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / iters
        proj_s = ms * 16 * 36 * (119713 / M) / 1000
        print(f"[router] {name:6s}: {ms:.3f} ms/chunk(16k) -> ~{proj_s:.2f} s/step @ 720p (119.7k tok)", flush=True)


if __name__ == "__main__":
    _bench()
