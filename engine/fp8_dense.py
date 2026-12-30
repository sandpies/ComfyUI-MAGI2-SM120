"""Clean-room tensorwise FP8 (float8_e4m3fn) dense linear packer & runner for MAGI-2.

Targets ONLY the 36 MoE-layer BF16 dense linears (keeps MM_LAYERS {0,1,38,39}, adapters,
routers, mHC, norms, and sinks in full BF16/FP32 for identity & speech fidelity):
  - attention.linear_qkv, attention.linear_g, attention.linear_proj
  - mlp.split_linear, mlp.merge_linear
  - mlp.shared_gate_up_proj, mlp.shared_down_proj
  - mlp.modality_gate_up_proj, mlp.modality_down_proj (1 scale per modality!)

Uses native PyTorch `torch._scaled_mm` tensorwise scaling (RTX 40 and 50), and int8_dense.py on older cards.
Total non_exp shrinks ~34.81 GiB -> ~22.6 GiB (-12.2 GiB!) while accelerating dense GEMMs ~2x.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time

import torch
import torch.nn.functional as F

import magi2_winio as wio
import int8_dense
from to_fp8 import to_fp8

FP8_MAX = 448.0
FP8_TARGET_SUFFIXES = (
    ".attention.linear_qkv.weight",
    ".attention.linear_g.weight",
    ".attention.linear_proj.weight",
    ".mlp.split_linear.weight",
    ".mlp.merge_linear.weight",
    ".mlp.shared_gate_up_proj.weight",
    ".mlp.shared_down_proj.weight",
    ".mlp.modality_gate_up_proj.weight",
    ".mlp.modality_down_proj.weight",
)
MM_TARGET_SUFFIXES = (
    ".mlp.modality_gate_up_proj.weight",
    ".mlp.modality_down_proj.weight",
)


def is_fp8_target(key: str) -> bool:
    if not key.startswith("block.layers."):
        return False
    li = int(key.split(".")[2])
    if li in (0, 1, 38, 39):
        return False
    return key.endswith(FP8_TARGET_SUFFIXES)


def is_mm_fp8_key(key: str) -> bool:
    return key.endswith(MM_TARGET_SUFFIXES)


def quantize_fp8_tensorwise(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight tensor to float8_e4m3fn + scalar fp32 scale."""
    wf = w.float()
    scale = (wf.abs().amax() / FP8_MAX).clamp_min(1e-12).to(torch.float32)
    q = (wf / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale


# Multiplying 8-bit floats needs compute capability 8.9 or newer (PyTorch's _scaled_mm, cuBLASLt): RTX 40 and 50.
# Older cards (RTX 30) use our INT8 multiply on the same weights. BF16, a few rows of weights at a time, is the plain way that
# always works; it also takes over for a shape INT8 does not know. MAGI2_DENSE=fp8, int8 or bf16 forces one of them.
PIECE_BYTES = 32 * 1024 * 1024  # unpacked weights on the card at any moment
_way: str | None = None


def way() -> str:
    """How this card multiplies the dense layers: "fp8", "int8" or "bf16"."""
    global _way
    if _way is None:
        forced = os.environ.get("MAGI2_DENSE", "auto").strip().lower() or "auto"
        if forced not in ("auto", "fp8", "int8", "bf16"):
            raise ValueError(f"MAGI2_DENSE must be auto, fp8, int8 or bf16, not {forced}")
        _way = forced if forced != "auto" else "fp8" if tuple(torch.cuda.get_device_capability()) >= (8, 9) else "int8"
        if _way != "fp8":
            print(f"[magi2] dense layers: no 8-bit float maths, they are multiplied in {_way.upper()}", flush=True)
    return _way


def _bf16_linear(x, w_fp8, w_scale, out, chunk: int, add: bool) -> None:
    """out = (or +=) x @ (w_fp8 * w_scale).t(). Every 8-bit float is exact in BF16, and the scale goes into the
    multiply, before its one rounding, so nothing is lost but BF16's own precision."""
    n_out, width = w_fp8.shape
    rows = max(64, PIECE_BYTES // (2 * width) // 64 * 64)
    scale = float(w_scale)
    if not x.is_contiguous():
        x = x.contiguous()
    for lo in range(0, n_out, rows):
        hi = min(n_out, lo + rows)
        w = w_fp8[lo:hi].to(torch.bfloat16).t()
        for st in range(0, x.shape[0], chunk):
            part = out[st : st + chunk, lo:hi]
            torch.addmm(part, x[st : st + chunk], w, beta=1 if add else 0, alpha=scale, out=part)
        del w  # before the next piece is unpacked


def fp8_linear_chunked(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    sizes: list[int] | None,
    num_mod: int,
    chunk: int = 16384,
    out_buf: torch.Tensor | None = None,
    add_inplace: bool = False,
) -> torch.Tensor:
    """Chunked linear over tensorwise FP8 weights (`torch._scaled_mm`, or INT8 / BF16 on cards without it, see way()).

    x: [S, K] bf16; w_fp8: [num_mod*N, K] float8_e4m3fn; w_scale: scalar (num_mod==1) or [num_mod] fp32.
    """
    S, K = x.shape
    N = w_fp8.shape[0] // num_mod
    out = out_buf if out_buf is not None else torch.empty((S, N), dtype=torch.bfloat16, device=x.device)

    def _run_seg(r_seg: torch.Tensor, wt_t: torch.Tensor, sw: torch.Tensor, o_seg: torch.Tensor):
        n_tok = r_seg.shape[0]
        if n_tok == 0:
            return
        if way() != "fp8":
            w = wt_t.t()
            if way() == "int8" and int8_dense.fits(r_seg, w, o_seg):
                return int8_dense.linear(r_seg, w, sw, o_seg, min(chunk, 4096), add_inplace)
            return _bf16_linear(r_seg, w, sw, o_seg, chunk, add_inplace)
        # Ensure cuBLASLt row-major alignment (multiple of 16 rows handled cleanly by slice/pad if needed)
        for st in range(0, n_tok, chunk):
            ed = min(n_tok, st + chunk)
            rc = r_seg[st:ed]
            m = rc.shape[0]
            rows = (m + 15) // 16 * 16
            rq, sa = to_fp8(rc.contiguous(), rows)
            if rows == m and not add_inplace and o_seg.is_contiguous():
                torch._scaled_mm(rq, wt_t, scale_a=sa, scale_b=sw, out_dtype=torch.bfloat16, out=o_seg[st:ed])
                continue
            res = torch._scaled_mm(rq, wt_t, scale_a=sa, scale_b=sw, out_dtype=torch.bfloat16)[:m]
            if add_inplace:
                o_seg[st:ed].add_(res)
            else:
                o_seg[st:ed] = res

    if num_mod == 1:
        _run_seg(x, w_fp8.t(), w_scale, out)
    else:
        wv = w_fp8.view(num_mod, N, K)
        off = 0
        for mi, sz in enumerate(sizes):
            if sz == 0:
                continue
            _run_seg(x[off : off + sz], wv[mi].t(), w_scale[mi], out[off : off + sz])
            off += sz
    return out


def pack_non_exp_fp8(src_shard: str, out_dir: str, device: str = "cuda"):
    """Offline packer: converts model-00001-of-00037.safetensors -> non_exp_fp8.{bin,json}."""
    os.makedirs(out_dir, exist_ok=True)
    bin_path = os.path.join(out_dir, "non_exp_fp8.bin")
    meta_path = os.path.join(out_dir, "non_exp_fp8.json")
    t0 = time.perf_counter()

    with open(src_shard, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    base = 8 + hlen
    min_off = min(v["data_offsets"][0] for k, v in hdr.items() if k != "__metadata__") + base
    max_end = max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__") + base
    aligned_off = (min_off // 4096) * 4096
    payload_len = max_end - aligned_off

    # One tensor at a time through a small buffer: the whole file would need 35 GB of memory.
    most = max(v["data_offsets"][1] - v["data_offsets"][0] for k, v in hdr.items() if k != "__metadata__")
    buf = wio.AlignedHostBuffer(most + 8192)
    import ctypes
    import numpy as np
    try:
        arr = np.ctypeslib.as_array((ctypes.c_uint8 * buf.size).from_address(buf.ptr))
        raw_t = torch.from_numpy(arr)
        dtype_map = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
            "I32": torch.int32,
            "I64": torch.int64,
            "U8": torch.uint8,
        }
        dt_to_name = {
            torch.bfloat16: "BF16",
            torch.float16: "F16",
            torch.float32: "F32",
            torch.int32: "I32",
            torch.int64: "I64",
            torch.uint8: "U8",
            torch.float8_e4m3fn: "F8_E4M3",
        }
        entries = {}
        scales = {}
        cur_off = 0
        n_fp8 = 0
        bytes_orig = 0
        with open(bin_path, "wb") as fout:
            def _write_tensor(name: str, t_cpu: torch.Tensor):
                nonlocal cur_off
                # Align each tensor to 256 bytes for clean coalesced H2D views
                pad = (256 - (cur_off % 256)) % 256
                if pad:
                    fout.write(b"\x00" * pad)
                    cur_off += pad
                t_c = t_cpu.contiguous()
                nb = t_c.numel() * t_c.element_size()
                mv = memoryview((ctypes.c_uint8 * nb).from_address(t_c.data_ptr()))
                fout.write(mv)
                entries[name] = {
                    "offset": cur_off,
                    "nbytes": nb,
                    "dtype": dt_to_name[t_c.dtype],
                    "shape": list(t_c.shape),
                }
                cur_off += nb

            for k in sorted(hdr.keys()):
                if k == "__metadata__":
                    continue
                v = hdr[k]
                o0, o1 = v["data_offsets"]
                page = (base + o0) // 4096 * 4096
                s_off, e_off = base + o0 - page, base + o1 - page
                bytes_orig += e_off - s_off
                if e_off > s_off:
                    wio.read_unbuffered_overlapped(src_shard, page, e_off, buf.ptr, chunk_bytes=8 * 1024 * 1024, qd=8)
                dt = dtype_map[v["dtype"]]
                t_cpu = raw_t[s_off:e_off].view(dt).view(tuple(v["shape"]))
                if is_fp8_target(k):
                    tg = t_cpu.to(device=device)
                    if is_mm_fp8_key(k):
                        q_list, s_list = [], []
                        N_mod = tg.shape[0] // 3
                        for mi in range(3):
                            qm, sm = quantize_fp8_tensorwise(tg[mi * N_mod : (mi + 1) * N_mod])
                            q_list.append(qm)
                            s_list.append(sm)
                        qg = torch.cat(q_list, dim=0)
                        sg = torch.stack(s_list, dim=0)
                    else:
                        qg, sg = quantize_fp8_tensorwise(tg)
                    _write_tensor(k, qg.cpu())
                    scales[k] = sg.cpu().tolist()
                    del tg, qg, sg
                    n_fp8 += 1
                else:
                    _write_tensor(k, t_cpu)
        # Pad file to 4096-byte boundary for FILE_FLAG_NO_BUFFERING!
        with open(bin_path, "ab") as fout:
            tail = (4096 - (cur_off % 4096)) % 4096
            if tail:
                fout.write(b"\x00" * tail)
                cur_off += tail
        meta = {
            "version": 1,
            "src_shard": os.path.basename(src_shard),
            "payload_len": cur_off,
            "n_fp8": n_fp8,
            "entries": entries,
            "scales": scales,
        }
        with open(meta_path, "w", encoding="utf-8") as fm:
            json.dump(meta, fm)
        print(
            f"[fp8-pack] DONE in {time.perf_counter()-t0:.1f}s | {n_fp8} FP8 tensors | "
            f"{bytes_orig/1024**3:.2f} GiB -> {cur_off/1024**3:.2f} GiB ({bin_path})",
            flush=True,
        )
    finally:
        buf.close()


def _selftest():
    torch.manual_seed(0)
    M, K, N = 16384, 6144, 16384
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.02
    wq, ws = quantize_fp8_tensorwise(w)
    # Warmup
    ref = F.linear(x, w)
    out = fp8_linear_chunked(x, wq, ws, None, 1, chunk=16384)
    torch.cuda.synchronize()
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    print(f"[fp8] parity cos={cos:.6f} maxdiff={(out-ref).abs().max().item():.4f}", flush=True)
    for label, fn in (("bf16", lambda: F.linear(x, w)), ("fp8", lambda: fp8_linear_chunked(x, wq, ws, None, 1, chunk=16384))):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / 10
        print(f"[fp8] {label:4s} {M}x{K}->{N}: {ms:.2f} ms", flush=True)


if __name__ == "__main__":
    import pack_paths

    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--src", default=os.path.join(pack_paths.CHECKPOINT, "base", "model-00001-of-00037.safetensors"))
    ap.add_argument("--out-dir", default=os.path.join(pack_paths.CHECKPOINT, "base"))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.pack:
        pack_non_exp_fp8(args.src, args.out_dir)
    if args.selftest:
        _selftest()
