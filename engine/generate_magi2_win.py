"""Native Windows 11 single-GPU RTX 5090 (SM120) MAGI-2 (482B NVFP4) runner.

Combines every verified Stage 1-3 optimization:
  - Single contiguous `cudaHostRegister` slab for non_experts (~5-8s pin vs 85s!).
  - Unbuffered async OVERLAPPED dual-drive streaming via `magi2_winio.py`
    (first folder: shard 1 + 20 MoE layers, second folder: 16 MoE layers, or everything in one;
    strict EOF / payload byte validation).
  - Double-buffered GPU dual-stream async `moe_h2d` overlap (2 x 864 MiB ring).
  - `int64`-indexed `triton_mhc.py` (safe at S=119,713+ / 184k+ tokens).
  - Official FlashInfer Triton Sage BSA (handles both 0.7.7 and 0.7.8 APIs).
  - Subsampled GPU joint video+audio FBC ([::16] video + all audio, ~0.36 GiB VRAM).
  - Native 540p / 720p @ 25 fps (no bicubic latent jump artifacts).
  - Hash-keyed conditioning cache (`prompt_cache_key.py`) or direct `--text-cache`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import importlib.machinery
import json
import os
import struct
import sys
import time
import types
import warnings

warnings.filterwarnings("ignore")

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
import pack_paths

pack_paths.add_to_path()

import contextlib
import io
import logging
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

# Silence FlashInfer/CUTLASS DSLDeprecationWarning flood on import; dump buffer if import fails.
_fi_stderr = io.StringIO()
try:
    with warnings.catch_warnings(), contextlib.redirect_stderr(_fi_stderr):
        warnings.simplefilter("ignore")
        import flashinfer.fused_moe as fmoe
        import flashinfer.cute_dsl.sparse.bsa_attn_sm120 as bsa
        from flashinfer.cute_dsl.sparse.bsa_utils.sage_quant_sm120 import quantize_sage_q_sm120, quantize_sage_kv_sm120
except Exception:
    sys.stderr.write(_fi_stderr.getvalue())
    raise
logging.getLogger("flashinfer").setLevel(logging.ERROR)
logging.getLogger("cutlass").setLevel(logging.ERROR)
import inspect

import win_vram

_SAGE_HAS_RET_KMEAN = "return_k_mean" in inspect.signature(quantize_sage_kv_sm120).parameters
_SAGE_HAS_RET_LSE = "return_lse" in inspect.signature(bsa.bsa_attn_sm120_blk64_sage_fwd).parameters
_SAGE_KV_SIZES = "block_sizes" in inspect.signature(quantize_sage_kv_sm120).parameters
_SAGE_FWD_SIZES = "block_sizes" in inspect.signature(bsa.bsa_attn_sm120_blk64_sage_fwd).parameters
_BF16_FWD_SIZES = "block_sizes" in inspect.signature(bsa.bsa_attn_sm120_blk64_fwd).parameters

import fp8_dense
import magi2_winio as wio
import prompt_cache_key as pck
import triton_mhc
import triton_rope_gate
import triton_router


def _sdpa_flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, return_attn_probs=False):
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    out = F.scaled_dot_product_attention(
        qt, kt, vt, dropout_p=dropout_p, is_causal=causal,
        scale=softmax_scale, enable_gqa=(q.shape[2] != k.shape[2]),
    ).transpose(1, 2).contiguous()
    return (out, None, None) if return_attn_probs else out


_fa_stub = types.ModuleType("flash_attn")
_fa_stub.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
_fa_stub.flash_attn_func = _sdpa_flash_attn_func
sys.modules.setdefault("flash_attn", _fa_stub)

from inference.common.magi2_config import DataProxyConfig
from inference.model.ear_vae import AudioVAE
from inference.model.magi2 import AUDIO, TEXT, VIDEO, FourierRope, rms_norm
import triton
import triton.language as tl
from inference.model.turbo_vaed import get_turbo_vaed
from inference.pipeline.data_proxy import References, Sequence
from inference.pipeline.pipeline import SIZES, _shift, latent_lengths, sample_noise, save_video, tail_frames

C_ROOT = pack_paths.CHECKPOINT
D_ROOT = pack_paths.CHECKPOINT_2 or C_ROOT
C_BASE = os.path.join(C_ROOT, "base")
D_BASE = os.path.join(D_ROOT, "base")
TURBO_VAE_DIR = os.path.join(C_ROOT, "turbo_vae")
AUDIO_VAE_DIR = os.path.join(C_ROOT, "ear_vae")
AUDIO_STATS = os.path.join(C_BASE, "audio_latent_stats.safetensors")

D_LAYERS = {3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 32, 35}
DRIVE_ROOTS: list[str] = [C_BASE, D_BASE]
LAYER_DRIVE: dict[int, int] = {
    li: (1 if li in D_LAYERS else 0) for li in range(2, 38)
}


def configure_drives(roots: list[str]) -> None:
    """Configure 1 or more shard directories; balances/assigns layers 2..37 to drives that hold them."""
    global DRIVE_ROOTS, LAYER_DRIVE, _SHARD_META
    clean = [os.path.abspath(r) for r in roots if r and r.strip()]
    if not clean:
        raise ValueError("configure_drives requires at least one directory")
    DRIVE_ROOTS = clean
    _SHARD_META.clear()
    new_map: dict[int, int] = {}
    if len(clean) == 1:
        for li in range(2, 38):
            fn = f"model-{li:05d}-of-00037.safetensors"
            if not os.path.isfile(os.path.join(clean[0], fn)):
                raise FileNotFoundError(f"Missing MoE shard {fn} in {clean[0]}")
            new_map[li] = 0
    elif len(clean) == 2 and all(
        os.path.isfile(os.path.join(clean[1 if li in D_LAYERS else 0], f"model-{li:05d}-of-00037.safetensors"))
        for li in range(2, 38)
    ):
        for li in range(2, 38):
            new_map[li] = 1 if li in D_LAYERS else 0
    else:
        rr = 0
        for li in range(2, 38):
            fn = f"model-{li:05d}-of-00037.safetensors"
            avail = [i for i, root in enumerate(clean) if os.path.isfile(os.path.join(root, fn))]
            if not avail:
                raise FileNotFoundError(f"Missing MoE shard {fn} in any configured drive: {clean}")
            new_map[li] = avail[rr % len(avail)]
            rr += 1
    LAYER_DRIVE = new_map
    counts = [sum(1 for v in LAYER_DRIVE.values() if v == i) for i in range(len(clean))]
    print(f"[stream] Drives configured: {list(zip(clean, counts))}", flush=True)


# Layers the first drive takes over when it is much faster. 23 layers against 16 breaks even at 1.44 times the speed.
SWING_LAYERS = (7, 15, 23)
SWING_RATIO = 1.5


def rebalance(speeds: list[float]) -> bool:
    """After a measured step: give the faster first drive more layers, if it holds a copy of the same size.
    Only for the standard split; own drive lists and one-drive setups stay as they are."""
    if len(DRIVE_ROOTS) != 2 or min(speeds) <= 0 or speeds[0] < SWING_RATIO * speeds[1]:
        return False
    if any(drive != (1 if li in D_LAYERS else 0) for li, drive in LAYER_DRIVE.items()):
        return False
    for li in SWING_LAYERS:
        one, two = (os.path.join(root, f"model-{li:05d}-of-00037.safetensors") for root in DRIVE_ROOTS)
        if not os.path.isfile(one) or os.path.getsize(one) != os.path.getsize(two):
            return False
    LAYER_DRIVE.update({li: 0 for li in SWING_LAYERS})
    return True


_ENV_DRIVES = os.environ.get("MAGI2_DRIVES", "").strip()
if _ENV_DRIVES:
    configure_drives(_ENV_DRIVES.split(";"))

NUM_LAYERS = 40
MM_LAYERS = {0, 1, 38, 39}
MOE_LAYERS = set(range(2, 38))
HIDDEN = 6144
NUM_STREAM = 4
HQ, HKV, HD = 64, 8, 128
LONG_FILM = 150_000  # tokens; 5 s at 720p and 25 fps is 120,000
WIDE_ROWS = 2048  # rows at a time where all four streams are needed in FP32 (100 KB a row)
BLOCK_WIDTHS = (HQ * HD, (HQ + 2 * HKV) * HD, HIDDEN)  # the areas a, b and c of _big_blocks, per token
MOE_HEADS = 16
E = 256
D_HEAD = 512
I_EXP = 2048
TOP_K = 8
ROUTE_SCALE = 5.16
PART_STRIDE = 864 * 1024**2 + 4 * 4096
PARTS_PER_DRIVE = 8


@triton.jit
def _swiglu7_bf16_kernel(X, Y, N, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    # X is a contiguous matrix with [gate | linear] in each row.
    src = idx + (idx // WIDTH) * WIDTH
    gate = tl.load(X + src, mask=idx < N, other=0.).to(tl.float32)
    linear = tl.load(X + src + WIDTH, mask=idx < N, other=0.).to(tl.float32)
    gate = tl.minimum(gate, 7.)
    linear = tl.maximum(-7., tl.minimum(linear, 7.))
    y = gate * tl.sigmoid(1.702 * gate) * (linear + 1.)
    tl.store(Y + idx, y, mask=idx < N)


def _swiglu7_bf16(x):
    rows, cols = x.shape
    assert cols % 2 == 0
    y = torch.empty((rows, cols // 2), device=x.device, dtype=torch.bfloat16)
    _swiglu7_bf16_kernel[(triton.cdiv(y.numel(), 1024),)](
        x.contiguous(), y, y.numel(), WIDTH=cols // 2, BLOCK=1024)
    return y


def _find_cudart():
    for dll in ("cudart64_13.dll", "cudart64_12.dll", "cudart64_130.dll", "cudart64_120.dll"):
        try:
            c = ctypes.CDLL(dll)
            c.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
            c.cudaHostRegister.restype = ctypes.c_int
            c.cudaHostUnregister.argtypes = [ctypes.c_void_p]
            c.cudaHostUnregister.restype = ctypes.c_int
            return c
        except OSError:
            pass
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    for fn in os.listdir(torch_lib):
        if fn.lower().startswith("cudart64_") and fn.lower().endswith(".dll"):
            c = ctypes.CDLL(os.path.join(torch_lib, fn))
            c.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
            c.cudaHostRegister.restype = ctypes.c_int
            c.cudaHostUnregister.argtypes = [ctypes.c_void_p]
            c.cudaHostUnregister.restype = ctypes.c_int
            return c
    raise RuntimeError("Could not locate cudart64_*.dll")


_CUDART = _find_cudart()


def _shard_path(layer_idx: int) -> str:
    root = DRIVE_ROOTS[LAYER_DRIVE[layer_idx]]
    return os.path.join(root, f"model-{layer_idx:05d}-of-00037.safetensors")


_SHARD_META = {}


def _drive_of(layer_idx: int) -> int:
    return LAYER_DRIVE[layer_idx]


def _next_layer_on_drive(start_li: int, drv: int):
    for k in range(start_li, 38):
        if k in MOE_LAYERS and _drive_of(k) == drv:
            return k
    return None


def _get_shard_meta(layer_idx: int):
    shard = _shard_path(layer_idx)
    if shard not in _SHARD_META:
        with open(shard, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        min_off = min(v["data_offsets"][0] for k, v in hdr.items() if k != "__metadata__") + base
        max_end = max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__") + base
        aligned_off = (min_off // 4096) * 4096
        payload_len = max_end - aligned_off
        plan = []
        for p in range(8):
            pg = f"block.layers.{layer_idx}.mlp.moe_mlp.W_gate_up.part_{p}"
            pd = f"block.layers.{layer_idx}.mlp.moe_mlp.W_down.part_{p}"
            for k in (f"{pg}.qweight", f"{pg}.scales_swizzled", f"{pd}.qweight", f"{pd}.scales_swizzled"):
                o0, o1 = hdr[k]["data_offsets"]
                plan.append((base + o0 - aligned_off, o1 - o0))
        _SHARD_META[shard] = (shard, aligned_off, payload_len, plan)
    return _SHARD_META[shard]


class PinnedWinSlot:
    """Page-aligned VirtualAlloc slot (+ optional cudaHostRegister) for Windows OVERLAPPED reads."""

    def __init__(self, nbytes: int, pin: bool = True):
        self.buf = wio.AlignedHostBuffer(nbytes)
        self.pinned = False
        if pin:
            rc = _CUDART.cudaHostRegister(ctypes.c_void_p(self.buf.ptr), ctypes.c_size_t(self.buf.size), ctypes.c_uint(0))
            if rc == 0:
                self.pinned = True
            else:
                print(f"[stream] NOTE: cudaHostRegister({self.buf.size/1024**3:.2f} GiB) rc={rc} -> falling back to unpinned VirtualAlloc", flush=True)
        arr = np.ctypeslib.as_array((ctypes.c_uint8 * self.buf.size).from_address(self.buf.ptr))
        self.raw_t = torch.from_numpy(arr)
        self.part_times = []  # seconds of pure reading, one per 864 MiB part

    def load_part(self, layer_idx: int, part: int, previous_copy):
        # Each drive owns eight independent 864 MiB regions. Refill a region
        # as soon as its H2D completes, while the GPU works on other heads.
        shard, a_off, _, plan = _get_shard_meta(layer_idx)
        shapes = ((512, 4096, 256), (512, 131072), (512, 512, 1024), (512, 65536))
        if previous_copy is not None:
            previous_copy.synchronize()
        pos = (part % PARTS_PER_DRIVE) * PART_STRIDE
        if pos + PART_STRIDE > self.buf.size:
            raise ValueError("Expert staging slot is too small")
        tensors = []
        t0 = time.perf_counter()
        for (off, length), shape in zip(plan[4 * part:4 * part + 4], shapes):
            # The header can end inside a sector. Each field has its own
            # extra page so unbuffered tail reads cannot overwrite a neighbor.
            skip = off % 4096
            if length != int(np.prod(shape)) or length % 4096:
                raise ValueError(f"Unexpected expert field size {length} in {shard}")
            wio.read_unbuffered_overlapped(shard, a_off + off - skip, length + skip,
                                           self.buf.ptr + pos, chunk_bytes=8 * 1024 * 1024, qd=8)
            tensors.append(self.raw_t[pos + skip:pos + skip + length].view(shape))
            pos += length + 4096
        self.part_times.append(time.perf_counter() - t0)
        return tensors

    def close(self):
        if getattr(self, "buf", None) is not None and self.buf.ptr:
            if self.pinned:
                _CUDART.cudaHostUnregister(ctypes.c_void_p(self.buf.ptr))
                self.pinned = False
            self.buf.close()
            self.buf = None


def rms_norm_chunked(x: torch.Tensor, weight, sizes: list[int], eps: float, out_dtype: torch.dtype, chunk: int = 16384) -> torch.Tensor:
    """Bit-exact chunked RMSNorm (eliminates 3.66+ GiB FP32 spikes at 720p)."""
    S = x.shape[0]
    if S <= chunk:
        return rms_norm(x, weight, sizes, eps, out_dtype)
    out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
    if weight is not None and weight.numel() > x.shape[-1]:
        wv = weight.view(len(sizes), x.shape[-1])
        off = 0
        for mi, sz in enumerate(sizes):
            for st in range(off, off + sz, chunk):
                ed = min(off + sz, st + chunk)
                out[st:ed] = rms_norm(x[st:ed], wv[mi], [], eps, out_dtype)
            off += sz
        return out
    for st in range(0, S, chunk):
        ed = min(S, st + chunk)
        out[st:ed] = rms_norm(x[st:ed], weight, [], eps, out_dtype)
    return out


def grouped_linear_chunked(x, w, sizes, num_mod, chunk, out=None):
    S = x.shape[0]
    if num_mod == 1:
        if S <= chunk:
            return F.linear(x, w) if out is None else out.copy_(F.linear(x, w))
        out = x.new_empty(S, w.shape[0]) if out is None else out
        for st in range(0, S, chunk):
            ed = min(S, st + chunk)
            out[st:ed] = F.linear(x[st:ed], w)
        return out
    out_f, in_f = w.shape[0] // num_mod, w.shape[1]
    wv = w.view(num_mod, out_f, in_f)
    out = x.new_empty(S, out_f) if out is None else out
    for i, (r, o) in enumerate(zip(x.split(sizes), out.split(sizes))):
        n = r.shape[0]
        if n == 0:
            continue
        wi_t = wv[i].t()
        for st in range(0, n, chunk):
            ed = min(n, st + chunk)
            torch.mm(r[st:ed], wi_t, out=o[st:ed])
    return out


def apply_rope(x, rope):
    half = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()


def to_b12x_mma_6d_swapped_gu(sf_u8, n_dim, k_dim):
    e = sf_u8.shape[0]
    m_tiles = n_dim // 128
    k_tiles = (k_dim // 16) // 4
    s6 = sf_u8.reshape(e, m_tiles, k_tiles, 32, 4, 4).permute(3, 4, 1, 5, 2, 0)
    if n_dim == 2 * I_EXP:
        half_m = m_tiles // 2
        s6 = torch.cat([s6[:, :, half_m:], s6[:, :, :half_m]], dim=2)
    return s6.contiguous()


def _change(now, before):
    return torch.cat([(a.float() - b.float()).to(torch.bfloat16) for a, b in zip(now.split(1024), before.split(1024))])


def _distance(now, before) -> float:
    """How far two states are apart, relative to the earlier one. In pieces: long films have no room for FP32 copies."""
    pairs = [((a.float() - b.float()).abs().sum(), b.float().abs().sum()) for a, b in zip(now.split(1024), before.split(1024))]
    apart, size = (torch.stack(part).double().sum() for part in zip(*pairs))
    return (apart / size.clamp_min(1e-6)).item()


def chunked_attn_sinks_sage(q, k, v, sinks, valid, keep_frac, tail_keep_blocks=8, out=None):
    blk = 64
    nb = (valid + blk - 1) // blk
    s_pad = nb * blk
    k_sel = nb if keep_frac >= 0.999 else min(nb, max(tail_keep_blocks + 2, int(round(nb * keep_frac))))
    pad = s_pad - valid
    # A zero key still contributes to softmax. Exclude padding from both the
    # K/V statistics and the denominator used for learned attention sinks.
    sizes_kw = {}
    if pad:
        counts = torch.full((nb,), blk, device=q.device, dtype=torch.int32)
        counts[-1] = blk - pad
        sizes_kw = {"block_sizes": counts}
    kv_kw = sizes_kw if _SAGE_KV_SIZES else {}
    fwd_kw = sizes_kw if (_SAGE_FWD_SIZES if _SAGE_HAS_RET_LSE else _BF16_FWD_SIZES) else {}
    out_full = torch.zeros_like(q) if out is None else out.zero_()
    q2k_dense = torch.arange(nb, device="cuda", dtype=torch.int32).view(1, 1, 1, nb).expand(1, 8, nb, nb).contiguous() if k_sel >= nb else None
    blk_idx = torch.arange(nb, device="cuda")
    tail_start = max(0, nb - tail_keep_blocks)
    for g in range(HKV):
        qg = q[:valid, g * 8 : (g + 1) * 8]
        kg = k[:valid, g : g + 1]
        vg = v[:valid, g : g + 1]
        if pad > 0:
            qg = F.pad(qg, (0, 0, 0, 0, 0, pad))
            kg = F.pad(kg, (0, 0, 0, 0, 0, pad))
            vg = F.pad(vg, (0, 0, 0, 0, 0, pad))
        if q2k_dense is not None:
            q2k = q2k_dense
        else:
            # In pieces: an FP32 copy of the whole length is 0.9 GiB in a 10 s film.
            qm = torch.cat([part.float().mean(dim=1) for part in qg.view(nb, blk, 8, HD).split(512)]).permute(1, 0, 2)
            km = kg.view(nb, blk, 1, HD).float().mean(dim=1)[:, 0]
            sc = torch.matmul(qm, km.t())
            sc[:, :, tail_start:] = 1e9
            sc[:, blk_idx, blk_idx] = 1e9
            q2k = sc.topk(k_sel, dim=-1).indices.sort(dim=-1).values.to(torch.int32).unsqueeze(0).contiguous()
        if _SAGE_HAS_RET_LSE:
            q_bhsd = qg.permute(1, 0, 2).unsqueeze(0).contiguous()
            k_bhsd = kg.permute(1, 0, 2).unsqueeze(0).contiguous()
            v_bhsd = vg.permute(1, 0, 2).unsqueeze(0).contiguous()
            del qg, kg, vg
            q_i8, q_scale = quantize_sage_q_sm120(q_bhsd)
            if _SAGE_HAS_RET_KMEAN:
                k_i8, v_f8, k_scale, v_scale, k_mean = quantize_sage_kv_sm120(k_bhsd, v_bhsd, return_k_mean=True, **kv_kw)
            else:
                k_i8, v_f8, k_scale, v_scale = quantize_sage_kv_sm120(k_bhsd, v_bhsd, **kv_kw)
                k_mean = k_bhsd[:, :, :valid if kv_kw else s_pad].float().mean(dim=2)
            del k_bhsd, v_bhsd
            og, lse = bsa.bsa_attn_sm120_blk64_sage_fwd(
                q_i8, k_i8, v_f8, q_scale, k_scale, v_scale, q2k, k_sel,
                backend="cute_dsl", return_lse=True, **fwd_kw,
            )
            del q_i8, k_i8, v_f8, q_scale, k_scale, v_scale
            k_corr = torch.cat([torch.einsum("bhsd,bkd->bhs", part.float(), k_mean.float()) for part in q_bhsd[:, :, :valid].split(32768, dim=2)], dim=2) * (HD ** -0.5)
            del q_bhsd, k_mean
            lse_true = lse[0, :, :valid].float() + k_corr[0]
            del lse, k_corr
            sg = sinks[g * 8 : (g + 1) * 8].float()
            wt = torch.sigmoid(lse_true - sg[:, None])
            for st in range(0, valid, 32768):  # in FP32 the whole length would need gigabytes in a long film
                ed = min(valid, st + 32768)
                out_full[st:ed, g * 8 : (g + 1) * 8] = (og[0, :, st:ed].float() * wt[:, st:ed, None]).transpose(0, 1).to(q.dtype)
            del og, lse_true, wt
        else:
            # FlashInfer 0.7.7 Windows wheel: BF16 SM120 block-64 sparse supports return_lse=True cleanly
            og, lse = bsa.bsa_attn_sm120_blk64_fwd(qg[None], kg[None], vg[None], q2k, k_sel, return_lse=True, **fwd_kw)
            sg = sinks[g * 8 : (g + 1) * 8].float()
            wt = torch.sigmoid(lse[0, :, :valid].transpose(0, 1).float() - sg)
            out_full[:valid, g * 8 : (g + 1) * 8] = (og[0, :valid].float() * wt[..., None]).to(q.dtype)
            del og, lse, wt, qg, kg, vg
    return out_full


def load_non_exp_single_slab(shard_path: str, pin: bool = False):
    """Load entire non_experts shard (~34.81 GiB) into ONE contiguous VirtualAlloc slab!

    On Windows WDDM2, leaving the 34.81 GiB non_exp slab unpinned keeps the driver's
    pinning/commit quota free for the 2 x 6.75 GiB MoE DMA ring and GPU cudaMallocs.
    """
    t0 = time.perf_counter()
    with open(shard_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    base = 8 + hlen
    min_off = min(v["data_offsets"][0] for k, v in hdr.items() if k != "__metadata__") + base
    max_end = max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__") + base
    aligned_off = (min_off // 4096) * 4096
    payload_len = max_end - aligned_off
    slab = PinnedWinSlot(payload_len, pin=pin)
    wio.read_unbuffered_overlapped(shard_path, aligned_off, payload_len, slab.buf.ptr, chunk_bytes=8 * 1024 * 1024, qd=8)
    dtype_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "I32": torch.int32,
        "I64": torch.int64,
        "U8": torch.uint8,
    }
    tensors = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        o0, o1 = v["data_offsets"]
        s_off = base + o0 - aligned_off
        e_off = base + o1 - aligned_off
        dt = dtype_map[v["dtype"]]
        tensors[k] = slab.raw_t[s_off:e_off].view(dt).view(tuple(v["shape"]))
    print(f"[stream] Loaded {len(tensors)} non-expert tensors ({payload_len/1024**3:.2f} GiB) in 1 contiguous slab in {time.perf_counter()-t0:.1f}s!", flush=True)
    return slab, tensors


def load_non_exp_fp8_single_slab(dir_path: str, pin: bool = False):
    """Load packed tensorwise FP8 non_exp (~22.6 GiB) into 1 contiguous slab via OVERLAPPED I/O."""
    t0 = time.perf_counter()
    meta_path = os.path.join(dir_path, "non_exp_fp8.json")
    bin_path = os.path.join(dir_path, "non_exp_fp8.bin")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    payload_len = int(meta["payload_len"])
    slab = PinnedWinSlot(payload_len, pin=pin)
    wio.read_unbuffered_overlapped(bin_path, 0, payload_len, slab.buf.ptr, chunk_bytes=8 * 1024 * 1024, qd=8)
    dtype_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "I32": torch.int32,
        "I64": torch.int64,
        "U8": torch.uint8,
        "F8_E4M3": torch.float8_e4m3fn,
    }
    tensors = {}
    for k, info in meta["entries"].items():
        s_off = int(info["offset"])
        nb = int(info["nbytes"])
        dt = dtype_map[info["dtype"]]
        tensors[k] = slab.raw_t[s_off : s_off + nb].view(dt).view(tuple(info["shape"]))
    scales = {
        k: torch.tensor(v, dtype=torch.float32, device="cuda")
        for k, v in meta["scales"].items()
    }
    print(
        f"[stream] Loaded {len(tensors)} FP8/mixed non-expert tensors ({payload_len/1024**3:.2f} GiB, "
        f"{meta['n_fp8']} FP8) in 1 contiguous slab in {time.perf_counter()-t0:.1f}s!",
        flush=True,
    )
    return slab, tensors, scales


class RuntimeLoraBank:
    """Lossless unmerged runtime LoRA (full FP32 A/B on GPU — prevents BF16 rounding of tiny DMD2 deltas)."""

    def __init__(self, lora_path: str, strength: float = 1.0, device: str = "cuda"):
        t0 = time.perf_counter()
        self.mods: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        with safe_open(lora_path, framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
            rank = float(meta.get("lora_rank", 32.0))
            alpha = float(meta.get("lora_alpha", rank))
            self.scale = (alpha / rank) * strength
            for ka in sorted(k for k in sf.keys() if k.endswith(".lora_A")):
                kb = ka[:-1] + "B"
                wkey = ka[:-7] + ".weight"
                A = sf.get_tensor(ka).to(device=device, dtype=torch.float32).contiguous()
                B = sf.get_tensor(kb).to(device=device, dtype=torch.float32).contiguous()
                self.mods[wkey] = (A, B)
        mb = sum((a.numel() + b.numel()) * 4 for a, b in self.mods.values()) / 1024**2
        print(
            f"[lora-rt] Loaded {len(self.mods)} runtime FP32 LoRA modules from {os.path.basename(lora_path)} "
            f"(scale={self.scale:.3f}, {mb:.1f} MiB VRAM) in {time.perf_counter()-t0:.2f}s!",
            flush=True,
        )

    def has(self, wkey: str) -> bool:
        return wkey in self.mods

    def add_chunk(self, wkey: str, x_c: torch.Tensor, out_c: torch.Tensor, mod_idx: int | None = None):
        entry = self.mods.get(wkey)
        if entry is None:
            return
        A, B = entry
        if mod_idx is not None:
            A, B = A[mod_idx], B[mod_idx]
        n = x_c.shape[0]
        step = 4096
        for st in range(0, n, step):
            ed = min(n, st + step)
            h = (x_c[st:ed].float() @ A.t()) * self.scale
            out_c[st:ed].add_((h @ B.t()).to(out_c.dtype))

    def add_grouped(self, wkey: str, x: torch.Tensor, out: torch.Tensor, sizes: list[int] | None, num_mod: int, chunk: int):
        if wkey not in self.mods:
            return
        if num_mod == 1:
            S = x.shape[0]
            for st in range(0, S, chunk):
                ed = min(S, st + chunk)
                self.add_chunk(wkey, x[st:ed], out[st:ed])
        else:
            off = 0
            for mi, sz in enumerate(sizes):
                for st in range(off, off + sz, chunk):
                    ed = min(off + sz, st + chunk)
                    self.add_chunk(wkey, x[st:ed], out[st:ed], mod_idx=mi)
                off += sz


class StreamingMagi2Win:
    def __init__(
        self,
        device="cuda",
        keep_frac_late=0.15,
        dense_first_n=2,
        first_step_keep=None,
        chunk=16384,
        moe_chunk=32768,
        fbc_v_thresh=0.065,
        fbc_a_thresh=0.115,
        fbc_max_consec=1,
        vram_cache_gib=4.5,
        bounce_mib=1280,
        use_fp8_dense: str = "auto",
    ):
        self.device = device
        self.keep_frac_late = keep_frac_late
        self.dense_first_n = dense_first_n
        self.first_step_keep = first_step_keep
        self.chunk = chunk
        self.moe_chunk = moe_chunk
        self.fbc_v_thresh = fbc_v_thresh
        self.fbc_a_thresh = fbc_a_thresh
        self.fbc_max_consec = fbc_max_consec
        self.vram_cache_gib = float(vram_cache_gib)
        self.bounce_mib = int(bounce_mib)
        self.vram_cache: dict[str, torch.Tensor] = {}
        self.check_stop = None  # called before every layer
        self.fp8_scales: dict[str, torch.Tensor] = {}
        self.lora_bank: RuntimeLoraBank | None = None
        self._vram_cache_built = False
        self._big = None
        self.step_idx = 0
        self.prev_l1_vid = None
        self.prev_l1_aud = None
        self.prev_out = None
        self.consec_skips = 0
        self.total_skips = 0
        self.cur_v_gen = 0
        self.rope_mod = FourierRope(HIDDEN // HQ, multimodal=True).to(device)

        _ = torch.zeros(1, device=device)
        torch.cuda.synchronize()
        fp8_meta = os.path.join(C_BASE, "non_exp_fp8.json")
        fp8_bin = os.path.join(C_BASE, "non_exp_fp8.bin")
        want_fp8 = (use_fp8_dense == "on") or (use_fp8_dense == "auto" and os.path.isfile(fp8_meta) and os.path.isfile(fp8_bin))
        if want_fp8:
            self.non_exp_slab, self.non_exp, self.fp8_scales = load_non_exp_fp8_single_slab(C_BASE, pin=False)
        else:
            self.non_exp_slab, self.non_exp = load_non_exp_single_slab(os.path.join(C_BASE, "model-00001-of-00037.safetensors"), pin=False)
        self.is_fp8 = bool(self.fp8_scales)
        n_drives = len(DRIVE_ROOTS)
        self.pinned_slots = [PinnedWinSlot(PARTS_PER_DRIVE * PART_STRIDE, pin=True) for _ in range(n_drives)]
        self.bounce_slot = None
        if self.bounce_mib > 0:
            bs = PinnedWinSlot(self.bounce_mib * 1024 * 1024, pin=True)
            if bs.pinned:
                self.bounce_slot = bs
                print(f"[stream] Pinned DMA bounce buffer: {self.bounce_mib} MiB ready", flush=True)
            else:
                bs.close()
        self.ex_d = [ThreadPoolExecutor(max_workers=1) for _ in range(n_drives)]

        self.g_slots = [
            (
                torch.empty((512, 4096, 256), dtype=torch.uint8, device=device),
                torch.empty((512, 131072), dtype=torch.uint8, device=device),
                torch.empty((512, 512, 1024), dtype=torch.uint8, device=device),
                torch.empty((512, 65536), dtype=torch.uint8, device=device),
            )
            for _ in range(2)
        ]
        self.h2d_stream = torch.cuda.Stream(device=device)
        self.h2d_done = [None, None]
        self.comp_done = [torch.cuda.Event(), torch.cuda.Event()]
        for ev in self.comp_done:
            ev.record(torch.cuda.current_stream(device))
        self.ne_stream = torch.cuda.Stream(device=device)
        self.ne_pending = [None, None]
        self.ne_index = 0
        print(f"[stream] Windows part prefetch active | mHC={triton_mhc.__file__}", flush=True)
        self.w1_alpha = torch.full((E,), 1.0 / 1024.0, device=device, dtype=torch.float32)
        self.w2_alpha = torch.full((E,), 1.0 / 1024.0, device=device, dtype=torch.float32)
        self.fc2_in = torch.ones((E,), device=device, dtype=torch.float32)
        self.in_gs = torch.ones((), device=device, dtype=torch.float32)

    def invalidate_vram_cache(self):
        self.vram_cache.clear()
        self._vram_cache_built = False
        self._big = None

    def _big_blocks(self, S: int):
        """The step's four large blocks, kept for all layers and steps. Every layer needs the same sizes; asking for them
        anew each time left the free memory in pieces, and a 10 s film ran out with 10 GiB free."""
        if self._big is None or self._big[0].shape[0] != S * HIDDEN * NUM_STREAM:
            self.invalidate_vram_cache()  # another film length: room for the blocks first, then for the cache
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self._big = [torch.empty(S * w, dtype=torch.bfloat16, device=self.device) for w in (HIDDEN * NUM_STREAM, *BLOCK_WIDTHS)]
            free, win = torch.cuda.mem_get_info()[0], win_vram.read()
            if win:  # what Windows lets us use, not what is empty: beyond it the film is moved to normal RAM
                free = min(free, win["budget"] - win["on_card"])
            self._spare = free - S * 20 * 1024 - int(1.5 * 1024**3)  # the rest is for short-lived tensors
        return self._big

    def _populate_vram_cache(self):
        if self._vram_cache_built:
            return
        self._vram_cache_built = True
        budget = min(int(self.vram_cache_gib * 1024**3), self._spare)
        if budget <= 0:
            return
        t0 = time.perf_counter()
        used = 0
        # Prioritize tiny high-frequency tensors first (adapters, routers, mHC, norms/sinks), then attention weights.
        def _prio(k: str) -> tuple[int, int]:
            if not k.startswith("block.layers."):
                return (0, 0)
            if ".router." in k:
                return (1, 0)
            if ".mhc_" in k:
                return (2, 0)
            if ".attention.sinks" in k or "_norm." in k:
                return (3, 0)
            if ".attention." in k:
                return (4, int(k.split(".")[2]))
            return (5, int(k.split(".")[2]))
        for k in sorted(self.non_exp.keys(), key=_prio):
            src = self.non_exp[k]
            nb = src.numel() * src.element_size()
            if used + nb > budget:
                continue
            self.vram_cache[k] = src.to(self.device, non_blocking=False)
            used += nb
        torch.cuda.synchronize()
        print(f"[stream] Pinned {len(self.vram_cache)} non_exp tensors ({used/1024**3:.2f} GiB) in VRAM in {time.perf_counter()-t0:.2f}s", flush=True)

    def close(self):
        for ex in self.ex_d:
            ex.shutdown(wait=True)
        self.h2d_stream.synchronize()
        self.ne_stream.synchronize()
        self.invalidate_vram_cache()
        self.fp8_scales.clear()
        self.lora_bank = None
        if self.bounce_slot is not None:
            self.bounce_slot.close()
            self.bounce_slot = None
        for sl in self.pinned_slots:
            sl.close()
        self.non_exp_slab.close()

    def _dense_lin(self, wkey: str, x: torch.Tensor, sizes: list[int] | None, num_mod: int, chunk: int, out_buf: torch.Tensor | None = None, add_inplace: bool = False) -> torch.Tensor:
        w = self._g(wkey)
        sc = self.fp8_scales.get(wkey)
        if sc is not None:
            out = fp8_dense.fp8_linear_chunked(x, w, sc, sizes, num_mod, chunk, out_buf=out_buf, add_inplace=add_inplace)
        else:
            wb = w if w.dtype == torch.bfloat16 else w.to(torch.bfloat16)
            if add_inplace and out_buf is not None:
                res = grouped_linear_chunked(x, wb, sizes, num_mod, chunk)
                out_buf.add_(res)
                out = out_buf
            else:
                out = grouped_linear_chunked(x, wb, sizes, num_mod, chunk, out=out_buf)
        if self.lora_bank is not None:
            self.lora_bank.add_grouped(wkey, x, out, sizes, num_mod, chunk)
        return out

    def _g(self, name, dtype=None):
        cached = self.vram_cache.get(name)
        if cached is not None:
            return cached.to(dtype) if (dtype is not None and cached.dtype != dtype) else cached
        src = self.non_exp[name]
        bs = self.bounce_slot
        nbytes = src.numel() * src.element_size()
        self._ne_bytes += nbytes
        if bs is not None and nbytes <= bs.buf.size:
            # Split the existing pinned allocation. Large MM weights occupy both halves.
            half = (bs.buf.size // 8192) * 4096
            i = self.ne_index if nbytes <= half else 0
            slots = (i,) if nbytes <= half else (0, 1)
            for j in slots:
                if self.ne_pending[j] is not None:
                    self.ne_pending[j].synchronize()
            self.ne_index = 1 - i
            start = i * half
            bview = bs.raw_t[start:start + nbytes].view(src.dtype).view(src.shape)
            bview.copy_(src)
            consumer = torch.cuda.current_stream(self.device)
            with torch.cuda.stream(self.ne_stream):
                t = torch.empty(src.shape, dtype=src.dtype, device=self.device)
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                t.copy_(bview, non_blocking=True)
                end.record()
            consumer.wait_event(end)
            t.record_stream(consumer)
            for j in slots:
                self.ne_pending[j] = end
            self._ne_events.append((begin, end))
        else:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            consumer = torch.cuda.current_stream(self.device)
            begin.record(consumer)
            t = src.to(self.device, non_blocking=False)
            end.record(consumer)
            self._ne_events.append((begin, end))
        return t.to(dtype) if (dtype is not None and t.dtype != dtype) else t

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, x, text, coords, modality, time_features, valid):
        for slot in self.pinned_slots:
            slot.part_times.clear()
        try:
            out = self._step(x, text, coords, modality, time_features, valid)
        except BaseException:
            self._settle()
            raise
        self._drive_report()
        return out

    def _settle(self):
        """A step broke off half way: let every read and copy under way end before a buffer is used again."""
        for ex in self.ex_d:
            ex.submit(lambda: None).result()  # one worker per drive: this runs after everything already queued
        for stream in (self.h2d_stream, self.ne_stream, torch.cuda.current_stream(self.device)):
            with contextlib.suppress(Exception):  # the first error is the one to show
                stream.synchronize()
        self.ne_pending, self.ne_index = [None, None], 0
        self.prev_l1_vid = self.prev_l1_aud = self.prev_out = self._big = None

    def _drive_report(self):
        """What each SSD did in this step. A part that took over 3 times the usual counts as a stall."""
        times = [list(slot.part_times) for slot in self.pinned_slots]
        if not all(times):
            return
        speeds, text = [], []
        for root, t in zip(DRIVE_ROOTS, times):
            usual = sorted(t)[len(t) // 2]
            speeds.append(PART_STRIDE / 1024**3 / usual)
            stalls = [x for x in t if x > 3 * usual]
            note = f", {len(stalls)} stalls ({sum(stalls):.1f}s)" if stalls else ""
            text.append(f"{os.path.splitdrive(root)[0] or root} {len(t) // PARTS_PER_DRIVE} layers {speeds[-1]:.2f} GiB/s, slowest part {max(t):.2f}s{note}")
        print("[ssd] " + " | ".join(text), flush=True)
        if rebalance(speeds):
            print(f"[ssd] first drive is faster: it now reads layers {', '.join(map(str, SWING_LAYERS))} too", flush=True)

    def _stay_in_budget(self) -> None:
        """Hand back card memory that is reserved but not in use before Windows starts to move the film to normal RAM."""
        win = win_vram.read()
        if win and win["on_card"] > win["budget"] - 1024**3:
            torch.cuda.empty_cache()

    def _memory_report(self) -> str:
        win = win_vram.read()
        if not win:
            return ""
        card, limit = (win[k] / 1024**3 for k in ("on_card", "budget"))
        note = " | the card is full: Windows may move the film to normal RAM, which is much slower" if card > limit - 0.25 else ""
        return f" | card {card:.1f} of {limit:.1f} GiB{note}"

    def _read_ahead(self, futs) -> None:
        for d_i in range(len(self.ex_d)):
            first_li = _next_layer_on_drive(2, d_i)
            if first_li is not None:
                for part in range(PARTS_PER_DRIVE):
                    futs[d_i][part] = self.ex_d[d_i].submit(self.pinned_slots[d_i].load_part, first_li, part, None)

    @torch.no_grad()
    def _step(self, x, text, coords, modality, time_features, valid):
        room, area_a, area_b, area_c = self._big_blocks(x.shape[0])
        if not self._vram_cache_built:
            self._populate_vram_cache()
        self._ne_events = []
        self._ne_bytes = 0
        attn_events, moe_events = [], []
        t_step0 = time.perf_counter()
        S = x.shape[0]
        dev, ch = self.device, self.chunk
        if self.step_idx == 0 and self.first_step_keep is not None:
            keep_frac = self.first_step_keep
        else:
            keep_frac = 1.0 if self.step_idx < self.dense_first_n else self.keep_frac_late

        perm = torch.argsort(modality, stable=True)
        inv_perm = torch.argsort(perm)
        sizes = [int((modality[:valid] == m).sum().item()) for m in (VIDEO, AUDIO, TEXT)]
        sizes_pad = [sizes[0], sizes[1], sizes[2] + (S - valid)]
        mod_sorted = modality[perm]
        is_aud_txt = (mod_sorted == AUDIO) | (mod_sorted == TEXT)
        aud_idx = (is_aud_txt & (perm < valid)).nonzero().flatten()
        vid_idx = ((~is_aud_txt) | (perm >= valid)).nonzero().flatten()
        v_gen = self.cur_v_gen if self.cur_v_gen > 0 else sizes[0]
        tail_keep = max(8, (valid - v_gen + 63) // 64 + 1)

        rope = self.rope_mod(coords)
        hidden = room.view(S, HIDDEN * NUM_STREAM).zero_()
        # Who holds what, in order. a: attention input, q, gated result | b: qkv, attention result, projection | c: k and v
        # then a: mlp input, expert result | b: expert input | c: mlp result. A block is only refilled after its last reader.
        a6, b6, c6 = (area[: S * HIDDEN].view(S, HIDDEN) for area in (area_a, area_b, area_c))
        a8, b8 = area_a.view(S, HQ, HD), area_b[: S * HQ * HD].view(S, HQ, HD)
        k_room, v_room = area_c[: 2 * S * HKV * HD].view(2, S, HKV, HD)
        t_rows = (modality == TEXT).nonzero().flatten()
        if t_rows.numel():
            hidden[inv_perm[t_rows]] = F.linear(text.float(), self._g("pre_adapter.text_embedder.weight", torch.float32), self._g("pre_adapter.text_embedder.bias", torch.float32)).to(torch.bfloat16)
        a_rows = (modality == AUDIO).nonzero().flatten()
        if a_rows.numel():
            hidden[inv_perm[a_rows]] = F.linear(x[a_rows, :64].float(), self._g("pre_adapter.audio_embedder.weight", torch.float32), self._g("pre_adapter.audio_embedder.bias", torch.float32)).to(torch.bfloat16)
        v_rows = (modality == VIDEO).nonzero().flatten()
        if v_rows.numel():
            for st in range(0, v_rows.numel(), WIDE_ROWS):
                vr = v_rows[st : st + WIDE_ROWS]
                hidden[inv_perm[vr]] = F.linear(x[vr, :48].float(), self._g("pre_adapter.video_embedder.weight", torch.float32), self._g("pre_adapter.video_embedder.bias", torch.float32)).to(torch.bfloat16)
        # Write directly in modality order. A second full hidden tensor costs 5.48 GiB at 119808 rows.
        hidden[inv_perm, : time_features.shape[-1]] = time_features.to(torch.bfloat16)
        compare = self.fbc_v_thresh > 0.0  # what the step cache compares takes 1.3 GiB in a 10 s film: only when it is on
        if compare:
            h_in_vid = hidden[: sizes[0] : 16].clone()
            h_in_aud = hidden[sizes[0] : sizes[0] + sizes[1]].clone()

        futs = [[None] * 8 for _ in range(len(self.ex_d))]
        t_io_wait = 0.0
        d_vid, d_aud = float("nan"), float("nan")
        comp_stream = torch.cuda.current_stream(dev)

        for li in range(NUM_LAYERS):
            if self.check_stop is not None:
                self.check_stop()  # raises when the user pressed Cancel
            self._stay_in_budget()
            if li == 2 and not compare:
                self._read_ahead(futs)
            elif li == 2:
                nv_l, na_l = sizes[0], sizes[1]
                cur_v, cur_a = _change(hidden[:nv_l:16], h_in_vid), _change(hidden[nv_l : nv_l + na_l], h_in_aud)
                del h_in_vid, h_in_aud
                if self.prev_l1_vid is not None and self.prev_l1_vid.shape == cur_v.shape:
                    d_vid, d_aud = _distance(cur_v, self.prev_l1_vid), _distance(cur_a, self.prev_l1_aud)
                    if (
                        self.fbc_v_thresh > 0.0
                        and 2 <= self.step_idx <= 14
                        and self.consec_skips < self.fbc_max_consec
                        and d_vid < self.fbc_v_thresh
                        and d_aud < self.fbc_a_thresh
                    ):
                        self.consec_skips += 1
                        self.total_skips += 1
                        print(f"[step {self.step_idx+1:2d}] {time.perf_counter()-t_step0:.2f}s (FBC HIT!) | d_v={d_vid:.4f} d_a={d_aud:.4f} | skips={self.total_skips}", flush=True)
                        self.step_idx += 1
                        return self.prev_out.to(dev)
                self.prev_l1_vid, self.prev_l1_aud = cur_v, cur_a
                self.consec_skips = 0
                self._read_ahead(futs)

            nm = 3 if li in MM_LAYERS else 1
            lsz = sizes_pad if nm == 3 else None
            p = f"block.layers.{li}"
            s = hidden.view(S, NUM_STREAM, HIDDEN)

            h_post, h_res, inp_n = triton_mhc.triton_mhc_pre_chunked(
                s, self._g(f"{p}.mhc_attn.proj.weight"), self._g(f"{p}.mhc_attn.bias"),
                lsz, nm, ch,
                norm_w=self._g(f"{p}.attention.pre_norm.weight"),
                norm_sizes=(lsz if nm == 3 else None), out=a6,
            )
            g_gate = self._dense_lin(f"{p}.attention.linear_g.weight", inp_n, lsz, nm, ch)
            qkv = self._dense_lin(f"{p}.attention.linear_qkv.weight", inp_n, lsz, nm, ch, out_buf=area_b.view(S, -1))
            del inp_n
            q_s, k_s, v_s = qkv.split([HQ * HD, HKV * HD, HKV * HD], dim=1)
            q_seq = triton_rope_gate.triton_rmsnorm_gather_rope(
                q_s.view(S, HQ, HD), self._g(f"{p}.attention.q_norm.weight"), inv_perm, rope,
                sizes=(lsz if nm == 3 else None), out=a8,
            )
            k_seq = triton_rope_gate.triton_rmsnorm_gather_rope(
                k_s.view(S, HKV, HD), self._g(f"{p}.attention.k_norm.weight"), inv_perm, rope,
                sizes=(lsz if nm == 3 else None), out=k_room,
            )
            v_seq = torch.index_select(v_s.view(S, HKV, HD), 0, inv_perm, out=v_room)
            del qkv, q_s, k_s, v_s

            sinks = self._g(f"{p}.attention.sinks", torch.float32)
            attn_begin = torch.cuda.Event(enable_timing=True)
            attn_end = torch.cuda.Event(enable_timing=True)
            attn_begin.record(comp_stream)
            attn_out_seq = chunked_attn_sinks_sage(q_seq, k_seq, v_seq, sinks, valid, keep_frac, tail_keep_blocks=tail_keep, out=b8)
            attn_end.record(comp_stream)
            attn_events.append((attn_begin, attn_end))
            del q_seq, k_seq, v_seq

            attn_gated = triton_rope_gate.triton_gather_sigmoid_gate(attn_out_seq, perm, g_gate, out=a8)
            del attn_out_seq, g_gate
            attn_proj = self._dense_lin(f"{p}.attention.linear_proj.weight", attn_gated, lsz, nm, ch, out_buf=b6)
            del attn_gated
            triton_mhc.triton_mhc_post_inplace(s, attn_proj, h_post, h_res)
            del attn_proj, h_post, h_res

            h_post, h_res, inp_n = triton_mhc.triton_mhc_pre_chunked(
                s, self._g(f"{p}.mhc_mlp.proj.weight"), self._g(f"{p}.mhc_mlp.bias"),
                lsz, nm, ch,
                norm_w=self._g(f"{p}.mlp.pre_norm.weight"),
                norm_sizes=sizes_pad, out=a6,
            )
            mlp_out = c6
            if li in MM_LAYERS:
                w_gu = self._g(f"{p}.mlp.gate_up_proj.weight").view(3, -1, HIDDEN)
                w_dn = self._g(f"{p}.mlp.down_proj.weight").view(3, HIDDEN, -1)
                gk_gu = f"{p}.mlp.gate_up_proj.weight"
                gk_dn = f"{p}.mlp.down_proj.weight"
                off = 0
                for mi, sz in enumerate(sizes_pad):
                    for st in range(off, off + sz, ch):
                        ed = min(off + sz, st + ch)
                        xc = inp_n[st:ed]
                        gu = F.linear(xc, w_gu[mi])
                        if self.lora_bank is not None:
                            self.lora_bank.add_chunk(gk_gu, xc, gu, mod_idx=mi)
                        hm = _swiglu7_bf16(gu)
                        mo = F.linear(hm, w_dn[mi])
                        if self.lora_bank is not None:
                            self.lora_bank.add_chunk(gk_dn, hm, mo, mod_idx=mi)
                        mlp_out[st:ed] = mo
                        del xc, gu, hm, mo
                    off += sz
                del inp_n, w_gu, w_dn
            else:
                mid = self._dense_lin(f"{p}.mlp.split_linear.weight", inp_n, None, 1, ch, out_buf=b8.view(S, -1))
                gk_sgu = f"{p}.mlp.shared_gate_up_proj.weight"
                gk_sdn = f"{p}.mlp.shared_down_proj.weight"
                w_sgu = self._g(gk_sgu)
                w_sdn = self._g(gk_sdn)
                sc_sgu = self.fp8_scales.get(gk_sgu)
                sc_sdn = self.fp8_scales.get(gk_sdn)
                for st in range(0, S, ch):
                    ed = min(S, st + ch)
                    xc = inp_n[st:ed]
                    if sc_sgu is not None:
                        gu = fp8_dense.fp8_linear_chunked(xc, w_sgu, sc_sgu, None, 1, ch)
                    else:
                        gu = F.linear(xc, w_sgu)
                    if self.lora_bank is not None:
                        self.lora_bank.add_chunk(gk_sgu, xc, gu)
                    hm = _swiglu7_bf16(gu)
                    if sc_sdn is not None:
                        mo = fp8_dense.fp8_linear_chunked(hm, w_sdn, sc_sdn, None, 1, ch)
                    else:
                        mo = F.linear(hm, w_sdn)
                    if self.lora_bank is not None:
                        self.lora_bank.add_chunk(gk_sdn, hm, mo)
                    mlp_out[st:ed] = mo
                    del xc, gu, hm, mo
                del w_sgu, w_sdn
                gk_mgu = f"{p}.mlp.modality_gate_up_proj.weight"
                gk_mdn = f"{p}.mlp.modality_down_proj.weight"
                w_mgu = self._g(gk_mgu).view(3, -1, HIDDEN)
                w_mdn = self._g(gk_mdn).view(3, HIDDEN, -1)
                sc_mgu = self.fp8_scales.get(gk_mgu)
                sc_mdn = self.fp8_scales.get(gk_mdn)
                off = 0
                for mi, sz in enumerate(sizes_pad):
                    for st in range(off, off + sz, ch):
                        ed = min(off + sz, st + ch)
                        xc = inp_n[st:ed]
                        if sc_mgu is not None:
                            gu = fp8_dense.fp8_linear_chunked(xc, w_mgu[mi], sc_mgu[mi], None, 1, ch)
                        else:
                            gu = F.linear(xc, w_mgu[mi])
                        hm = _swiglu7_bf16(gu)
                        if sc_mdn is not None:
                            mlp_out[st:ed].add_(fp8_dense.fp8_linear_chunked(hm, w_mdn[mi], sc_mdn[mi], None, 1, ch))
                        else:
                            mlp_out[st:ed].add_(F.linear(hm, w_mdn[mi]))
                        del xc, gu, hm
                    off += sz
                del inp_n, w_mgu, w_mdn

                rw = self._g(f"{p}.mlp.moe_mlp.router.weight", torch.float32).view(MOE_HEADS, E, D_HEAD)
                rb = self._g(f"{p}.mlp.moe_mlp.router.expert_bias", torch.float32).view(MOE_HEADS, E)
                drv = _drive_of(li)
                active_slot = self.pinned_slots[drv]
                nxt_li = _next_layer_on_drive(li + 1, drv)

                heads = mid.view(S, MOE_HEADS, D_HEAD)
                routed_h = a8.view(S, MOE_HEADS, D_HEAD)
                moe_begin = torch.cuda.Event(enable_timing=True)
                moe_end = torch.cuda.Event(enable_timing=True)
                moe_begin.record(comp_stream)

                def _enqueue_h2d(p_i, g_i):
                    nonlocal t_io_wait
                    ti0 = time.perf_counter()
                    cpu_p = futs[drv][p_i].result()
                    t_io_wait += time.perf_counter() - ti0
                    gs = self.g_slots[g_i]
                    with torch.cuda.stream(self.h2d_stream):
                        self.h2d_stream.wait_event(self.comp_done[g_i])
                        for j in range(4):
                            gs[j].copy_(cpu_p[j], non_blocking=True)
                        # Dedicated completion per transfer. A delayed reader must
                        # never observe a newer recording for a different part.
                        done = torch.cuda.Event()
                        done.record(self.h2d_stream)
                        self.h2d_done[g_i] = done
                    ahead = p_i + PARTS_PER_DRIVE
                    next_layer = li if ahead < 8 else nxt_li
                    if next_layer is not None:
                        futs[drv][ahead % 8] = self.ex_d[drv].submit(
                            active_slot.load_part, next_layer, ahead % 8, done)

                _enqueue_h2d(0, 0)
                for part_idx in range(8):
                    g_cur = part_idx & 1
                    comp_stream.wait_event(self.h2d_done[g_cur])
                    if part_idx + 1 < 8:
                        _enqueue_h2d(part_idx + 1, g_cur ^ 1)
                    gs = self.g_slots[g_cur]
                    for sub in range(2):
                        h = part_idx * 2 + sub
                        sl = slice(sub * E, (sub + 1) * E)
                        w1_sw = torch.cat([gs[0][sl, I_EXP:], gs[0][sl, :I_EXP]], dim=1).contiguous()
                        w1_sf_m = to_b12x_mma_6d_swapped_gu(gs[1][sl], 2 * I_EXP, D_HEAD)
                        w2_sf_m = to_b12x_mma_6d_swapped_gu(gs[3][sl], D_HEAD, I_EXP)
                        dn_q_c = gs[2][sl].contiguous()
                        nv = vid_idx.numel()
                        mch = self.moe_chunk
                        for st in range(0, nv, mch):
                            vi = vid_idx[st : st + mch]
                            xv = heads[vi, h]
                            ids_v, pr_v = triton_router.triton_route_topk8(xv, rw[h], rb[h], ROUTE_SCALE)
                            routed_h[vi, h] = fmoe.b12x_fused_moe(
                                xv, w1_sw, w1_sf_m, dn_q_c, w2_sf_m, ids_v, pr_v, E, TOP_K,
                                w1_alpha=self.w1_alpha, w2_alpha=self.w2_alpha, fc2_input_scale=self.fc2_in,
                                input_global_scale=self.in_gs, activation="swigluoai_uninterleave",
                                swiglu_alpha=1.702, swiglu_beta=1.0, swiglu_limit=7.0, quant_mode="nvfp4",
                            )
                        if aud_idx.numel() > 0:
                            xa = heads[aud_idx, h]
                            ids_a, pr_a = triton_router.triton_route_topk8(xa, rw[h], rb[h], ROUTE_SCALE)
                            ig_a = (xa.float().abs().amax().clamp_min(1e-6) / (448.0 * 6.0)).to(torch.float32)
                            routed_h[aud_idx, h] = fmoe.b12x_fused_moe(
                                xa, w1_sw, w1_sf_m, dn_q_c, w2_sf_m, ids_a, pr_a, E, TOP_K,
                                w1_alpha=self.w1_alpha, w2_alpha=self.w2_alpha, fc2_input_scale=self.fc2_in,
                                input_global_scale=ig_a, activation="swigluoai_uninterleave",
                                swiglu_alpha=1.702, swiglu_beta=1.0, swiglu_limit=7.0, quant_mode="nvfp4",
                            )
                    self.comp_done[g_cur].record(comp_stream)
                moe_end.record(comp_stream)
                moe_events.append((moe_begin, moe_end))

                # heads aliases mid. Drop both before the merge and next layer.
                del heads, mid, w1_sw, w1_sf_m, w2_sf_m
                rh_flat = routed_h.view(S, -1)
                self._dense_lin(f"{p}.mlp.merge_linear.weight", rh_flat, None, 1, ch, out_buf=mlp_out, add_inplace=True)
                del routed_h, rh_flat, rw, rb

            triton_mhc.triton_mhc_post_inplace(s, mlp_out, h_post, h_res)
            hidden = s.reshape(S, -1)
            del mlp_out, h_post, h_res

        out = torch.zeros((S, 64), dtype=torch.float32, device=dev)
        if v_rows.numel():
            wv = self._g("post_adapter.final_linear_video.weight", torch.float32)
            rows = ch if S <= LONG_FILM else WIDE_ROWS  # the piece size changes the last digit: short films keep theirs
            for st in range(0, v_rows.numel(), rows):
                vr = v_rows[st : st + rows]
                out[vr, :48] = F.linear(rms_norm(hidden[inv_perm[vr]], None, [], 1e-6, torch.float32), wv)
            del wv
        if a_rows.numel():
            out[a_rows, :64] = F.linear(rms_norm(hidden[inv_perm[a_rows]], None, [], 1e-6, torch.float32), self._g("post_adapter.final_linear_audio.weight", torch.float32))

        self.prev_out = out.cpu()
        t_attn, t_moe, t_ne = (sum(a.elapsed_time(b) for a, b in pairs) * 1e-3
                               for pairs in (attn_events, moe_events, self._ne_events))
        dt = time.perf_counter() - t_step0
        print(
            f"[step {self.step_idx+1:2d}] {dt:.2f}s (host_wait={t_io_wait:.2f}s Attn={t_attn:.2f}s MoE_span={t_moe:.2f}s NE_dma={t_ne:.2f}s NE={self._ne_bytes/1024**3:.2f}GiB) "
            f"| S={valid} d_v={d_vid:.4f} d_a={d_aud:.4f} "
            f"| peakVRAM={torch.cuda.max_memory_allocated()/1024**3:.2f}/{torch.cuda.max_memory_reserved()/1024**3:.2f} GiB "
            f"| keep={keep_frac*100:.0f}%{self._memory_report()}",
            flush=True,
        )
        self.step_idx += 1
        return out


def merge_lora_into_non_exp(non_exp: dict, lora_path: str, strength: float = 1.0, device: str = "cuda"):
    """Merge MAGI-2 DMD2 LoRA (both 2D MoE-layer and 3D MM-layer shapes) in-place into host slab."""
    t0 = time.perf_counter()
    with safe_open(lora_path, framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
        rank = float(meta.get("lora_rank", 32.0))
        alpha = float(meta.get("lora_alpha", rank))
        scale = (alpha / rank) * strength
        keys = [k for k in sf.keys() if k.endswith(".lora_A")]
        merged = 0
        for ka in sorted(keys):
            kb = ka[:-1] + "B"
            wkey = ka[:-7] + ".weight"
            if wkey not in non_exp:
                raise KeyError(f"LoRA target missing from non_exp: {wkey}")
            A = sf.get_tensor(ka).to(device=device, dtype=torch.float32)
            B = sf.get_tensor(kb).to(device=device, dtype=torch.float32)
            if A.ndim == 3:
                delta = torch.bmm(B, A).reshape(-1, A.shape[-1]) * scale
            else:
                delta = (B @ A) * scale
            w_cpu = non_exp[wkey]
            w_gpu = w_cpu.to(device=device, dtype=torch.float32)
            w_gpu.add_(delta)
            w_cpu.copy_(w_gpu.to(w_cpu.dtype))
            del A, B, delta, w_gpu
            merged += 1
    torch.cuda.synchronize()
    print(f"[lora] Merged {merged} modules from {os.path.basename(lora_path)} (scale={scale:.3f}) in {time.perf_counter()-t0:.2f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", default="720p", choices=["540p", "720p"])
    ap.add_argument("--aspect-ratio", default="16:9")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-frac", type=float, default=0.15)
    ap.add_argument("--dense-first-n", type=int, default=2)
    ap.add_argument("--first-step-keep", type=float, default=None, help="Optional sparse keep fraction for step 1 (e.g. 0.25) to slash step-1 Attn time")
    ap.add_argument("--vram-cache-gib", type=float, default=4.5, help="GiB of hot non_exp tensors permanently pinned in GPU VRAM")
    ap.add_argument("--bounce-mib", type=int, default=1280, help="MiB pinned DMA bounce buffer for streaming non_exp (0 disables)")
    ap.add_argument("--non-exp-fp8", default="auto", choices=["off", "auto", "on"], help="Use packed tensorwise FP8 dense non_exp via torch._scaled_mm")
    ap.add_argument("--drives", default=None, help="Semicolon-separated shard directories (one folder = one drive)")
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--moe-chunk", type=int, default=32768)
    ap.add_argument("--fbc-v-thresh", type=float, default=0.065)
    ap.add_argument("--fbc-a-thresh", type=float, default=0.115)
    ap.add_argument("--fbc-max-consec", type=int, default=1)
    ap.add_argument("--lora", default=None, help="Optional DMD2 LoRA safetensors path")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--lora-mode", default="runtime", choices=["runtime", "merge"], help="runtime (lossless FP32 Wx+scale*B(Ax)) or merge (legacy in-place BF16)")
    args = ap.parse_args()

    dev = torch.device("cuda")
    w, h = SIZES[args.res][args.aspect_ratio]
    T, A = latent_lengths(args.seconds, args.fps, 4)
    grid = (T, h // 16, w // 16)
    cond = torch.load(args.text_cache, map_location="cpu")
    text_dev = cond["text"].to(dev)
    refs_dev = References(images=[t.to(dev) for t in cond["ref_images"]])
    dpc = DataProxyConfig(time_channel_dim=64, audio_latent_fps=43.066, time_pos_fps=5.0)
    seq = Sequence(dpc, grid=grid, fps=args.fps, stride=4, audio_len=A, text=text_dev, refs=refs_dev, device=dev)
    video = sample_noise((1, 48, *grid), seed=args.seed, stream="base_video", device=dev)[0]
    audio = sample_noise((1, A, 64), seed=args.seed, stream="base_audio", device=dev)[0]

    if args.drives:
        configure_drives(args.drives.split(";"))
    print(f"[win-magi2] {args.res} ({w}x{h}) @ {args.fps} fps dur={args.seconds}s S={seq.valid} refs={len(refs_dev.images)} keep={args.keep_frac} chunk={args.chunk} sage_lse={_SAGE_HAS_RET_LSE}", flush=True)
    model = StreamingMagi2Win(
        device="cuda",
        keep_frac_late=args.keep_frac,
        dense_first_n=args.dense_first_n,
        first_step_keep=args.first_step_keep,
        chunk=args.chunk,
        moe_chunk=args.moe_chunk,
        fbc_v_thresh=args.fbc_v_thresh,
        fbc_a_thresh=args.fbc_a_thresh,
        fbc_max_consec=args.fbc_max_consec,
        vram_cache_gib=args.vram_cache_gib,
        bounce_mib=args.bounce_mib,
        use_fp8_dense=args.non_exp_fp8,
    )
    model.cur_v_gen = seq.V
    if args.lora:
        if args.lora_mode == "runtime":
            model.lora_bank = RuntimeLoraBank(args.lora, strength=args.lora_strength, device="cuda")
        else:
            if model.is_fp8:
                raise RuntimeError("--lora-mode merge requires --non-exp-fp8 off; use --lora-mode runtime with FP8")
            merge_lora_into_non_exp(model.non_exp, args.lora, strength=args.lora_strength, device="cuda")
            model.invalidate_vram_cache()

    schedule = torch.linspace(1.0, 0.0, args.steps + 1, dtype=torch.float32)
    v_ts, a_ts = _shift(schedule, 7.0), _shift(schedule, 3.0)
    t_den0 = time.perf_counter()
    for i in range(args.steps):
        vt = v_ts[i].repeat(T)
        vv, va = seq.forward(model, video, vt, audio, audio_t=float(a_ts[i]))
        video = video - vv * (v_ts[i] - v_ts[i + 1]).to(dev)
        audio = audio - va * (a_ts[i] - a_ts[i + 1]).to(dev)

    print(f"[gen] Denoising done in {time.perf_counter()-t_den0:.1f}s! (FBC skips: {model.total_skips}/{args.steps})", flush=True)
    torch.save({"video": video.cpu(), "audio": audio.cpu(), "fps": args.fps, "res": args.res, "seed": args.seed}, args.out + ".latents.pt")
    model.close()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    t_dec0 = time.perf_counter()
    turbo = get_turbo_vaed(TURBO_VAE_DIR, dev, torch.bfloat16)
    with torch.no_grad():
        vo = turbo.decode(video[None].to(dev, torch.bfloat16))[0]
        chunks = [vo[:, st : st + 16].float().mul(0.5).add(0.5).clamp(0, 1).mul(255).permute(1, 2, 3, 0).to(torch.uint8).cpu() for st in range(0, vo.shape[1], 16)]
        frames = torch.cat(chunks + [chunks[-1][-1:]] * tail_frames(args.fps)).numpy()
    del turbo, vo
    torch.cuda.empty_cache()
    avae = AudioVAE(AUDIO_VAE_DIR, AUDIO_STATS, dev)
    with torch.no_grad():
        wav = avae.decode(audio).T.float().cpu().numpy()
    save_video(args.out, frames, args.fps, wav, avae.sample_rate)
    print(f"[done] Saved {args.out} ({os.path.getsize(args.out)/1024**2:.2f} MiB) in {time.perf_counter()-t_dec0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
