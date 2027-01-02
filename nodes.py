"""ComfyUI node wrappers around the Windows MAGI-2 engine."""
from __future__ import annotations

import asyncio
import contextlib
import functools
import gc
import importlib.metadata
import io
import math
import os
import re
import sys
import tempfile
import threading
import time
from typing import NamedTuple

import numpy as np
import psutil
from PIL import Image
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine"))
import pack_paths

pack_paths.add_to_path()

import comfy.model_management
import comfy.utils
import folder_paths
from aiohttp import web
from comfy_api.latest import ComfyExtension, io as v3
from comfy_execution.graph_utils import ExecutionBlocker
from server import PromptServer

from . import drafts, even_motion as evenly, omni_refs, pick_paths, preview, ref_prune, ref_sizes, scribe, step_plan as plans, tooltips, video_prune

import generate_magi2_win as gwin
import magi2_refiner as refiner_core
import model_check
import prompt_cache_key as pck
import text_stream
import film_chunks
import latent_up
import two_stage_core as ts_core
import wan_decode
from inference.common.magi2_config import DataProxyConfig
from inference.model.ear_vae import AudioVAE
from inference.model.turbo_vaed import get_turbo_vaed
from inference.pipeline.data_proxy import References, Sequence
from inference.pipeline.pipeline import SIZES, _shift, _vae_input, latent_lengths, sample_noise, save_video, tail_frames
from inference.pipeline.references import (
    load_reference_audio,
    parse_groups,
    split_groups,
    video_has_audio,
)


def _build_refs(cond: dict, dev: torch.device) -> References:
    """Build full omni References dataclass (backward-compatible with image-only .pt caches)."""
    return References(
        images=[t.to(dev) for t in cond.get("ref_images", [])],
        videos=[t.to(dev) for t in cond.get("ref_videos", [])],
        audios=[t.to(dev) for t in cond.get("ref_audios", [])],
        audio_parents=list(cond.get("audio_parents", [])),
    )


def _other_shape(picture: np.ndarray, size: float = 0.0) -> np.ndarray:
    """The prepared picture [1, H, W, 3] whole on a black canvas of another shape: a square, or 4:3 if it was one already."""
    h, w = picture.shape[1:3]
    canvas = np.zeros((*ref_sizes.other_canvas(h, w, size), 3), dtype=np.uint8)
    H, W = canvas.shape[:2]
    scale = min(H / h, W / w)
    fh, fw = (min(full, round(side * scale / 16) * 16) for side, full in ((h, H), (w, W)))
    fw -= (W - fw) % 32 and 16  # black bars in whole 16 px cells, like Sand AI's own
    fh -= (H - fh) % 32 and 16
    top, left = (H - fh) // 2, (W - fw) // 2
    canvas[top:top + fh, left:left + fw] = np.asarray(Image.fromarray(picture[0]).resize((fw, fh), Image.Resampling.LANCZOS))
    return canvas[None]


def _not_a_first_frame(cond: dict, h: int, w: int) -> dict:
    """A reference picture with the shape of the film comes out as its first frame: such a picture goes in on the other canvas."""
    other = cond.get("ref_images_other")
    if not other:
        return cond
    same = [abs(math.log(t.shape[-1] / t.shape[-2]) - math.log(w / h)) < 0.15 for t in cond["ref_images"]]
    if any(same):
        print(f"[magi2-node] {sum(same)} reference picture(s) with the shape of the film: put on another canvas, so that none becomes the first frame", flush=True)
    cond = {**cond, "ref_images": [o if s else t for t, o, s in zip(cond["ref_images"], other, same)]}
    if cond.get("ref_keep"):
        cond["ref_keep"] = [o if s else k for k, o, s in zip(cond["ref_keep"], cond["ref_keep_other"], same)]
    return cond


SHEETS = ["keep", "leave out"]
TRIMS = {"off": 0.0, "drop 50%": 0.5, "drop 70%": 0.7, "drop 85%": 0.85}


def _trim_videos(cond: dict, groups: list[dict], sizes: list, drop: float) -> dict:
    """Notes which cells of the reference videos stay: those that show something new."""
    paths = split_groups(parse_groups(groups))[1]
    if not drop or not paths:
        return cond
    t0, keep = time.perf_counter(), []
    for path, size, latent in zip(paths, sizes, cond["ref_videos"], strict=True):
        comfy.model_management.throw_exception_if_processing_interrupted()
        keep.append(video_prune.keep_cells(ref_sizes.video(path, size), drop))
        if keep[-1].shape != latent.shape[1:]:
            raise ValueError(f"The cells of {os.path.basename(path)} do not fit: {tuple(keep[-1].shape)} and {tuple(latent.shape[1:])}. Set trim_videos to off.")
    print("[magi2-node] reference videos trimmed to what is new: " + ", ".join(f"{int(k.sum())} of {k.numel()} cells" for k in keep) + f" ({time.perf_counter() - t0:.1f}s)", flush=True)
    return {**cond, "video_keep": keep}


def _trim_sheets(cond: dict, groups: list[dict], which: list[bool], sizes: list | None = None) -> dict:
    """Notes which cells of the reference pictures stay. ``which``: the pictures whose black background may go."""
    paths = split_groups(parse_groups(groups))[0]
    sizes = sizes or [0] * len(paths)
    pictures = [ref_sizes.picture(p, s) for p, s in zip(paths, sizes, strict=True)]
    if not any(which) or not pictures:
        return cond
    whole = lambda t: torch.ones(t.shape[-2:], dtype=torch.bool)  # noqa: E731
    pairs = list(zip(pictures, which, cond["ref_images"], cond["ref_images_other"], strict=True))
    own = [ref_prune.keep_cells(p) if on else whole(t) for p, on, t, _ in pairs]
    print("[magi2-node] black background left out, this much of each picture stays: " + ", ".join(f"{k.float().mean():.0%}" for k in own), flush=True)
    return {**cond, "ref_keep": own, "ref_keep_other": [ref_prune.keep_cells(_other_shape(p, s)) if on else whole(o) for (p, on, _, o), s in zip(pairs, sizes)]}


# Keep the base weights intact across LoRA changes.
_ENGINE_CACHE: dict[str, object] = {"engine": None, "lora_sig": None, "cfg": None}
_WORKER = {"thread": None}  # the thread that renders


class _LineFilter(io.TextIOBase):
    """Passes everything on except transformers' notes to its own developers."""

    def __init__(self, out):
        self.out, self.rest = out, ""

    def write(self, text):
        *lines, self.rest = (self.rest + text).split("\n")
        for line in lines:
            if not (line.startswith("[ERROR] `") and "but not documented. Make sure to add it" in line):
                self.out.write(line + "\n")
        return len(text)

    def flush(self):
        self.out.flush()


class _StepLabel(_LineFilter):
    """Puts the name of the step in front of the engine's own line about it, which only knows a running number."""

    def __init__(self, out, label: str):
        super().__init__(out)
        self.label = label

    def write(self, text):
        *lines, self.rest = (self.rest + text).split("\n")
        for line in lines:
            self.out.write(re.sub(r"^\[step +\d+\]", lambda _: f"[{self.label}]", line) + "\n")
        return len(text)


@contextlib.contextmanager
def _named(label: str):
    if not label:
        yield
        return
    out = _StepLabel(sys.stdout, label)
    try:
        with contextlib.redirect_stdout(out):
            yield
    finally:
        if out.rest:
            out.out.write(out.rest)


@contextlib.contextmanager
def _without_docstring_noise():
    quiet = _LineFilter(sys.stdout)
    with contextlib.redirect_stdout(quiet):
        yield
    if quiet.rest:
        sys.stdout.write(quiet.rest)


def _folders(first: str = "", second: str = "", ssds: str = "auto") -> tuple[str, str]:
    """The two folders in use. A typed model folder stands on its own: the saved second drive belongs to the saved one."""
    typed, second = model_check.clean(first), model_check.clean(second)
    first = typed or pack_paths.CHECKPOINT
    if ssds == "1 SSD":
        return first, first
    return first, second or ("" if typed else pack_paths.CHECKPOINT_2) or first


def _check_model(first, second, drives, ssds, experts=None) -> dict:
    one, two = _folders(first, second, ssds)
    other = _folders(first, second)[1]
    try:
        folder = _expert_folder(one, experts or NVFP4)
    except FileNotFoundError as e:
        return {"folder": one, "second": "", "ok": False, "parts": [{"name": "Experts", "state": "missing", "text": str(e)}], "error": str(e), "hint": ""}
    got = model_check.check(one, two, drives or "", ssds or "auto", other, folder)
    others = [n for n in _expert_choices(one) if n != NVFP4]
    if not got["ok"] and not folder and others and not got["hint"] and any(p["name"] == "Video model" and p["state"] == "missing" for p in got["parts"]):
        got["hint"] = f"This folder has other experts: choose {' or '.join(others)} under experts"
        got["error"] += f". {got['hint']}"
    return got


def _loader_folder(graph) -> str:
    """The model folder typed in this graph's loader, so it has to be set in one place only."""
    for node in (graph or {}).values():
        if node.get("class_type") == "Magi2SM120Loader" and isinstance(node["inputs"].get("c_root"), str):
            return _folders(node["inputs"]["c_root"])[0]
    return pack_paths.CHECKPOINT


def _release_engine() -> None:
    """Let the video model go (about 30 GB of RAM). It comes back in seconds when the next render starts."""
    eng = _ENGINE_CACHE["engine"]
    _ENGINE_CACHE.update(engine=None, lora_sig=None, cfg=None)
    if eng is not None:
        eng.lora_bank = None
        eng.close()
        del eng
        gwin.flash_kernels.forget_rooms()
        gc.collect()
        torch.cuda.empty_cache()


def gwin_paths(s: dict) -> None:
    """Point the engine at this loader's folders. Enough for decoding: the model itself is not needed."""
    gwin.C_ROOT, gwin.D_ROOT = s["c_root"], s["d_root"]
    gwin.C_BASE, gwin.D_BASE = os.path.join(s["c_root"], "base"), os.path.join(s["d_root"], "base")
    gwin.TURBO_VAE_DIR = os.path.join(s["c_root"], "turbo_vae")
    gwin.AUDIO_VAE_DIR = os.path.join(s["c_root"], "ear_vae")
    gwin.AUDIO_STATS = os.path.join(gwin.C_BASE, "audio_latent_stats.safetensors")


def _unload_too(unload):
    """ComfyUI knows only its own models. Its unload (the button, the hotkey, after running out of memory) lets the video model go as well."""
    if hasattr(unload, "magi2_inner"):
        unload = unload.magi2_inner

    @functools.wraps(unload)
    def unload_all_models(*args, **kwargs):
        rendering = PromptServer.instance.prompt_queue.get_tasks_remaining() and threading.get_ident() != _WORKER["thread"]
        if _ENGINE_CACHE["engine"] is not None and not rendering:  # never from under a running render
            before = psutil.virtual_memory().available
            _release_engine()
            print(f"[magi2-node] The video model let go of {(psutil.virtual_memory().available - before) / 2**30:.1f} GB RAM. It loads again with the next render.", flush=True)
        return unload(*args, **kwargs)

    unload_all_models.magi2_inner = unload
    return unload_all_models


comfy.model_management.unload_all_models = _unload_too(comfy.model_management.unload_all_models)


def _engine_for(s: dict, tokens: int = 0):
    """The shared engine with these loader settings: built when missing or set up differently, else only retuned.
    A film too long for the card lies in RAM: the engine is built around it and keeps less there itself."""
    in_ram = tokens if gwin.long_film.needed(tokens) else 0
    gwin_paths(s)
    drives = model_check.drive_list(s["c_root"], s["d_root"], s["drives"])
    first_keep = s["first_step_keep"] if s["first_step_keep"] > 0.0 else None
    fp8_ready = all(os.path.isfile(os.path.join(gwin.C_BASE, f"non_exp_fp8.{ext}")) for ext in ("bin", "json"))
    want_fp8 = s["non_exp_fp8"] if s["non_exp_fp8"] != "auto" else ("on" if fp8_ready else "off")
    extra = (s["experts"], s["experts_in_ram"], s["experts_in_vram"])
    cfg = (s["c_root"], s["d_root"], tuple(drives), s["bounce_mib"], want_fp8, *extra, in_ram)
    if _ENGINE_CACHE["engine"] is None or _ENGINE_CACHE["cfg"] != cfg:
        _release_engine()
        if not s["experts"]:  # other expert files say themselves where they are
            gwin.configure_drives(drives)
        _ENGINE_CACHE["engine"] = gwin.StreamingMagi2Win(
            device="cuda",
            keep_frac_late=s["keep_frac"],
            dense_first_n=s["dense_first_n"],
            first_step_keep=first_keep,
            chunk=s["chunk"],
            moe_chunk=s["moe_chunk"],
            vram_cache_gib=s["vram_cache_gib"],
            bounce_mib=s["bounce_mib"],
            use_fp8_dense=want_fp8,
            expert_folder=extra[0],
            expert_ram_gib=extra[1],
            expert_vram_gib=extra[2],
            film_tokens=in_ram,
        )
        _ENGINE_CACHE["engine"].check_stop = comfy.model_management.throw_exception_if_processing_interrupted
        _ENGINE_CACHE["cfg"] = cfg
        return _ENGINE_CACHE["engine"]
    eng = _ENGINE_CACHE["engine"]
    eng.keep_frac_late, eng.dense_first_n, eng.first_step_keep = s["keep_frac"], s["dense_first_n"], first_keep
    eng.chunk, eng.moe_chunk = s["chunk"], s["moe_chunk"]
    if abs(eng.vram_cache_gib - float(s["vram_cache_gib"])) > 1e-3:
        eng.vram_cache_gib = float(s["vram_cache_gib"])
        eng.invalidate_vram_cache()
    return eng


class Lora(NamedTuple):
    path: str
    strength: float
    skip_layers: str = "none"
    from_step: int = 1
    to_step: int = 0  # the last step with it, 0 = the last one of the film
    second_pass: bool = False  # also on while the second pass finishes the film: a turbo burns the textures there


class EngineHandle:
    """The loader's settings plus the LoRA this wire asks for. The model itself loads when sampling starts: the text
    encoder and the video model never sit in RAM together, and a bypassed LoRA node leaves nothing behind."""

    def __init__(self, settings: dict, lora=None, watch=None):
        self.settings, self.lora, self.watch = settings, lora, watch  # watch: the Live Preview node on this wire

    def ready(self, tokens: int = 0):
        _WORKER["thread"] = threading.get_ident()
        scribe.free_card()
        engine = _engine_for(self.settings, tokens)
        if _ENGINE_CACHE["lora_sig"] != self.lora:
            # Unmerged on purpose: packed FP8 values have separate scales, an in-place merge loses the delta.
            engine.lora_bank = None
            _ENGINE_CACHE["lora_sig"] = None
            if self.lora:
                engine.lora_bank = gwin.RuntimeLoraBank(self.lora.path, strength=self.lora.strength, device="cuda", skip_layers=self.lora.skip_layers)
                _ENGINE_CACHE["lora_sig"] = self.lora
        name = f"{os.path.basename(self.lora.path)} x {self.lora.strength:g}" if self.lora else "none"
        if self.lora and self.lora.from_step > 1:
            name += f", from step {self.lora.from_step} on"
        if self.lora and self.lora.to_step:
            name += f", up to step {self.lora.to_step}"
        print(f"[magi2-node] LoRA for this render: {name}", flush=True)
        return engine


def _lora_files() -> dict[str, str]:
    """name -> path: everything in the checkpoint's own loras folder, and files named magi* in ComfyUI's."""
    found = {}
    own = os.path.join(gwin.C_ROOT, "loras")
    if os.path.isdir(own):
        found.update({f: os.path.join(own, f) for f in sorted(os.listdir(own)) if f.lower().endswith(".safetensors")})
    for f in folder_paths.get_filename_list("loras"):
        if "magi" in f.lower() and f.lower().endswith(".safetensors"):
            found.setdefault(f, folder_paths.get_full_path("loras", f))
    return found


ENGINE, COND, DRAFT = v3.Custom("MAGI2_ENGINE"), v3.Custom("MAGI2_COND"), v3.Custom("MAGI2_DRAFT")
UPSCALER = v3.Custom("MAGI2_UPSCALER")


class Magi2SM120LoraLoader(v3.ComfyNode):
    """Puts a MAGI-2 LoRA on the engine, unmerged (safe on FP8). Sits between the loader and a sampler."""

    @classmethod
    def define_schema(cls):
        return tooltips.apply(v3.Schema(
            node_id="Magi2SM120LoraLoader",
            display_name="MAGI-2 LoRA",
            category="MAGI-2 Tied Experts",
            inputs=[
                ENGINE.Input("engine"),
                v3.Combo.Input("lora", options=list(_lora_files()) or ["put LoRAs in models/loras"]),
                v3.Float.Input("strength", default=1.0, min=-2.0, max=2.0, step=0.05),
                v3.String.Input("skip_layers", default="auto", optional=True),
                v3.Int.Input("from_step", default=1, min=1, max=50, optional=True),
                v3.Int.Input("to_step", default=0, min=0, max=50, optional=True),
                v3.Boolean.Input("second_pass", default=False, optional=True),
            ],
            outputs=[ENGINE.Output("engine", display_name="engine")],
        ))

    @classmethod
    def execute(cls, engine, lora: str, strength: float, skip_layers: str = "auto", from_step: int = 1, to_step: int = 0, second_pass: bool = False):
        if engine.lora:
            raise ValueError("One LoRA at a time: clear lora_path in the loader, or use a single LoRA node.")
        path = _lora_files().get(lora)
        if path is None:
            raise ValueError(f"LoRA not found: {lora}")
        if abs(strength) < 1e-6:
            return v3.NodeOutput(engine)
        if 0 < to_step < from_step:
            raise ValueError(f"The LoRA starts at step {from_step} but already ends at step {to_step}. Set to_step to 0 to keep it on until the end.")
        return v3.NodeOutput(EngineHandle(engine.settings, Lora(path, round(float(strength), 4), skip_layers.strip().lower(), int(from_step), int(to_step), bool(second_pass)), engine.watch))


def _upscaler_files() -> dict[str, str]:
    """name -> path: the files in ComfyUI's latent_upscale_models folder that fit MAGI-2."""
    try:
        names = folder_paths.get_filename_list("latent_upscale_models")
    except KeyError:  # a ComfyUI that does not know this folder yet
        folder_paths.add_model_folder_path("latent_upscale_models", os.path.join(folder_paths.models_dir, "latent_upscale_models"))
        names = folder_paths.get_filename_list("latent_upscale_models")
    paths = {n: folder_paths.get_full_path("latent_upscale_models", n) for n in names}
    return {n: p for n, p in paths.items() if p and latent_up.fits(p)}


class SecondPass(NamedTuple):
    path: str
    steps: int
    denoise: float
    size: float  # of the first pass, 1.0 = as large as the finished film
    chunking: bool = True  # a long film in overlapping chunks
    chunk_seconds: float = film_chunks.SECONDS
    overlap_seconds: float = film_chunks.OVERLAP
    match_colors: bool = True  # every frame at the brightness and colour of the small film


def usual_denoise(steps: int) -> float:
    """What goes with so many steps: more steps carry more new picture."""
    return {1: 0.20, 2: 0.20, 3: 0.30, 4: 0.35}.get(steps) or round(min(0.50, steps / (steps + 7)), 2)


class Magi2SM120LatentUpscaler(v3.ComfyNode):
    """The second pass, with everything there is to set. Wired into the sampler = on, bypassed = off."""

    @classmethod
    def define_schema(cls):
        return tooltips.apply(v3.Schema(
            node_id="Magi2SM120LatentUpscaler",
            display_name="MAGI-2 Latent Upscaler (2nd pass)",
            category="MAGI-2 Tied Experts",
            inputs=[
                v3.Combo.Input("upscaler", options=list(_upscaler_files()) or [latent_up.NONE]),
                v3.Int.Input("second_steps", default=3, min=1, max=8),
                v3.Float.Input("denoise", default=0.30, min=0.05, max=0.80, step=0.05),
                v3.Float.Input("first_pass_size", default=0.70, min=0.50, max=0.90, step=0.05),
                v3.Boolean.Input("chunking", default=True),
                v3.Float.Input("chunk_seconds", default=film_chunks.SECONDS, min=3.0, max=15.0, step=0.5),
                v3.Float.Input("overlap_seconds", default=film_chunks.OVERLAP, min=0.4, max=1.5, step=0.1),
                v3.Boolean.Input("match_colors", default=True),
                v3.Boolean.Input("auto_denoise", default=False, optional=True),
            ],
            outputs=[UPSCALER.Output("latent_upscaler", display_name="latent_upscaler")],
        ))

    @classmethod
    def execute(cls, upscaler: str, second_steps: int = 3, denoise: float = 0.30, first_pass_size: float = 0.70, chunking: bool = True,
                chunk_seconds: float = film_chunks.SECONDS, overlap_seconds: float = film_chunks.OVERLAP, match_colors: bool = True,
                auto_denoise: bool = False):
        path = _upscaler_files().get(upscaler)
        if path is None:
            raise ValueError(latent_up.WANTED)
        if auto_denoise:
            denoise = usual_denoise(int(second_steps))
            print(f"[magi2-2nd-pass] auto_denoise: {denoise:g} for {int(second_steps)} steps", flush=True)
        return v3.NodeOutput(SecondPass(path, int(second_steps), round(float(denoise), 3), round(float(first_pass_size), 3),
                                        bool(chunking), float(chunk_seconds), float(overlap_seconds), bool(match_colors)))


NVFP4 = "NVFP4"


EXPERT_FOLDERS = ("experts", "mmq")  # <checkpoint>/experts/<name>: our packed files, <checkpoint>/mmq/<name>: MAGI-MQ


def _expert_choices(c_root: str = "") -> list[str]:
    """NVFP4 from the base folder, and every folder in <checkpoint>/experts and <checkpoint>/mmq."""
    found = []
    for kind in EXPERT_FOLDERS:
        own = os.path.join(c_root or pack_paths.CHECKPOINT or "", kind)
        found += sorted(e.name for e in os.scandir(own) if e.is_dir() and not e.name.startswith(".")) if os.path.isdir(own) else []
    return [NVFP4, *dict.fromkeys(found)]


def _expert_default() -> str:
    """Small if it is there: half the reading, so half the time a step. Then NVFP4 if its files are there, else the first other choice."""
    choices, base = _expert_choices(), os.path.join(pack_paths.CHECKPOINT or "", "base", "model-00002-of-00037.safetensors")
    if "small" in choices:
        return "small"
    return NVFP4 if len(choices) == 1 or os.path.isfile(base) else choices[1]


def _expert_folder(c_root: str, choice: str) -> str:
    """The folder of these experts; empty for NVFP4. A folder that is gone is an error, never a silent NVFP4 render."""
    if choice == NVFP4:
        return ""
    folders = [os.path.join(c_root, kind, choice) for kind in EXPERT_FOLDERS]
    folder = next((f for f in folders if os.path.basename(choice) == choice and os.path.isdir(f)), None)
    if folder is None:
        raise FileNotFoundError(f"There is no folder {folders[0]}")
    return folder


class Magi2SM120Loader(v3.ComfyNode):
    @classmethod
    def define_schema(cls):
        return tooltips.apply(v3.Schema(
            node_id="Magi2SM120Loader",
            display_name="MAGI-2 Loader",
            category="MAGI-2 Tied Experts",
            inputs=[
                v3.String.Input("c_root", default=""),
                v3.String.Input("d_root", default=""),
                v3.Float.Input("keep_frac", default=0.15, min=0.05, max=1.0, step=0.01),
                v3.Int.Input("dense_first_n", default=2, min=0, max=16),
                v3.Int.Input("chunk", default=16384, min=2048, max=65536, step=2048, advanced=True),
                v3.Int.Input("moe_chunk", default=32768, min=4096, max=65536, step=4096, advanced=True),
                v3.String.Input("drives", default="", advanced=True, optional=True),
                v3.Combo.Input("non_exp_fp8", options=["auto", "on", "off"], default="auto", optional=True),
                v3.String.Input("lora_path", default="", advanced=True, optional=True),
                v3.Float.Input("lora_strength", default=1.0, min=-2.0, max=2.0, step=0.05, advanced=True, optional=True),
                v3.Float.Input("first_step_keep", default=0.25, min=0.0, max=1.0, step=0.05, optional=True),
                v3.Float.Input("vram_cache_gib", default=3.0, min=0.0, max=12.0, step=0.5, advanced=True, optional=True),
                v3.Int.Input("bounce_mib", default=1280, min=0, max=2048, step=128, advanced=True, optional=True),
                v3.Combo.Input("ssds", options=list(model_check.SSDS), default="auto", optional=True),
                v3.Combo.Input("experts", options=_expert_choices(), default=_expert_default(), tooltip="Which expert weights to use. The setup puts the packed ones in experts, next to the base folder: they are smaller, so every step is faster. mini reads the least, but takes more space than small. MAGI-MQ goes in mmq, each quant in its own folder.", optional=True),
                v3.Float.Input("experts_in_ram", default=-1.0, min=-1.0, max=256.0, step=1.0, advanced=True, tooltip="GiB of experts that stay in RAM and are not read from the SSD again. -1: what is free, minus 12 GiB. The film stays the same, only faster.", optional=True),
                v3.Float.Input("experts_in_vram", default=-1.0, min=-1.0, max=64.0, step=0.5, advanced=True, tooltip="GiB of experts that stay on the card. -1: all that the film leaves free. The film stays the same, only faster.", optional=True),
            ],
            outputs=[ENGINE.Output("engine", display_name="engine")],
        ))

    @classmethod
    def validate_inputs(cls, c_root="", d_root="", drives="", ssds="auto", experts=NVFP4, non_exp_fp8="auto"):
        wrong = _check_model(c_root, d_root, drives, ssds, experts)["error"]
        if not wrong and non_exp_fp8 == "off" and not os.path.isfile(os.path.join(_folders(c_root, d_root, ssds)[0], "base", "model-00001-of-00037.safetensors")):
            wrong = "FP8 is off, but the full file model-00001 is not here. Set FP8 to auto."
        if wrong or experts == NVFP4:
            return wrong or True
        try:
            gwin.expert_files(_expert_folder(_folders(c_root, d_root, ssds)[0], experts))
        except (OSError, ValueError) as e:
            return f"experts {experts}: {e}"
        return True

    @classmethod
    def execute(
        cls,
        c_root: str,
        d_root: str,
        keep_frac: float,
        dense_first_n: int,
        chunk: int,
        moe_chunk: int,
        drives: str = "",
        non_exp_fp8: str = "auto",
        lora_path: str = "",
        lora_strength: float = 1.0,
        first_step_keep: float = 0.25,
        vram_cache_gib: float = 3.0,
        bounce_mib: int = 1280,
        ssds: str = "auto",
        experts: str = NVFP4,
        experts_in_ram: float = -1.0,
        experts_in_vram: float = -1.0,
    ):
        c_root, d_root = _folders(c_root, d_root, ssds)
        settings = dict(
            c_root=c_root, d_root=d_root, drives=drives, keep_frac=keep_frac, dense_first_n=dense_first_n, chunk=chunk,
            moe_chunk=moe_chunk, non_exp_fp8=non_exp_fp8, first_step_keep=first_step_keep,
            vram_cache_gib=vram_cache_gib, bounce_mib=bounce_mib, experts=_expert_folder(c_root, experts),
            experts_in_ram=experts_in_ram, experts_in_vram=experts_in_vram,
        )  # fmt: skip
        lora = Lora(lora_path.strip(), round(float(lora_strength), 4)) if lora_path.strip() else None
        return v3.NodeOutput(EngineHandle(settings, lora))


class Magi2SM120LoadCond(v3.ComfyNode):
    @classmethod
    def define_schema(cls):
        return tooltips.apply(v3.Schema(
            node_id="Magi2SM120LoadCond",
            display_name="MAGI-2 Load Cached Cond",
            category="MAGI-2 Tied Experts",
            inputs=[
                v3.String.Input("cache_path", default=""),
            ],
            outputs=[COND.Output("cond", display_name="cond")],
        ))

    @classmethod
    def execute(cls, cache_path: str):
        cond = torch.load(cache_path, map_location="cpu")
        return v3.NodeOutput(cond)


TEXT_ENCODERS = ["auto", *text_stream.FOLDERS]


def _limit_pictures(processor, count: int, free: int) -> None:
    """Reference pictures go to the text encoder as large as Sand AI sends them (up to 16 megapixels), smaller only where the card has no room.
    Measured: one token is 32 x 32 pixels and takes 0.95 MiB, the rest 5.5 GiB."""
    if count:
        size = processor.image_processor.size
        room = int(max(0, free - 5.5 * 2**30) / (0.95 * 2**20)) * 32 * 32 // count
        if room < size["longest_edge"]:
            processor.image_processor.size = {"shortest_edge": size["shortest_edge"], "longest_edge": max(size["shortest_edge"], room)}


def _encode_groups(
    prompt: str, groups: list[dict], text_encoder_dir: str, wan_vae_path: str, cache_dir: str, root: str, text_encoder: str = "auto", sizes: dict | None = None
) -> dict:
    """Reference groups + prompt -> conditioning, from the cache when nothing changed. ``sizes``: omni_refs.sizes, none = all full."""
    text_encoder_dir = text_encoder_dir.strip() or text_stream.folder_of(root, text_encoder)
    if text_stream.files_missing(text_encoder_dir):
        raise FileNotFoundError(f"The text encoder in {text_encoder_dir} is missing or not complete. Run the setup again, or pick another one in text_encoder.")
    packing = text_stream.packing(text_encoder_dir)
    cache_dir = cache_dir.strip() or os.path.join(root, "cond_cache")
    os.makedirs(cache_dir, exist_ok=True)
    groups = parse_groups(groups)
    images, videos, audios, parents = split_groups(groups)
    all_paths = [*images, *videos, *audios]
    sizes = sizes or {"image": [0] * len(images), "video": [0] * len(videos)}

    key_info = pck.build_conditioning_key(
        prompt,
        all_paths,
        tokenizer_rev=f"transformers-{importlib.metadata.version('transformers')}",
        extra_opts={**({"slots": omni_refs.slot_layout(groups)} if groups else {}), **({"text_encoder": packing} if packing else {}),
                    **({"canvases": 2} if images else {}), **({"sizes": sizes} if any(map(any, sizes.values())) else {})},
    )
    cache_file = os.path.join(cache_dir, f"cond_{key_info['key']}.pt")
    if os.path.isfile(cache_file):
        print(f"[magi2-node] Cond cache HIT: {cache_file}", flush=True)
        return torch.load(cache_file, map_location="cpu")

    scribe.free_card()
    _release_engine()  # both models at once do not fit in 64 GB
    with _without_docstring_noise():
        import transformers.models.qwen3_vl.video_processing_qwen3_vl  # noqa: F401
        from transformers import AutoProcessor
    from inference.model.text_encoder import FEATURE_LAYER, JointTextEncoder
    from inference.model.vae2_2 import get_vae2_2

    dev = torch.device("cuda")
    te = object.__new__(JointTextEncoder)
    te.device, te.offload = dev, False
    te.processor = AutoProcessor.from_pretrained(text_encoder_dir, local_files_only=True)
    torch.cuda.empty_cache()
    _limit_pictures(te.processor, len(images), torch.cuda.mem_get_info()[0])
    encoder = text_stream.open_encoder(text_encoder_dir)
    te.model = encoder.model
    try:
        inputs, prompt_start = te._inputs(prompt, groups)
        inputs = {
            k: (v if k.startswith("pixel_values") else v.to(dev))
            for k, v in inputs.items()
            if isinstance(v, torch.Tensor)
        }
        with torch.inference_mode():
            embeds, positions = te._embed(inputs)
            res = te.model(
                inputs_embeds=embeds,
                position_ids=positions,
                attention_mask=inputs["attention_mask"],
                use_cache=False,
                output_hidden_states=[FEATURE_LAYER, FEATURE_LAYER + 1],  # the same layer: transformers up to 5.22 counts from 0, 5.24 and newer from 1
            )
            feat = res.hidden_states[-3][0, prompt_start:].to(device="cpu", dtype=torch.bfloat16)
    finally:
        encoder.close()
    del te, encoder
    gc.collect()
    torch.cuda.empty_cache()

    ref_lats: list[torch.Tensor] = []
    ref_other: list[torch.Tensor] = []
    ref_vid_lats: list[torch.Tensor] = []
    if images or videos:
        torch._dynamo.config.disable = True
        vae_file = wan_vae_path.strip() or os.path.join(root, "vae", "Wan2.2_VAE.pth")
        vae = get_vae2_2(vae_file, dev, weight_dtype=torch.float32)
        with torch.no_grad():
            for p, size in zip(images, sizes["image"], strict=True):
                picture = ref_sizes.picture(p, size)
                ref_lats.append(vae.encode(_vae_input(picture, dev))[0].cpu())
                ref_other.append(vae.encode(_vae_input(_other_shape(picture, size), dev))[0].cpu())
            for p, size in zip(videos, sizes["video"], strict=True):
                ref_vid_lats.append(vae.encode(_vae_input(ref_sizes.video(p, size), dev))[0].cpu())
        del vae
        gc.collect()
        torch.cuda.empty_cache()

    ref_aud_lats: list[torch.Tensor] = []
    if audios:
        avae = AudioVAE(os.path.join(root, "ear_vae"), os.path.join(root, "base", "audio_latent_stats.safetensors"), dev)
        own_flags = [par >= 0 and path == videos[par] for path, par in zip(audios, parents)]
        with torch.no_grad():
            for path, own in zip(audios, own_flags):
                wav = torch.from_numpy(load_reference_audio(path, own_track=own))
                ref_aud_lats.append(avae.encode(wav).cpu())
        del avae
        gc.collect()
        torch.cuda.empty_cache()

    cond = {
        "text": feat,
        "ref_images": ref_lats,
        "ref_images_other": ref_other,
        "ref_videos": ref_vid_lats,
        "ref_audios": ref_aud_lats,
        "audio_parents": parents,
        "meta": key_info,
    }
    torch.save(cond, cache_file)
    print(
        f"[magi2-node] Saved cond cache: {cache_file} "
        f"(img={len(ref_lats)} vid={len(ref_vid_lats)} aud={len(ref_aud_lats)})",
        flush=True,
    )
    return cond


class Magi2SM120EncodeCond(v3.ComfyNode):
    @classmethod
    def define_schema(cls):
        return tooltips.apply(v3.Schema(
            node_id="Magi2SM120EncodeCond",
            display_name="MAGI-2 Encode Prompt/Ref (wired)",
            category="MAGI-2 Tied Experts",
            hidden=[v3.Hidden.prompt],
            inputs=[
                v3.String.Input("prompt", multiline=True, default=""),
                v3.String.Input("text_encoder_dir", default=""),
                v3.String.Input("wan_vae_path", default=""),
                v3.String.Input("cache_dir", default=""),
                v3.Image.Input("ref_image_1", optional=True),
                v3.Image.Input("ref_image_2", optional=True),
                v3.Image.Input("ref_image_3", optional=True),
                v3.Image.Input("ref_image_4", optional=True),
                v3.String.Input("ref_video_1", default="", optional=True),
                v3.String.Input("ref_audio_1", default="", optional=True),
                v3.String.Input("extra_refs_json", multiline=True, default="", optional=True),
                v3.Combo.Input("text_encoder", options=TEXT_ENCODERS, default="auto", optional=True),
                v3.Combo.Input("sheet_background", options=SHEETS, default="keep", optional=True),
            ],
            outputs=[COND.Output("cond", display_name="cond")],
        ))

    @classmethod
    def execute(
        cls,
        prompt: str,
        text_encoder_dir: str,
        wan_vae_path: str,
        cache_dir: str,
        ref_image_1=None,
        ref_image_2=None,
        ref_image_3=None,
        ref_image_4=None,
        ref_video_1: str = "",
        ref_audio_1: str = "",
        extra_refs_json: str = "",
        text_encoder: str = "auto",
        sheet_background: str = "keep",
    ):
        groups: list[dict] = []
        with tempfile.TemporaryDirectory(prefix="magi2_refs_") as tmp:
            for img_in in (ref_image_1, ref_image_2, ref_image_3, ref_image_4):
                if img_in is None:
                    continue
                img_np = (img_in[0].detach().cpu().clamp(0, 1).numpy() * 255.0).astype(np.uint8)
                # A fixed name: the name is part of the cache key.
                tp = os.path.join(tmp, f"wired_{len(groups) + 1}.png")
                Image.fromarray(img_np).save(tp)
                groups.append({"image_path": tp})

            v_path = ref_video_1.strip()
            if v_path:
                grp = {"video_path": v_path}
                if video_has_audio(v_path):
                    grp["audio_path"] = v_path
                groups.append(grp)

            a_path = ref_audio_1.strip()
            if a_path:
                groups.append({"audio_path": a_path})

            if extra_refs_json.strip():
                groups.extend(parse_groups(extra_refs_json))

            cond = _encode_groups(prompt, groups, text_encoder_dir, wan_vae_path, cache_dir, _loader_folder(cls.hidden.prompt), text_encoder)
            if sheet_background == "leave out":
                cond = _trim_sheets(cond, groups, ["image_path" in g for g in parse_groups(groups) if "image_path" in g])
            return v3.NodeOutput(cond)


class Magi2SM120OmniEncode(v3.ComfyNode):
    """Prompt and references in one node: drop files on the board, slot numbers and reference lines are written for you."""

    @classmethod
    def define_schema(cls):
        return tooltips.apply(v3.Schema(
            node_id="Magi2SM120OmniEncode",
            display_name="MAGI-2 Omni Prompt + References",
            category="MAGI-2 Tied Experts",
            hidden=[v3.Hidden.prompt],
            inputs=[
                v3.Custom("MAGI2_REFBOARD").Input("refs", extra_dict={"default": "[]", "roles": {k: list(v) for k, v in omni_refs.ROLES.items()}, "limits": omni_refs.LIMITS, "sizes": omni_refs.SIZES}),
                v3.String.Input("prompt", multiline=True, default=""),
                v3.String.Input("text_encoder_dir", default="", advanced=True),
                v3.String.Input("wan_vae_path", default="", advanced=True),
                v3.String.Input("cache_dir", default="", advanced=True),
                v3.Combo.Input("text_encoder", options=TEXT_ENCODERS, default="auto", optional=True),
                v3.Combo.Input("sheet_background", options=SHEETS, default="keep", optional=True),
                v3.Combo.Input("trim_videos", options=list(TRIMS), default="off", optional=True),
            ],
            outputs=[COND.Output("cond", display_name="cond"), v3.String.Output("full_prompt", display_name="full_prompt")],
        ))

    @classmethod
    def validate_inputs(cls, refs="[]", prompt=""):
        try:
            board = omni_refs.parse_board(refs)
            parse_groups(omni_refs.to_groups(board, folder_paths.get_input_directory()))
        except (ValueError, OSError) as e:
            return str(e)
        wrong = omni_refs.wrong_mentions(prompt or "", len(board))
        if wrong:
            return f"the prompt mentions {', '.join(wrong)}, but the board has {len(board)} reference(s)"
        return True

    @classmethod
    def fingerprint_inputs(cls, refs="[]", **_):
        root = folder_paths.get_input_directory()
        paths = [omni_refs.resolve(r["file"], root) for r in omni_refs.parse_board(refs)]
        return str([(p, os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in paths if os.path.isfile(p)])

    @classmethod
    def execute(cls, refs: str, prompt: str, text_encoder_dir: str, wan_vae_path: str, cache_dir: str, text_encoder: str = "auto", sheet_background: str = "keep", trim_videos: str = "off"):
        board = omni_refs.parse_board(refs)
        groups = omni_refs.to_groups(board, folder_paths.get_input_directory())
        full = omni_refs.compose(prompt, board)
        print(f"[magi2-node] Omni prompt with {len(board)} reference(s):\n{full}", flush=True)
        sizes = omni_refs.sizes(board)
        cond = _encode_groups(full, groups, text_encoder_dir, wan_vae_path, cache_dir, _loader_folder(cls.hidden.prompt), text_encoder, sizes)
        cells = [f"{t.shape[-1] * 16} x {t.shape[-2] * 16}" + (f", {t.shape[1]} video cells long" if kind == "ref_videos" else "") for kind in ("ref_images", "ref_videos") for t in cond[kind]]
        if cells:
            print(f"[magi2-node] references go in at: {'; '.join(cells)}", flush=True)
        if sheet_background == "leave out":  # the dark of a place or a style belongs to it
            cond = _trim_sheets(cond, groups, [r["role"] not in ("Place", "Style") for r in board if r["kind"] == "image"], sizes["image"])
        return v3.NodeOutput(_trim_videos(cond, groups, sizes["video"], TRIMS[trim_videos]), full)


@PromptServer.instance.routes.post("/magi2_sm120/check")
async def _check_route(request):
    data = await request.json()
    return web.json_response(_check_model(data.get("c_root"), data.get("d_root"), data.get("drives"), data.get("ssds"), data.get("experts")))


@PromptServer.instance.routes.post("/magi2_sm120/encoders")
async def _encoders_route(request):
    """The text encoders in the model folder, for the list on the prompt node."""
    root, found = _folders(str((await request.json()).get("c_root") or ""))[0], []
    for name in text_stream.FOLDERS:
        folder = text_stream.folder_of(root, name)
        missing = text_stream.files_missing(folder)
        size = sum(e.stat().st_size for e in os.scandir(folder) if e.name.endswith(".safetensors")) if missing == 0 else 0
        found.append({"id": name, "state": "ok" if missing == 0 else "missing" if missing < 0 else "incomplete", "gb": round(size / 1e9)})
    return web.json_response({"found": found, "auto": next((e["id"] for e in found if e["state"] == "ok"), "")})


@PromptServer.instance.routes.post("/magi2_sm120/paths")
async def _paths_route(request):
    data = await request.json()
    root, loras = _folders(str(data.get("c_root") or ""))[0], _lora_files()
    return web.json_response({k: await asyncio.to_thread(pick_paths.found, k, root, loras) for k in data.get("kinds", []) if k in pick_paths.FOLDERS or k in pick_paths.ENDS})


@PromptServer.instance.routes.post("/magi2_sm120/browse")
async def _browse_route(request):
    """Folder names of this PC: only for a browser on this PC."""
    if request.remote not in ("127.0.0.1", "::1"):
        return web.json_response({"error": "Browse works in a browser on the PC that runs ComfyUI."}, status=403)
    data = await request.json()
    if request.content_type != "application/json" or data.get("kind") not in (*pick_paths.FOLDERS, *pick_paths.ENDS):
        return web.json_response({"error": "Unknown kind of path."}, status=400)
    return web.json_response(await asyncio.to_thread(pick_paths.look, data.get("path"), data["kind"]))


def _room_for_the_writer():
    """One at a time on the graphics card: the writer waits for a render, and the idle video model lets go."""
    if PromptServer.instance.prompt_queue.get_tasks_remaining():
        raise ValueError("A render is running and needs the graphics card. Enhance again when it is done.")
    _release_engine()
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()


scribe.SETTINGS = os.path.join(folder_paths.get_user_directory(), "__magi2", "writer.json")  # ComfyUI serves no folder that begins with __


@PromptServer.instance.routes.get("/magi2_sm120/writer")
async def _writer_route(request):
    return web.json_response(await scribe.state())


@PromptServer.instance.routes.post("/magi2_sm120/writer")
async def _choose_writer_route(request):
    try:
        data = await request.json() if request.content_type == "application/json" else None
        if not isinstance(data, dict):
            raise ValueError("Expected JSON.")
        scribe.choose(data)
        return web.json_response(await scribe.state())
    except (ValueError, OSError) as e:
        return web.json_response({"error": str(e)}, status=400)


@PromptServer.instance.routes.post("/magi2_sm120/suggest")
async def _suggest_route(request):
    try:
        if request.content_type != "application/json":
            raise ValueError("Expected JSON.")
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Expected a prompt and reference board.")
        return web.json_response(await scribe.suggest(data, _room_for_the_writer))
    except ValueError as e:
        return web.json_response({"error": str(e)}, status=400)
    except (TypeError, RecursionError):
        return web.json_response({"error": "Check the prompt and reference board."}, status=400)


@PromptServer.instance.routes.post("/magi2_sm120/compose")
async def _compose_route(request):
    data = await request.json()
    try:
        return web.json_response({"text": omni_refs.compose(str(data.get("prompt") or ""), omni_refs.parse_board(data.get("refs")))})
    except ValueError as e:
        return web.json_response({"error": str(e)}, status=400)


REFINER_OFF, REFINER_CLEAN, REFINER_ON = "Off", "1080p, 12.5 fps (1 step)", "1080p, 25 fps (1 step)"


def _refiner_ready(engine, resolution: str, fps: float) -> None:
    if resolution != "540p" or fps != 12.5:
        raise ValueError("The Refiner makes a 540p film at 12.5 fps larger. Set the resolution to 540p and the fps to 12.5, or turn the Refiner off.")
    lost = refiner_core.missing(engine.settings["c_root"])
    if lost:
        raise ValueError("The Refiner needs these files, which are not there yet:\n" + "\n".join(lost))


PLAN_OFF, PLAN_EIGHT = "Off", "8 steps (draft)"


def _plan(name: str, steps: int, engine):
    """The fixed eight looks, or None. Says what does not fit before the first step."""
    if name == PLAN_OFF:
        return None
    if steps != plans.EIGHT["steps"]:
        raise ValueError(f"'{PLAN_EIGHT}' picks 8 out of {plans.EIGHT['steps']} steps. Set steps to {plans.EIGHT['steps']}, or step_plan to {PLAN_OFF}.")
    if engine.lora:
        raise ValueError(f"'{PLAN_EIGHT}' is made for films without a LoRA. Set step_plan to {PLAN_OFF}, or take the LoRA out.")
    return plans.EIGHT


class Magi2SM120Sampler(v3.ComfyNode):
    @classmethod
    def define_schema(cls):
        return tooltips.apply(v3.Schema(
            node_id="Magi2SM120Sampler",
            display_name="MAGI-2 Sampler",
            category="MAGI-2 Tied Experts",
            is_input_list=True,  # several prompts or seeds come in at once, so films can share what is read from the SSD
            inputs=[
                ENGINE.Input("engine"),
                COND.Input("cond"),
                v3.Combo.Input("resolution", options=["720p", "540p"], default="720p"),
                v3.Combo.Input("aspect_ratio", options=["16:9", "9:16", "4:3", "3:4", "1:1"], default="16:9"),
                v3.Float.Input("seconds", default=5.0, min=2.0, max=30.0, step=0.5),
                v3.Float.Input("fps", default=25.0, min=12.5, max=25.0, step=12.5),
                v3.Int.Input("steps", default=16, min=2, max=32),
                v3.Int.Input("seed", default=42, min=0, max=2**31 - 1),
                v3.Float.Input("fbc_v_thresh", default=0.065, min=0.0, max=0.5, step=0.005),
                v3.Float.Input("fbc_a_thresh", default=0.115, min=0.0, max=0.5, step=0.005),
                v3.Int.Input("fbc_max_consec", default=1, min=0, max=4),
                v3.String.Input("out_mp4", default="", advanced=True, optional=True),
                v3.Combo.Input("decoder", options=[wan_decode.TURBO, wan_decode.WAN], default=wan_decode.TURBO, optional=True),
                v3.Combo.Input("refiner", options=[REFINER_OFF, REFINER_CLEAN, REFINER_ON], default=REFINER_OFF, optional=True),
                v3.Boolean.Input("more_skips", default=True, tooltip="Faster: after the first quarter, every second step takes over the result of the one before, so 16 steps cost 10. The three fbc settings do nothing then. Below 12 steps (turbo) it changes nothing. Off: the fbc settings decide.", optional=True),
                v3.Combo.Input("step_plan", options=[PLAN_OFF, PLAN_EIGHT], default=PLAN_OFF, optional=True),
                UPSCALER.Input("latent_upscaler", optional=True),
                v3.Boolean.Input("even_motion", default=False, optional=True),
            ],
            outputs=[v3.Image.Output("images", display_name="images", is_output_list=True), v3.Audio.Output("audio", display_name="audio", is_output_list=True), v3.Float.Output("fps", display_name="fps", is_output_list=True), v3.String.Output("mp4_path", display_name="mp4_path", is_output_list=True)],
        ))

    @classmethod
    def execute(
        cls,
        engine,
        cond: dict,
        resolution: str,
        aspect_ratio: str,
        seconds: float,
        fps: float,
        steps: int,
        seed: int,
        fbc_v_thresh: float,
        fbc_a_thresh: float,
        fbc_max_consec: int,
        out_mp4: str = "",
        decoder: str = wan_decode.TURBO,
        refiner: str = REFINER_OFF,
        more_skips: bool = True,
        step_plan: str = PLAN_OFF,
        latent_upscaler: SecondPass | None = None,
        even_motion: bool = False,
    ):
        if [] in locals().values():
            raise ValueError("One of the lists that come into the Sampler is empty.")
        given = {k: v if isinstance(v, list) else [v] for k, v in locals().items() if k != "cls"}  # lists from ComfyUI; the shorter ones repeat their last value
        rows = [{k: v[min(i, len(v) - 1)] for k, v in given.items()} for i in range(max(map(len, given.values())))]
        shots = [_Shot(**row) for row in rows]  # what cannot work is refused here, before the first step
        for shot, path in zip(shots, _own_paths([row["out_mp4"] for row in rows])):
            shot.out_mp4 = path
        bar = comfy.utils.ProgressBar(sum(shot.todo + shot.second_steps for shot in shots))
        drawn = {}
        for group in _groups(shots):
            _draw(group, bar)
            drawn.update({shot.name: shot.made for shot in group})
        made = [shot.finish(drawn[shot.name], bar).args for shot in shots]
        return v3.NodeOutput(*(list(part) for part in zip(*made)))


TOGETHER = 4  # films at most in one pass over the experts: from there on the film's own work is nearly all of a step


class _Shot:
    """One film of the Sampler: its settings, its first pass, and what comes after it."""

    def __init__(self, engine, cond, resolution, aspect_ratio, seconds, fps, steps, seed, fbc_v_thresh, fbc_a_thresh, fbc_max_consec,
                 out_mp4, decoder, refiner, more_skips, step_plan, latent_upscaler, even_motion=False):  # fmt: skip
        self.small = latent_upscaler is not None
        if self.small and resolution != "720p":
            raise ValueError("The second pass makes a 720p film. Set resolution to 720p, or bypass the MAGI-2 Latent Upscaler node.")
        if self.small and refiner != REFINER_OFF:
            raise ValueError("The second pass and the Refiner both redraw the finished film. Set refiner to Off, or bypass the MAGI-2 Latent Upscaler node.")
        if refiner != REFINER_OFF:
            _refiner_ready(engine, resolution, fps)  # before the first step, not after the last
        self.even_motion = bool(even_motion) and fps == 25.0  # only films drawn at 25 fps have that stutter
        if even_motion and not self.even_motion:
            print(f"[magi2-motion] even_motion does nothing here: a film drawn at {fps:g} fps has no stutter of this kind", flush=True)
        if self.even_motion and not evenly.ready():
            raise ValueError("even_motion needs NVIDIA's nvvfx package, which comes with the Nvidia RTX nodes for ComfyUI, and an RTX card. Install it, or turn even_motion off.")
        film = self.film = _Film(engine, cond, resolution, aspect_ratio, seconds, fps, steps, latent_upscaler.size + 0.005 if self.small else 1.0)
        self.steps, self.seed, self.step_plan, self.out_mp4, self.decoder, self.refiner = steps, seed, step_plan, out_mp4, decoder, refiner
        self.aspect_ratio, self.upscaler = aspect_ratio, latent_upscaler
        plan = self.plan = _plan(step_plan, steps, engine)
        self.todo = len(plan["stops"]) if plan else steps
        self.second_steps = latent_upscaler.steps if self.small else 0
        self.reused = ts_core.reused(steps) if more_skips and not plan else frozenset()
        skips = (fbc_v_thresh, fbc_a_thresh, fbc_max_consec)
        self.skips = (0.0 if self.reused or plan else fbc_v_thresh, *skips[1:])
        self.name = "full_" + drafts.digest([film.about, seed, *([plan] if plan else [sorted(self.reused)] if self.reused else [*skips])])
        self.size = f"{film.dw * 16} x {film.dh * 16}" if self.small else resolution
        # Films with the same one of these can be drawn together. A film that skips by what it sees goes its own way.
        self.alike = None if self.skips[0] > 0 else (engine.settings, engine.lora, film.T, film.A, film.dh, film.dw, film.fps, steps, step_plan, self.reused)

    def noise(self):
        film = self.film
        return (sample_noise((1, 48, film.T, film.dh, film.dw), seed=self.seed, stream="base_video", device=film.dev)[0],
                sample_noise((1, film.A, 64), seed=self.seed, stream="base_audio", device=film.dev)[0])  # fmt: skip

    def finish(self, made: tuple, bar) -> v3.NodeOutput:
        film, (video, audio) = self.film, made
        like = video if self.small and self.upscaler.match_colors else None
        if self.small:
            video = film.second_pass(self.name, video, audio, self.seed, bar, self.upscaler)
        if self.refiner != REFINER_OFF:
            video = film.refined(self.name, video, self.aspect_ratio, self.seed)
        if self.refiner == REFINER_CLEAN:
            film.fps, film.every = 12.5, 2  # the pictures the Refiner adds in between smear in fast scenes: only the film's own are shown
        return film.result(video, audio, self.out_mp4, self.decoder, like, self.even_motion)


def _own_paths(paths: list) -> list:
    """Films of one list never write over each other's extra mp4: film.mp4, film_2.mp4, film_3.mp4."""
    out = []
    for i, path in enumerate(paths):
        stem, ext = os.path.splitext(path.strip())
        out.append(f"{stem}_{i + 1}{ext}" if stem and path in paths[:i] else path)
    return out


def _groups(shots: list) -> list:
    """Who is drawn with whom, in the order of the list. A film asked for twice is drawn once."""
    groups, names = [], set()
    for shot in shots:
        if shot.name in names:
            continue
        names.add(shot.name)
        mine = next((g for g in groups if shot.alike and g[0].alike == shot.alike and len(g) < TOGETHER), None)
        mine.append(shot) if mine else groups.append([shot])
    return groups


def _draw(group: list, bar) -> None:
    """The first pass of these films, kept on disk. What was drawn before is not drawn again."""
    todo = []
    for shot in group:
        got = shot.film.store.load(shot.name, "video", "audio")
        if got is None:
            todo.append(shot)
            continue
        print("[magi2-node] all steps: kept from before, only decoding", flush=True)
        bar.update(shot.todo)
        shot.made = got["video"], got["audio"]
    if not todo:
        return
    lead, film, before, why = todo[0], todo[0].film, bar.current, ""
    t0 = time.perf_counter()
    try:
        alone = {"others": [shot.film for shot in todo[1:]]} if len(todo) > 1 else {}
        forward = film.forward(film.dh, film.dw, bar, *lead.skips, lead.reused, **alone)
        video, audio = (torch.stack(part) for part in zip(*(shot.noise() for shot in todo))) if alone else lead.noise()
        sched = torch.linspace(1.0, 0.0, lead.steps + 1, dtype=torch.float32)
        v_ts, a_ts = _shift(sched, 7.0), _shift(sched, 3.0)
        video, audio = plans.run(forward, video, audio, v_ts, a_ts, lead.plan) if lead.plan else ts_core.run_draft(forward, video, audio, v_ts, a_ts)
    except gwin.TooManyFilms as e:
        why = str(e)
    if why:  # out here the error no longer holds on to the films' tensors
        half = (len(todo) + 1) // 2
        print(f"[magi2-node] {why}: now {half} at a time", flush=True)
        forward = video = audio = None
        bar.update_absolute(before)
        for part in (todo[:half], todo[half:]):
            _draw(part, bar)
        return
    for shot, v, a in zip(todo, video, audio) if alone else [(lead, video, audio)]:
        shot.film.store.save(shot.name, video=v, audio=a)  # before decoding: running out of memory there costs nothing
        shot.made = v.cpu(), a.cpu()
    skips = lead.steps - len(lead.plan["stops"]) if lead.plan else len(lead.reused) or _ENGINE_CACHE["engine"].total_skips
    many, took = f"{len(todo)} films together, " if alone else "", time.perf_counter() - t0
    print(f"[magi2-node] Denoised {many}{lead.size} {lead.steps} steps in {took:.1f}s (skips={skips})" + (f", step plan {lead.step_plan}" if lead.plan else "")
          + (f", {took / len(todo):.1f}s a film" if alone else ""), flush=True)  # fmt: skip


# ---------------------------------------------------------------------------
# Two stages: a small draft (movement and sound), then a full-size redraw. Each part is kept on disk.
# ---------------------------------------------------------------------------

def _shape_inputs() -> list:
    return [
        v3.Combo.Input("resolution", options=["720p", "540p"], default="720p"),
        v3.Combo.Input("aspect_ratio", options=["16:9", "9:16", "4:3", "3:4", "1:1"], default="16:9"),
        v3.Float.Input("seconds", default=5.0, min=2.0, max=30.0, step=0.5),
        v3.Float.Input("fps", default=25.0, min=12.5, max=25.0, step=12.5),
        v3.Int.Input("draft_steps", default=8, min=2, max=24),
        v3.Float.Input("draft_scale", default=0.6, min=0.4, max=0.85, step=0.05),
    ]


def _finish_inputs() -> list:
    return [
        v3.Int.Input("full_steps", default=4, min=1, max=12),
        v3.Float.Input("start_t", default=0.92, min=0.5, max=1.0, step=0.02, advanced=True),
        v3.Float.Input("full_shift", default=1.8, min=0.5, max=5.0, step=0.1, advanced=True),
        v3.String.Input("hold", default="1,1,1,0.6", advanced=True),
        v3.Float.Input("hold_sigma", default=2.0, min=0.5, max=6.0, step=0.25, advanced=True),
    ]


def _store() -> drafts.Store:
    return drafts.Store(folder_paths.get_output_directory())


def _free_gpu() -> None:
    if _ENGINE_CACHE["engine"] is not None:
        _ENGINE_CACHE["engine"].invalidate_vram_cache()
    gc.collect()
    torch.cuda.empty_cache()


def _look_of(engine: EngineHandle) -> list:
    """Everything about the model that changes the picture. Speed and memory settings are left out on purpose."""
    s = engine.settings
    base = os.path.join(s["c_root"], "base")
    ready = all(os.path.isfile(os.path.join(base, f"non_exp_fp8.{ext}")) for ext in ("bin", "json"))
    fp8 = s["non_exp_fp8"] if s["non_exp_fp8"] != "auto" else ("on" if ready else "off")
    lora = [*drafts.file_print(engine.lora.path), *engine.lora[1:4], *([engine.lora.to_step] if engine.lora.to_step else [])] if engine.lora else None  # without to_step as before: kept films stay
    experts = gwin.experts_identity(s["experts"], [] if s["experts"] else model_check.drive_list(s["c_root"], s["d_root"], s["drives"]))
    code = drafts.code_print(os.path.dirname(os.path.abspath(ts_core.__file__)))
    return [code, os.path.normcase(os.path.normpath(base)), fp8, s["keep_frac"], s["dense_first_n"], s["first_step_keep"], lora, experts]




def _only_frames(seq: Sequence, a: int, b: int) -> None:
    """Leaves only the latent frames a to b of the film in the sequence. Everything that stays keeps its place in time."""
    T, H, W = seq.grid
    rows = torch.ones(seq.total, dtype=torch.bool, device=seq.static_x.device)
    rows[: seq.V] = False
    rows[a * H * W : b * H * W] = True
    gone = (T - (b - a)) * H * W
    seq.static_x, seq.modality, seq.coords = seq.static_x[rows], seq.modality[rows], seq.coords[rows]
    seq.grid, seq.V, seq.valid, seq.total = (b - a, H, W), seq.V - gone, seq.valid - gone, seq.total - gone


class _Film:
    """One prompt with one set of film settings: draws drafts by seed and finishes them."""

    every = 1  # 2: only every second picture of the decoded film is kept

    def __init__(self, engine, cond, resolution, aspect_ratio, seconds, fps, draft_steps, draft_scale):
        torch._dynamo.config.disable = True
        self.handle, self.cond, self.fps, self.steps = engine, cond, fps, draft_steps
        self.dev = torch.device("cuda")
        self.w, self.h = SIZES[resolution][aspect_ratio]
        self.T, self.A = latent_lengths(seconds, fps, 4)
        self.H, self.W = self.h // 16, self.w // 16
        cond = self.cond = _not_a_first_frame(cond, self.H, self.W)
        short = gwin.long_film.too_big(self.T * self.H * self.W + self.A, psutil.virtual_memory().total)
        if short:  # full size: better a sentence now than running out of memory in step 1
            raise ValueError(f"{seconds:g} s at {fps:g} fps in {resolution} needs {short}. Use 12.5 fps, a smaller resolution or a shorter film.")
        self.dh, self.dw = ts_core.draft_grid(self.H, self.W, draft_scale)
        self.store = _store()
        self.about = [_look_of(engine), drafts.cond_print(cond), self.T, self.A, self.dh, self.dw, float(fps), draft_steps]

    def name(self, seed: int) -> str:
        return drafts.digest([self.about, seed])

    def sequence(self, h: int, w: int) -> Sequence:
        dpc = DataProxyConfig(time_channel_dim=64, audio_latent_fps=43.066, time_pos_fps=5.0)
        seq = Sequence(dpc, grid=(self.T, h, w), fps=self.fps, stride=4, audio_len=self.A, text=self.cond["text"].to(self.dev),
                       refs=_build_refs(self.cond, self.dev), device=self.dev)  # fmt: skip
        videos = self.cond.get("video_keep") or []
        if self.cond.get("ref_keep") or videos:
            pictures = self.cond.get("ref_keep") or [torch.ones(t.shape[-2:], dtype=torch.bool) for t in self.cond.get("ref_images", [])]
            ref_prune.trim(seq, [*pictures, *videos], sum(a.shape[0] for a in self.cond.get("ref_audios", [])))
        return seq

    def forward(self, h: int, w: int, bar, skip_v=0.0, skip_a=0.115, skip_row=1, reused=frozenset(), from_noise=True, at=0, frames=None, label=None, others=(), no_lora=False):
        """The engine set up for one film of this size, from its first step. ``reused``: steps that take over the result of the one before.
        ``from_noise`` False: these steps finish a film that is there already, so a LoRA that starts later is on from the first one.
        ``at``: counted as this step of the film (the first ones read more of the picture than the later ones).
        ``frames``: only these latent frames (from, to), at their own time in the film, with the whole prompt, sound and references.
        ``label``: what the console calls a step, from its number in this pass (0, 1, ...).
        ``others``: films of the same size that share every read of the experts with this one. Picture and sound are then stacks, this film first."""
        seqs = [film.sequence(h, w) for film in (self, *others)]
        seq, tokens = seqs[0], sum(one.valid for one in seqs)
        if others and gwin.long_film.needed(tokens):
            raise gwin.TooManyFilms(f"{len(seqs)} films do not fit on the card together")
        if frames:
            _only_frames(seq, *frames)
        gc.collect()  # a film that failed before this one can still hold half the card
        torch.cuda.empty_cache()
        engine = self.handle.ready(tokens if others else seq.valid)
        engine.step_idx, engine.consec_skips, engine.total_skips = at, 0, 0
        engine.prev_l1_vid = engine.prev_l1_aud = engine.prev_out = None
        engine.cur_v_gen = seq.V
        engine.fbc_v_thresh, engine.fbc_a_thresh, engine.fbc_max_consec = skip_v, skip_a, skip_row

        count, out = 0, None
        bank, lora_from = engine.lora_bank, self.handle.lora.from_step - 1 if self.handle.lora and from_noise else 0
        lora_to = self.handle.lora.to_step if self.handle.lora else 0
        lora_to = math.inf if not 0 < lora_to < self.steps else lora_to if from_noise else 0  # a LoRA that ends early does not come back to finish the film
        lora_to = 0 if no_lora else lora_to
        if lora_from >= self.steps and from_noise and bank:
            raise ValueError(f"The LoRA starts at step {lora_from + 1}, but there are only {self.steps} steps.")

        steps = preview.Steps(self.handle.watch, self.fps) if self.handle.watch else None

        def step(video, tv, audio, ta):
            nonlocal count, out
            if frames:
                engine.step_idx = at + count  # the other chunks of this step have counted too
            if count not in reused:
                if bank:
                    on = lora_from <= count < lora_to
                    if count == lora_from or on != bank.on:  # never compare a step with the LoRA to one without it
                        engine.prev_l1_vid = engine.prev_l1_aud = None
                    bank.on = on
                with _named(label(count) if label else ""):
                    if others:
                        made = engine.draft_step([(one, v, torch.full((seq.grid[0],), tv), a, ta) for one, v, a in zip(seqs, video, audio)])
                        out = tuple(torch.stack(part) for part in zip(*made))
                    else:
                        out = seq.forward(engine, video, torch.full((seq.grid[0],), tv), audio, audio_t=ta)
                if steps:
                    words = label(count) if label else f"Step {count + 1} of {self.steps}"
                    steps.show(video if others else [video], out[0] if others else [out[0]], tv, words + (", one part of the film" if frames else ""), (bar.current + len(seqs)) / max(bar.total, 1))
            count += 1
            bar.update(len(seqs))  # also where Cancel stops: no read or copy is under way between two steps
            return out

        return step

    def draft(self, seed: int, bar) -> dict:
        name = self.name(seed)
        got = self.store.load(name, "video", "audio")
        if got is not None:
            print(f"[magi2-draft] seed {seed}: kept from before", flush=True)
            bar.update(self.steps)
            return {"name": name, "seed": seed, "video": got["video"], "audio": got["audio"]}
        t0 = time.perf_counter()
        forward = self.forward(self.dh, self.dw, bar)
        sched = torch.linspace(1.0, 0.0, self.steps + 1, dtype=torch.float32)
        video = sample_noise((1, 48, self.T, self.dh, self.dw), seed=seed, stream="base_video", device=self.dev)[0]
        audio = sample_noise((1, self.A, 64), seed=seed, stream="base_audio", device=self.dev)[0]
        video, audio = ts_core.run_draft(forward, video, audio, ts_core.shift(sched, 7.0), ts_core.shift(sched, 3.0))
        self.store.save(name, video=video, audio=audio)
        print(f"[magi2-draft] seed {seed}: drawn in {time.perf_counter() - t0:.1f}s", flush=True)
        return {"name": name, "seed": seed, "video": video.cpu(), "audio": audio.cpu()}

    def second_pass(self, name: str, video, audio, seed: int, bar, how: SecondPass) -> torch.Tensor:
        """The small film at full size: sized up in latents, then its last steps once more at full size. The sound stays as it is."""
        upscaler, steps, denoise = how[:3]
        parts = film_chunks.plan(self.T, self.fps, how.chunk_seconds, how.overlap_seconds) if how.chunking else [(0, self.T)]
        cut, lora = [parts] if len(parts) > 1 else [], self.handle.lora
        bare = lora is not None and not lora.second_pass
        name = f"{name}.second_{drafts.digest([self.H, self.W, steps, denoise, os.path.basename(upscaler), os.path.getsize(upscaler), latent_up.VERSION, *cut, *(['no LoRA'] if bare else [])], 8)}"
        got = self.store.load(name, "video")
        if got is not None:
            print("[magi2-2nd-pass] kept from before", flush=True)
            bar.update(steps)
            return got["video"]
        gwin_paths(self.handle.settings)
        _free_gpu()
        if lora:
            print(f"[magi2-2nd-pass] LoRA {'off' if bare else 'as set on its node'} here", flush=True)
        t0 = time.perf_counter()
        base = latent_up.sized_up(video, self.H, self.W, upscaler, os.path.join(gwin.C_ROOT, "vae", "Wan2.2_VAE.pth"), self.dev,
                                  comfy.model_management.throw_exception_if_processing_interrupted)
        t1 = time.perf_counter()
        if cut:
            bar.total += steps * (len(parts) - 1)
            print(f"[magi2-2nd-pass] {len(parts)} chunks of {(4 * parts[0][1] - 3) / self.fps:.1f} s, blended after every step", flush=True)
            forward = film_chunks.together(parts, [
                self.forward(self.H, self.W, bar, from_noise=False, at=5, no_lora=bare, frames=p, label=lambda i, k=k: f"2nd pass {i + 1}/{steps}, chunk {k + 1}/{len(parts)}")
                for k, p in enumerate(parts)])
        else:
            forward = self.forward(self.H, self.W, bar, from_noise=False, at=5, no_lora=bare, label=lambda i: f"2nd pass {i + 1}/{steps}")
        noise = sample_noise((1, 48, self.T, self.H, self.W), seed=seed, stream="light_video", device=self.dev)[0].float()
        hiss = sample_noise((1, self.A, 64), seed=seed, stream="light_audio", device=self.dev)[0].float()
        video = ts_core.second_pass(forward, base, noise, audio.to(self.dev).float(), hiss, steps, denoise)
        del noise, hiss, base, forward
        self.store.save(name, video=video)
        print(f"[magi2-2nd-pass] {self.w} x {self.h}: sized up in latents with {os.path.basename(upscaler)} in {t1 - t0:.1f}s, {steps} steps at denoise {denoise:g} in {time.perf_counter() - t1:.1f}s", flush=True)
        return video

    def refined(self, name: str, video, aspect_ratio: str, seed: int) -> torch.Tensor:
        """The finished film larger and with twice the frames, by the Refiner. Kept on disk like the film itself."""
        w, h = refiner_core.SIZES[aspect_ratio]
        self.fps = 25.0  # from here on: the sound keeps its length, the pictures come twice as often
        got = self.store.load(f"{name}.refined", "video")
        if got is not None:
            print("[magi2-refiner] kept from before", flush=True)
            return got["video"]
        _free_gpu()
        t0 = time.perf_counter()
        bar = comfy.utils.ProgressBar(refiner_core.LAYERS)
        noise = lambda shape: sample_noise(shape, seed=seed, stream="refiner_video", device=self.dev)  # noqa: E731
        torch.cuda.reset_peak_memory_stats()
        video = refiner_core.refine(self.handle.settings["c_root"], video.to(self.dev), self.cond["text"], w, h, noise, lambda: bar.update(1))
        print(f"[magi2-refiner] {w} x {h}, 25 fps in {time.perf_counter() - t0:.1f}s, up to {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        self.store.save(f"{name}.refined", video=video)
        torch.cuda.empty_cache()
        return video

    def frames(self, video, decoder: str = wan_decode.TURBO) -> torch.Tensor:
        """A latent film as [F, H, W, 3] pictures in 0..1, on the CPU."""
        _free_gpu()
        t0 = time.perf_counter()
        print(f"[magi2-node] before decoding: {torch.cuda.memory_allocated() / 2**30:.1f} GiB held, {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB free on the card", flush=True)
        stop = comfy.model_management.throw_exception_if_processing_interrupted
        if decoder == wan_decode.WAN:
            out = wan_decode.unpack(os.path.join(gwin.C_ROOT, "vae", "Wan2.2_VAE.pth"), self.dev, video, stop, tail_frames(self.fps), self.every)
        else:
            vae = get_turbo_vaed(gwin.TURBO_VAE_DIR, self.dev, torch.bfloat16)
            video, decode = video.to(self.dev, torch.bfloat16), lambda part: wan_decode.turbo_pieces(vae, part, stop)
            out = wan_decode.film(decode, video, tail_frames(self.fps), every=self.every)
            del vae, decode
        torch.cuda.empty_cache()
        print(f"[magi2-node] decoded with {decoder} in {time.perf_counter() - t0:.1f}s", flush=True)
        return out

    def sound(self, audio) -> tuple[torch.Tensor, int]:
        avae = AudioVAE(gwin.AUDIO_VAE_DIR, gwin.AUDIO_STATS, self.dev)
        with torch.no_grad():
            wav = avae.decode(audio.to(self.dev)).float().cpu()  # [C, samples]
        sr = int(avae.sample_rate)
        del avae
        torch.cuda.empty_cache()
        return wav, sr

    def write_clip(self, path: str, images, wav, sr) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        save_video(path, (images.numpy() * 255.0).clip(0, 255).astype(np.uint8), self.fps, wav.T.numpy(), sr)

    def clip(self, draft: dict) -> str:
        """The draft as an mp4 for the board."""
        if not self.store.has_clip(draft["name"]):
            gwin_paths(self.handle.settings)
            aside = self.store.path(draft["name"], "part.mp4")
            self.write_clip(aside, self.frames(draft["video"]), *self.sound(draft["audio"]))
            os.replace(aside, self.store.path(draft["name"], "mp4"))
        return f"{draft['name']}.mp4"

    def _enlarged(self, draft: dict, vae_file: str) -> torch.Tensor:
        """The draft at full size, through real pictures: enlarging the latent itself gave ghosts."""
        name = f"{draft['name']}.big_{drafts.digest([self.H, self.W, drafts.file_print(vae_file)], 8)}"
        got = self.store.load(name, "video")
        if got is not None:
            return got["video"].to(self.dev)
        _free_gpu()
        turbo = get_turbo_vaed(gwin.TURBO_VAE_DIR, self.dev, torch.bfloat16)
        with torch.no_grad():
            pixels = turbo.decode(draft["video"][None].to(self.dev, torch.bfloat16))[0].float().clamp_(-1, 1).cpu()
        del turbo
        gc.collect()
        torch.cuda.empty_cache()

        from inference.model.vae2_2 import get_vae2_2
        vae = get_vae2_2(vae_file, self.dev, weight_dtype=torch.float32)
        with torch.no_grad():
            big = vae.encode(ts_core.enlarge(pixels, self.h, self.w, self.dev)[None].to(self.dev, torch.float32))[0].float()
        del vae, pixels
        gc.collect()
        torch.cuda.empty_cache()
        self.store.save(name, video=big)
        return big

    def finish(self, draft: dict, bar, full_steps, start_t, full_shift, hold, hold_sigma, wan_vae_path="", out_mp4="", decoder=wan_decode.TURBO):
        gwin_paths(self.handle.settings)
        vae_file = wan_vae_path.strip() or os.path.join(gwin.C_ROOT, "vae", "Wan2.2_VAE.pth")
        hold_vals = [float(v) for v in hold.split(",") if v.strip()]
        how = [self.H, self.W, drafts.file_print(vae_file), full_steps, start_t, full_shift, hold_vals, hold_sigma]
        name = f"{draft['name']}.final_{drafts.digest(how, 8)}"
        got = self.store.load(name, "video")
        if got is not None:
            print("[magi2-draft] full-size steps: kept from before, only decoding", flush=True)
            bar.update(full_steps)
            video = got["video"]
        else:
            t0 = time.perf_counter()
            big = self._enlarged(draft, vae_file)
            t1 = time.perf_counter()
            forward = self.forward(self.H, self.W, bar, from_noise=False)
            ts = ts_core.refine_times(full_steps, start_t, full_shift)
            noise = sample_noise((1, 48, self.T, self.H, self.W), seed=draft["seed"], stream="refine_video", device=self.dev)[0]
            video = ts_core.run_refine(forward, big, noise, draft["audio"].to(self.dev), ts, hold_vals, hold_sigma)
            del noise, big, forward
            self.store.save(name, video=video)  # before decoding: running out of memory there costs nothing
            print(f"[magi2-2stage] enlarge {t1 - t0:.1f}s | full {time.perf_counter() - t1:.1f}s", flush=True)

        return self.result(video, draft["audio"], out_mp4, decoder)

    def result(self, video, audio, out_mp4: str = "", decoder: str = wan_decode.TURBO, like=None, even=False) -> v3.NodeOutput:
        """What a sampler node hands on: pictures, sound, fps and the path of the extra mp4. ``like``: the small film whose brightness and colour it keeps.
        ``even``: take the stutter out of a 25 fps film, which can make it a 30 fps film of the same length."""
        gwin_paths(self.handle.settings)
        levels = None if like is None else torch.stack([p.mean(dim=(0, 1)) for p in self.frames(like)])  # the fast decoder: the same levels, sooner
        images = self.frames(video, decoder)
        if levels is not None:
            film_chunks.match_levels(images, levels)
            print("[magi2-2nd-pass] brightness and color matched to the small film", flush=True)
        if even:
            t0 = time.perf_counter()
            images, self.fps, done = evenly.even(images, comfy.model_management.throw_exception_if_processing_interrupted)
            print(f"[magi2-motion] {done} ({time.perf_counter() - t0:.1f}s)", flush=True)
        wav, sr = self.sound(audio)
        mp4_out = out_mp4.strip()
        if mp4_out:
            self.write_clip(mp4_out, images, wav, sr)
        return v3.NodeOutput(images, {"waveform": wav.unsqueeze(0), "sample_rate": sr}, float(self.fps), mp4_out)


class Magi2SM120TwoStageSampler(v3.ComfyNode):
    """Two-stage pixel-enlarge sampler (8 small draft + 4 full 720p steps; ~2x fewer full steps)."""

    @classmethod
    def define_schema(cls):
        return tooltips.apply(v3.Schema(
            node_id="Magi2SM120TwoStageSampler",
            display_name="MAGI-2 Two-Stage Sampler",
            category="MAGI-2 Tied Experts",
            inputs=[
                ENGINE.Input("engine"),
                COND.Input("cond"),
                *_shape_inputs(),
                *_finish_inputs(),
                v3.Int.Input("seed", default=42, min=0, max=2**31 - 1),
                v3.String.Input("wan_vae_path", default="", advanced=True, optional=True),
                v3.String.Input("out_mp4", default="", advanced=True, optional=True),
                v3.Combo.Input("decoder", options=[wan_decode.TURBO, wan_decode.WAN], default=wan_decode.TURBO, optional=True),
            ],
            outputs=[v3.Image.Output("images", display_name="images"), v3.Audio.Output("audio", display_name="audio"), v3.Float.Output("fps", display_name="fps"), v3.String.Output("mp4_path", display_name="mp4_path")],
        ))

    @classmethod
    def execute(cls, engine, cond, resolution, aspect_ratio, seconds, fps, draft_steps, draft_scale, full_steps, start_t,
               full_shift, hold, hold_sigma, seed, wan_vae_path="", out_mp4="", decoder=wan_decode.TURBO):  # fmt: skip
        film = _Film(engine, cond, resolution, aspect_ratio, seconds, fps, draft_steps, draft_scale)
        bar = comfy.utils.ProgressBar(draft_steps + full_steps)
        return film.finish(film.draft(seed, bar), bar, full_steps, start_t, full_shift, hold, hold_sigma, wan_vae_path, out_mp4, decoder)


class Magi2SM120DraftBoard(v3.ComfyNode):
    """Draws several small drafts and waits: only the one you pick goes on to full size."""

    @classmethod
    def define_schema(cls):
        return tooltips.apply(v3.Schema(
            node_id="Magi2SM120DraftBoard",
            display_name="MAGI-2 Drafts",
            category="MAGI-2 Tied Experts",
            is_output_node=True,
            hidden=[v3.Hidden.unique_id, v3.Hidden.extra_pnginfo],
            inputs=[
                ENGINE.Input("engine"),
                COND.Input("cond"),
                *_shape_inputs(),
                v3.Int.Input("drafts", default=2, min=1, max=8),
                # Not called "seed": ComfyUI would change that after every run, and the picked draft would be gone.
                v3.Int.Input("first_seed", default=42, min=0, max=2**31 - 9),
                v3.Custom("MAGI2_DRAFTBOARD").Input("picked", extra_dict={"default": ""}),
            ],
            outputs=[DRAFT.Output("draft", display_name="draft")],
        ))

    @classmethod
    def execute(cls, engine, cond, resolution, aspect_ratio, seconds, fps, draft_steps, draft_scale, drafts, first_seed,
             picked=""):  # fmt: skip
        film = _Film(engine, cond, resolution, aspect_ratio, seconds, fps, draft_steps, draft_scale)
        seeds = list(range(first_seed, first_seed + drafts))
        names = [film.name(s) for s in seeds]
        # "Finish this one" sends the id with a "!". If that draft was made with another prompt or other settings,
        # stop here: the click asked for four steps, not for a new set of drafts.
        finish, picked = picked.endswith("!"), picked.rstrip("!")
        lost = bool(picked) and picked not in names
        if finish and lost:
            raise ValueError("This draft was made with another prompt or other settings, so it cannot be finished here. "
                             "Press Run to draw new drafts, or open the workflow it came from.")
        wanted = list(zip(names, seeds))
        if finish:  # after a cancelled run some drafts were never drawn: the click did not ask for them
            wanted = [(name, seed) for name, seed in wanted if name == picked or film.store.has_clip(name)]
        bar = comfy.utils.ProgressBar(draft_steps * len(wanted))
        shown, chosen = [], None
        for name, seed in wanted:
            draft = film.draft(seed, bar)
            shown.append({"id": name, "seed": seed, "file": film.clip(draft)})
            state = {"drafts": shown, "total": len(wanted), "lost": lost}
            # Only to the tab that asked, and with the workflow's id: node numbers repeat between workflows.
            if PromptServer.instance.client_id:
                flow = ((cls.hidden.extra_pnginfo or {}).get("workflow") or {}).get("id")
                PromptServer.instance.send_sync("magi2_drafts", {"node": cls.hidden.unique_id, "workflow": flow, **state}, PromptServer.instance.client_id)
            if name == picked:
                chosen = draft
        _free_gpu()
        result = {"film": film, "draft": chosen} if chosen else ExecutionBlocker(None)
        return v3.NodeOutput(result, ui={"magi2_drafts": [state]})


class Magi2SM120FinishDraft(v3.ComfyNode):
    """Redraws the picked draft at full size. The sound comes from the draft."""

    @classmethod
    def define_schema(cls):
        return tooltips.apply(v3.Schema(
            node_id="Magi2SM120FinishDraft",
            display_name="MAGI-2 Finish Draft",
            category="MAGI-2 Tied Experts",
            inputs=[
                DRAFT.Input("draft"),
                *_finish_inputs(),
                v3.String.Input("wan_vae_path", default="", advanced=True, optional=True),
                v3.String.Input("out_mp4", default="", advanced=True, optional=True),
                v3.Combo.Input("decoder", options=[wan_decode.TURBO, wan_decode.WAN], default=wan_decode.TURBO, optional=True),
            ],
            outputs=[v3.Image.Output("images", display_name="images"), v3.Audio.Output("audio", display_name="audio"), v3.Float.Output("fps", display_name="fps"), v3.String.Output("mp4_path", display_name="mp4_path")],
        ))

    @classmethod
    def execute(cls, draft, full_steps, start_t, full_shift, hold, hold_sigma, wan_vae_path="", out_mp4="", decoder=wan_decode.TURBO):
        bar = comfy.utils.ProgressBar(full_steps)
        return draft["film"].finish(draft["draft"], bar, full_steps, start_t, full_shift, hold, hold_sigma, wan_vae_path, out_mp4, decoder)


class Magi2SM120Preview(v3.ComfyNode):
    """Shows the film while it is drawn. Sits on the engine wire before a sampler; the film itself stays the same."""

    @classmethod
    def define_schema(cls):
        return tooltips.apply(v3.Schema(
            node_id="Magi2SM120Preview",
            display_name="MAGI-2 Live Preview",
            category="MAGI-2 Tied Experts",
            inputs=[
                ENGINE.Input("engine"),
                v3.Combo.Input("tiny_vae", options=[preview.AUTO, preview.QUICK, *preview.files()], default=preview.AUTO),
                v3.Int.Input("max_resolution", default=512, min=128, max=1280, step=32),
                v3.Int.Input("preview_fps", default=8, min=1, max=25),
            ],
            outputs=[ENGINE.Output("engine", display_name="engine")],
            hidden=[v3.Hidden.unique_id],
        ))

    @classmethod
    def execute(cls, engine, tiny_vae: str = preview.AUTO, max_resolution: int = 512, preview_fps: int = 8):
        path = preview.path_of(tiny_vae)
        if not path and tiny_vae == preview.AUTO:
            print(f"[magi2-preview] rough colors. For a sharp preview put this file into ComfyUI/models/vae_approx: {preview.GET}", flush=True)
        return v3.NodeOutput(EngineHandle(engine.settings, engine.lora, preview.Watch(str(cls.hidden.unique_id), path, int(max_resolution), int(preview_fps))))


class Magi2TiedExperts(ComfyExtension):
    async def get_node_list(self) -> list[type[v3.ComfyNode]]:
        return NODES


NODES = [
    Magi2SM120Loader,
    Magi2SM120LoraLoader, Magi2SM120LatentUpscaler,
    Magi2SM120LoadCond,
    Magi2SM120OmniEncode,
    Magi2SM120EncodeCond,
    Magi2SM120Sampler,
    Magi2SM120TwoStageSampler,
    Magi2SM120DraftBoard,
    Magi2SM120FinishDraft,
    Magi2SM120Preview,
]


async def comfy_entrypoint() -> Magi2TiedExperts:
    return Magi2TiedExperts()
