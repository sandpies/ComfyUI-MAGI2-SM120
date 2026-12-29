"""ComfyUI node wrappers around the verified Windows SM120 MAGI-2 engine."""
from __future__ import annotations

import contextlib
import gc
import importlib.metadata
import io
import os
import sys
import tempfile
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine"))
import pack_paths

pack_paths.add_to_path()

import folder_paths
from aiohttp import web
from server import PromptServer

from . import omni_refs, tooltips

import generate_magi2_win as gwin
import model_check
import prompt_cache_key as pck
import two_stage_core as ts_core
from inference.common.magi2_config import DataProxyConfig
from inference.model.ear_vae import AudioVAE
from inference.model.turbo_vaed import get_turbo_vaed
from inference.pipeline.data_proxy import References, Sequence
from inference.pipeline.pipeline import SIZES, _shift, _vae_input, latent_lengths, sample_noise, save_video, tail_frames
from inference.pipeline.references import (
    load_reference_audio,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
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

# Keep the base weights intact across LoRA changes.
_ENGINE_CACHE: dict[str, object] = {"engine": None, "lora_sig": None, "cfg": None}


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


def _check_model(first, second, drives, ssds) -> dict:
    one, two = _folders(first, second, ssds)
    other = _folders(first, second)[1]
    return model_check.check(one, two, drives or "", ssds or "auto", other)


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
        gc.collect()
        torch.cuda.empty_cache()


def _engine_for(s: dict):
    """The shared engine with these loader settings: built when missing or set up differently, else only retuned."""
    gwin.C_ROOT, gwin.D_ROOT = s["c_root"], s["d_root"]
    gwin.C_BASE, gwin.D_BASE = os.path.join(s["c_root"], "base"), os.path.join(s["d_root"], "base")
    gwin.TURBO_VAE_DIR = os.path.join(s["c_root"], "turbo_vae")
    gwin.AUDIO_VAE_DIR = os.path.join(s["c_root"], "ear_vae")
    gwin.AUDIO_STATS = os.path.join(gwin.C_BASE, "audio_latent_stats.safetensors")
    drives = model_check.drive_list(s["c_root"], s["d_root"], s["drives"])
    first_keep = s["first_step_keep"] if s["first_step_keep"] > 0.0 else None
    fp8_ready = all(os.path.isfile(os.path.join(gwin.C_BASE, f"non_exp_fp8.{ext}")) for ext in ("bin", "json"))
    want_fp8 = s["non_exp_fp8"] if s["non_exp_fp8"] != "auto" else ("on" if fp8_ready else "off")
    cfg = (s["c_root"], s["d_root"], tuple(drives), s["bounce_mib"], want_fp8)
    if _ENGINE_CACHE["engine"] is None or _ENGINE_CACHE["cfg"] != cfg:
        _release_engine()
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
        )
        _ENGINE_CACHE["cfg"] = cfg
        return _ENGINE_CACHE["engine"]
    eng = _ENGINE_CACHE["engine"]
    eng.keep_frac_late, eng.dense_first_n, eng.first_step_keep = s["keep_frac"], s["dense_first_n"], first_keep
    eng.chunk, eng.moe_chunk = s["chunk"], s["moe_chunk"]
    if abs(eng.vram_cache_gib - float(s["vram_cache_gib"])) > 1e-3:
        eng.vram_cache_gib = float(s["vram_cache_gib"])
        eng.invalidate_vram_cache()
    return eng


class EngineHandle:
    """The loader's settings plus the LoRA this wire asks for. The model itself loads when sampling starts: the text
    encoder and the video model never sit in RAM together, and a bypassed LoRA node leaves nothing behind."""

    def __init__(self, settings: dict, lora=None):
        self.settings, self.lora = settings, lora

    def ready(self):
        engine = _engine_for(self.settings)
        if _ENGINE_CACHE["lora_sig"] != self.lora:
            # Unmerged on purpose: packed FP8 values have separate scales, an in-place merge loses the delta.
            engine.lora_bank = None
            _ENGINE_CACHE["lora_sig"] = None
            if self.lora:
                engine.lora_bank = gwin.RuntimeLoraBank(self.lora[0], strength=self.lora[1], device="cuda")
                _ENGINE_CACHE["lora_sig"] = self.lora
        name = f"{os.path.basename(self.lora[0])} x {self.lora[1]:g}" if self.lora else "none"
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


class Magi2SM120LoraLoader:
    """Puts a MAGI-2 LoRA on the engine, unmerged (safe on FP8). Sits between the loader and a sampler."""

    CATEGORY = "MAGI-2 SM120"
    RETURN_TYPES = ("MAGI2_ENGINE",)
    RETURN_NAMES = ("engine",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "engine": ("MAGI2_ENGINE",),
                "lora": (list(_lora_files()) or ["put LoRAs in models/loras"],),
                "strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
            }
        }

    def apply(self, engine, lora: str, strength: float):
        if engine.lora:
            raise ValueError("One LoRA at a time: clear lora_path in the loader, or use a single LoRA node.")
        path = _lora_files().get(lora)
        if path is None:
            raise ValueError(f"LoRA not found: {lora}")
        if abs(strength) < 1e-6:
            return (engine,)
        return (EngineHandle(engine.settings, (path, round(float(strength), 4))),)


class Magi2SM120Loader:
    CATEGORY = "MAGI-2 SM120"
    RETURN_TYPES = ("MAGI2_ENGINE",)
    RETURN_NAMES = ("engine",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "c_root": ("STRING", {"default": ""}),
                "d_root": ("STRING", {"default": ""}),
                "keep_frac": ("FLOAT", {"default": 0.15, "min": 0.05, "max": 1.0, "step": 0.01, "advanced": True}),
                "dense_first_n": ("INT", {"default": 2, "min": 0, "max": 16, "advanced": True}),
                "chunk": ("INT", {"default": 16384, "min": 2048, "max": 65536, "step": 2048, "advanced": True}),
                "moe_chunk": ("INT", {"default": 32768, "min": 4096, "max": 65536, "step": 4096, "advanced": True}),
            },
            "optional": {
                "drives": ("STRING", {"default": "", "advanced": True}),
                "non_exp_fp8": (["auto", "on", "off"], {"default": "auto"}),
                "lora_path": ("STRING", {"default": "", "advanced": True}),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05, "advanced": True}),
                "first_step_keep": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05, "advanced": True}),
                "vram_cache_gib": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 12.0, "step": 0.5, "advanced": True}),
                "bounce_mib": ("INT", {"default": 1280, "min": 0, "max": 2048, "step": 128, "advanced": True}),
                "ssds": (list(model_check.SSDS), {"default": "auto"}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, c_root="", d_root="", drives="", ssds="auto"):
        return _check_model(c_root, d_root, drives, ssds)["error"] or True

    def load(
        self,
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
    ):
        c_root, d_root = _folders(c_root, d_root, ssds)
        settings = dict(
            c_root=c_root, d_root=d_root, drives=drives, keep_frac=keep_frac, dense_first_n=dense_first_n, chunk=chunk,
            moe_chunk=moe_chunk, non_exp_fp8=non_exp_fp8, first_step_keep=first_step_keep,
            vram_cache_gib=vram_cache_gib, bounce_mib=bounce_mib,
        )  # fmt: skip
        lora = (lora_path.strip(), round(float(lora_strength), 4)) if lora_path.strip() else None
        return (EngineHandle(settings, lora),)


class Magi2SM120LoadCond:
    CATEGORY = "MAGI-2 SM120"
    RETURN_TYPES = ("MAGI2_COND",)
    RETURN_NAMES = ("cond",)
    FUNCTION = "load_cond"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cache_path": (
                    "STRING",
                    {
                        "default": ""
                    },
                ),
            }
        }

    def load_cond(self, cache_path: str):
        cond = torch.load(cache_path, map_location="cpu")
        return (cond,)


def _encode_groups(
    prompt: str, groups: list[dict], text_encoder_dir: str, wan_vae_path: str, cache_dir: str, root: str
) -> dict:
    """Reference groups + prompt -> conditioning, from the cache when nothing changed."""
    text_encoder_dir = text_encoder_dir.strip() or os.path.join(root, "text_encoder")
    cache_dir = cache_dir.strip() or os.path.join(root, "cond_cache")
    os.makedirs(cache_dir, exist_ok=True)
    groups = parse_groups(groups)
    images, videos, audios, parents = split_groups(groups)
    all_paths = [*images, *videos, *audios]

    key_info = pck.build_conditioning_key(
        prompt,
        all_paths,
        tokenizer_rev=f"transformers-{importlib.metadata.version('transformers')}",
        extra_opts={"slots": omni_refs.slot_layout(groups)} if groups else None,
    )
    cache_file = os.path.join(cache_dir, f"cond_{key_info['key']}.pt")
    if os.path.isfile(cache_file):
        print(f"[magi2-node] Cond cache HIT: {cache_file}", flush=True)
        return torch.load(cache_file, map_location="cpu")

    _release_engine()  # both models at once do not fit in 64 GB
    with _without_docstring_noise():
        import transformers.models.qwen3_vl.video_processing_qwen3_vl  # noqa: F401
        from transformers import AutoProcessor, Qwen3_5Model
    from inference.model.text_encoder import FEATURE_LAYER, JointTextEncoder
    from inference.model.vae2_2 import get_vae2_2

    dev = torch.device("cuda")
    te = object.__new__(JointTextEncoder)
    te.device, te.offload = dev, False
    te.processor = AutoProcessor.from_pretrained(text_encoder_dir, local_files_only=True)
    te.model = (
        Qwen3_5Model.from_pretrained(
            text_encoder_dir,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
            max_memory={0: "24GiB", "cpu": "36GiB"},
            local_files_only=True,
        )
        .eval()
        .requires_grad_(False)
    )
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
            output_hidden_states=[FEATURE_LAYER],
        )
        feat = res.hidden_states[-3][0, prompt_start:].to(device="cpu", dtype=torch.bfloat16)
    del te
    gc.collect()
    torch.cuda.empty_cache()

    ref_lats: list[torch.Tensor] = []
    ref_vid_lats: list[torch.Tensor] = []
    if images or videos:
        torch._dynamo.config.disable = True
        vae_file = wan_vae_path.strip() or os.path.join(root, "vae", "Wan2.2_VAE.pth")
        vae = get_vae2_2(vae_file, dev, weight_dtype=torch.float32)
        with torch.no_grad():
            for p in images:
                ref_lats.append(vae.encode(_vae_input(prepare_reference_image(p), dev))[0].cpu())
            for p in videos:
                ref_vid_lats.append(vae.encode(_vae_input(prepare_reference_video(p), dev))[0].cpu())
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


class Magi2SM120EncodeCond:
    CATEGORY = "MAGI-2 SM120"
    RETURN_TYPES = ("MAGI2_COND",)
    RETURN_NAMES = ("cond",)
    FUNCTION = "encode"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "text_encoder_dir": ("STRING", {"default": ""}),
                "wan_vae_path": ("STRING", {"default": ""}),
                "cache_dir": ("STRING", {"default": ""}),
            },
            "optional": {
                "ref_image_1": ("IMAGE",),
                "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",),
                "ref_image_4": ("IMAGE",),
                "ref_video_1": ("STRING", {"default": ""}),
                "ref_audio_1": ("STRING", {"default": ""}),
                "extra_refs_json": ("STRING", {"multiline": True, "default": ""}),
            },
            "hidden": {"graph": "PROMPT"},
        }

    def encode(
        self,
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
        graph=None,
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

            return (_encode_groups(prompt, groups, text_encoder_dir, wan_vae_path, cache_dir, _loader_folder(graph)),)


class Magi2SM120OmniEncode:
    """Prompt and references in one node: drop files on the board, slot numbers and reference lines are written for you."""

    CATEGORY = "MAGI-2 SM120"
    RETURN_TYPES = ("MAGI2_COND", "STRING")
    RETURN_NAMES = ("cond", "full_prompt")
    FUNCTION = "encode"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "refs": ("MAGI2_REFBOARD", {"default": "[]", "roles": {k: list(v) for k, v in omni_refs.ROLES.items()}, "limits": omni_refs.LIMITS}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "text_encoder_dir": ("STRING", {"default": "", "advanced": True}),
                "wan_vae_path": ("STRING", {"default": "", "advanced": True}),
                "cache_dir": ("STRING", {"default": "", "advanced": True}),
            },
            "hidden": {"graph": "PROMPT"},
        }

    @classmethod
    def VALIDATE_INPUTS(cls, refs="[]", prompt=""):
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
    def IS_CHANGED(cls, refs="[]", **_):
        root = folder_paths.get_input_directory()
        paths = [omni_refs.resolve(r["file"], root) for r in omni_refs.parse_board(refs)]
        return str([(p, os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in paths if os.path.isfile(p)])

    def encode(self, refs: str, prompt: str, text_encoder_dir: str, wan_vae_path: str, cache_dir: str, graph=None):
        board = omni_refs.parse_board(refs)
        groups = omni_refs.to_groups(board, folder_paths.get_input_directory())
        full = omni_refs.compose(prompt, board)
        print(f"[magi2-node] Omni prompt with {len(board)} reference(s):\n{full}", flush=True)
        return (_encode_groups(full, groups, text_encoder_dir, wan_vae_path, cache_dir, _loader_folder(graph)), full)


@PromptServer.instance.routes.post("/magi2_sm120/check")
async def _check_route(request):
    data = await request.json()
    return web.json_response(_check_model(data.get("c_root"), data.get("d_root"), data.get("drives"), data.get("ssds")))


@PromptServer.instance.routes.post("/magi2_sm120/compose")
async def _compose_route(request):
    data = await request.json()
    try:
        return web.json_response({"text": omni_refs.compose(str(data.get("prompt") or ""), omni_refs.parse_board(data.get("refs")))})
    except ValueError as e:
        return web.json_response({"error": str(e)}, status=400)


class Magi2SM120Sampler:
    CATEGORY = "MAGI-2 SM120"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "mp4_path")
    FUNCTION = "sample"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "engine": ("MAGI2_ENGINE",),
                "cond": ("MAGI2_COND",),
                "resolution": (["720p", "540p"], {"default": "720p"}),
                "aspect_ratio": (["16:9", "9:16", "4:3", "3:4", "1:1"], {"default": "16:9"}),
                "seconds": ("FLOAT", {"default": 5.0, "min": 2.0, "max": 12.0, "step": 0.5}),
                "fps": ("FLOAT", {"default": 25.0, "min": 12.5, "max": 25.0, "step": 12.5, "advanced": True}),
                "steps": ("INT", {"default": 16, "min": 2, "max": 32}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "fbc_v_thresh": ("FLOAT", {"default": 0.065, "min": 0.0, "max": 0.5, "step": 0.005, "advanced": True}),
                "fbc_a_thresh": ("FLOAT", {"default": 0.115, "min": 0.0, "max": 0.5, "step": 0.005, "advanced": True}),
                "fbc_max_consec": ("INT", {"default": 1, "min": 0, "max": 4, "advanced": True}),
            },
            "optional": {
                "out_mp4": ("STRING", {"default": "", "advanced": True}),
            },
        }

    def sample(
        self,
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
    ):
        engine = engine.ready()
        dev = torch.device("cuda")
        w, h = SIZES[resolution][aspect_ratio]
        T, A = latent_lengths(seconds, fps, 4)
        grid = (T, h // 16, w // 16)
        text_dev = cond["text"].to(dev)
        refs_dev = _build_refs(cond, dev)
        dpc = DataProxyConfig(time_channel_dim=64, audio_latent_fps=43.066, time_pos_fps=5.0)
        seq = Sequence(dpc, grid=grid, fps=fps, stride=4, audio_len=A, text=text_dev, refs=refs_dev, device=dev)
        video = sample_noise((1, 48, *grid), seed=seed, stream="base_video", device=dev)[0]
        audio = sample_noise((1, A, 64), seed=seed, stream="base_audio", device=dev)[0]

        engine.step_idx = 0
        engine.prev_l1_vid = None
        engine.prev_l1_aud = None
        engine.prev_out = None
        engine.consec_skips = 0
        engine.total_skips = 0
        engine.cur_v_gen = seq.V
        engine.fbc_v_thresh = fbc_v_thresh
        engine.fbc_a_thresh = fbc_a_thresh
        engine.fbc_max_consec = fbc_max_consec

        schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
        v_ts, a_ts = _shift(schedule, 7.0), _shift(schedule, 3.0)
        t0 = time.perf_counter()
        for i in range(steps):
            vt = v_ts[i].repeat(T)
            vv, va = seq.forward(engine, video, vt, audio, audio_t=float(a_ts[i]))
            video = video - vv * (v_ts[i] - v_ts[i + 1]).to(dev)
            audio = audio - va * (a_ts[i] - a_ts[i + 1]).to(dev)
        print(f"[magi2-node] Denoised {resolution} {steps} steps in {time.perf_counter()-t0:.1f}s (skips={engine.total_skips})", flush=True)

        # Free VRAM cache before VAE decode so 720p decode has full headroom; auto-rebuilds in ~1s next render.
        engine.invalidate_vram_cache()
        gc.collect()
        torch.cuda.empty_cache()
        turbo = get_turbo_vaed(gwin.TURBO_VAE_DIR, dev, torch.bfloat16)
        with torch.no_grad():
            vo = turbo.decode(video[None].to(dev, torch.bfloat16))[0]
            chunks = [
                vo[:, st : st + 16].float().mul(0.5).add(0.5).clamp(0, 1).permute(1, 2, 3, 0).cpu()
                for st in range(0, vo.shape[1], 16)
            ]
            imgs_t = torch.cat(chunks + [chunks[-1][-1:]] * tail_frames(fps), dim=0)
        del turbo, vo
        torch.cuda.empty_cache()

        avae = AudioVAE(gwin.AUDIO_VAE_DIR, gwin.AUDIO_STATS, dev)
        with torch.no_grad():
            wav_ct = avae.decode(audio).float().cpu()  # [C, samples]
        sr = int(avae.sample_rate)
        del avae
        torch.cuda.empty_cache()

        mp4_out = out_mp4.strip()
        if mp4_out:
            os.makedirs(os.path.dirname(os.path.abspath(mp4_out)), exist_ok=True)
            frames_u8 = (imgs_t.numpy() * 255.0).clip(0, 255).astype(np.uint8)
            save_video(mp4_out, frames_u8, fps, wav_ct.T.numpy(), sr)

        return (imgs_t, {"waveform": wav_ct.unsqueeze(0), "sample_rate": sr}, float(fps), mp4_out)


class Magi2SM120TwoStageSampler:
    """Two-stage pixel-enlarge sampler (8 small draft + 4 full 720p steps; ~2x fewer full steps)."""

    CATEGORY = "MAGI-2 SM120"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "mp4_path")
    FUNCTION = "sample"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "engine": ("MAGI2_ENGINE",),
                "cond": ("MAGI2_COND",),
                "resolution": (["720p", "540p"], {"default": "720p"}),
                "aspect_ratio": (["16:9", "9:16", "4:3", "3:4", "1:1"], {"default": "16:9"}),
                "seconds": ("FLOAT", {"default": 5.0, "min": 2.0, "max": 12.0, "step": 0.5}),
                "fps": ("FLOAT", {"default": 25.0, "min": 12.5, "max": 25.0, "step": 12.5, "advanced": True}),
                "draft_steps": ("INT", {"default": 8, "min": 2, "max": 24, "advanced": True}),
                "draft_scale": ("FLOAT", {"default": 0.6, "min": 0.4, "max": 0.85, "step": 0.05, "advanced": True}),
                "full_steps": ("INT", {"default": 4, "min": 1, "max": 12}),
                "start_t": ("FLOAT", {"default": 0.92, "min": 0.5, "max": 1.0, "step": 0.02, "advanced": True}),
                "full_shift": ("FLOAT", {"default": 1.8, "min": 0.5, "max": 5.0, "step": 0.1, "advanced": True}),
                "hold": ("STRING", {"default": "1,1,1,0.6", "advanced": True}),
                "hold_sigma": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 6.0, "step": 0.25, "advanced": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "wan_vae_path": ("STRING", {"default": "", "advanced": True}),
                "out_mp4": ("STRING", {"default": "", "advanced": True}),
            },
        }

    def sample(
        self,
        engine,
        cond: dict,
        resolution: str,
        aspect_ratio: str,
        seconds: float,
        fps: float,
        draft_steps: int,
        draft_scale: float,
        full_steps: int,
        start_t: float,
        full_shift: float,
        hold: str,
        hold_sigma: float,
        seed: int,
        wan_vae_path: str = "",
        out_mp4: str = "",
    ):
        engine = engine.ready()
        torch._dynamo.config.disable = True
        vae_file = wan_vae_path.strip() or os.path.join(gwin.C_ROOT, "vae", "Wan2.2_VAE.pth")
        dev = torch.device("cuda")
        w, h = SIZES[resolution][aspect_ratio]
        T, A = latent_lengths(seconds, fps, 4)
        H, W = h // 16, w // 16
        dh, dw = ts_core.draft_grid(H, W, draft_scale)
        hold_vals = [float(v) for v in hold.split(",") if v.strip()]

        def _reset(v_gen: int):
            engine.step_idx = engine.consec_skips = engine.total_skips = 0
            engine.prev_l1_vid = engine.prev_l1_aud = engine.prev_out = None
            engine.cur_v_gen = v_gen
            engine.fbc_v_thresh = 0.0

        def _seq(grid):
            refs = _build_refs(cond, dev)
            dpc = DataProxyConfig(time_channel_dim=64, audio_latent_fps=43.066, time_pos_fps=5.0)
            return Sequence(dpc, grid=grid, fps=fps, stride=4, audio_len=A, text=cond["text"].to(dev), refs=refs, device=dev)

        def _caller(seq):
            def _fwd(video, tv, audio, ta):
                return seq.forward(engine, video, torch.full((T,), tv), audio, audio_t=ta)
            return _fwd

        t0 = time.perf_counter()
        seq_d = _seq((T, dh, dw))
        _reset(seq_d.V)
        sched = torch.linspace(1.0, 0.0, draft_steps + 1, dtype=torch.float32)
        v_d = sample_noise((1, 48, T, dh, dw), seed=seed, stream="base_video", device=dev)[0]
        a_d = sample_noise((1, A, 64), seed=seed, stream="base_audio", device=dev)[0]
        small, audio = ts_core.run_draft(_caller(seq_d), v_d, a_d, ts_core.shift(sched, 7.0), ts_core.shift(sched, 3.0))
        del seq_d, v_d
        t_draft = time.perf_counter() - t0

        t1 = time.perf_counter()
        engine.invalidate_vram_cache()
        gc.collect()
        torch.cuda.empty_cache()
        turbo = get_turbo_vaed(gwin.TURBO_VAE_DIR, dev, torch.bfloat16)
        with torch.no_grad():
            pixels = turbo.decode(small[None].to(dev, torch.bfloat16))[0].float().clamp_(-1, 1).cpu()
        del turbo, small
        gc.collect()
        torch.cuda.empty_cache()

        from inference.model.vae2_2 import get_vae2_2
        vae = get_vae2_2(vae_file, dev, weight_dtype=torch.float32)
        with torch.no_grad():
            big = vae.encode(ts_core.enlarge(pixels, h, w, dev)[None].to(dev, torch.float32))[0].float()
        del vae, pixels
        gc.collect()
        torch.cuda.empty_cache()
        t_mid = time.perf_counter() - t1

        t2 = time.perf_counter()
        seq_f = _seq((T, H, W))
        _reset(seq_f.V)
        ts = ts_core.refine_times(full_steps, start_t, full_shift)
        noise = sample_noise((1, 48, T, H, W), seed=seed, stream="refine_video", device=dev)[0]
        video = ts_core.run_refine(_caller(seq_f), big, noise, audio, ts, hold_vals, hold_sigma)
        del seq_f, noise, big
        t_full = time.perf_counter() - t2
        print(f"[magi2-2stage] draft {t_draft:.1f}s | enlarge {t_mid:.1f}s | full {t_full:.1f}s", flush=True)

        engine.invalidate_vram_cache()
        gc.collect()
        torch.cuda.empty_cache()
        turbo = get_turbo_vaed(gwin.TURBO_VAE_DIR, dev, torch.bfloat16)
        with torch.no_grad():
            vo = turbo.decode(video[None].to(dev, torch.bfloat16))[0]
            chunks = [
                vo[:, st : st + 16].float().mul(0.5).add(0.5).clamp(0, 1).permute(1, 2, 3, 0).cpu()
                for st in range(0, vo.shape[1], 16)
            ]
            imgs_t = torch.cat(chunks + [chunks[-1][-1:]] * tail_frames(fps), dim=0)
        del turbo, vo
        torch.cuda.empty_cache()

        avae = AudioVAE(gwin.AUDIO_VAE_DIR, gwin.AUDIO_STATS, dev)
        with torch.no_grad():
            wav_ct = avae.decode(audio.to(dev)).float().cpu()
        sr = int(avae.sample_rate)
        del avae
        torch.cuda.empty_cache()

        mp4_out = out_mp4.strip()
        if mp4_out:
            os.makedirs(os.path.dirname(os.path.abspath(mp4_out)), exist_ok=True)
            frames_u8 = (imgs_t.numpy() * 255.0).clip(0, 255).astype(np.uint8)
            save_video(mp4_out, frames_u8, fps, wav_ct.T.numpy(), sr)

        return (imgs_t, {"waveform": wav_ct.unsqueeze(0), "sample_rate": sr}, float(fps), mp4_out)


NODE_CLASS_MAPPINGS = {
    "Magi2SM120Loader": Magi2SM120Loader,
    "Magi2SM120LoraLoader": Magi2SM120LoraLoader,
    "Magi2SM120LoadCond": Magi2SM120LoadCond,
    "Magi2SM120OmniEncode": Magi2SM120OmniEncode,
    "Magi2SM120EncodeCond": Magi2SM120EncodeCond,
    "Magi2SM120Sampler": Magi2SM120Sampler,
    "Magi2SM120TwoStageSampler": Magi2SM120TwoStageSampler,
}

tooltips.apply(NODE_CLASS_MAPPINGS)

NODE_DISPLAY_NAME_MAPPINGS = {
    "Magi2SM120Loader": "MAGI-2 SM120 Loader",
    "Magi2SM120LoraLoader": "MAGI-2 SM120 LoRA",
    "Magi2SM120LoadCond": "MAGI-2 SM120 Load Cached Cond",
    "Magi2SM120OmniEncode": "MAGI-2 SM120 Omni Prompt + References",
    "Magi2SM120EncodeCond": "MAGI-2 SM120 Encode Prompt/Ref (wired)",
    "Magi2SM120Sampler": "MAGI-2 SM120 Sampler",
    "Magi2SM120TwoStageSampler": "MAGI-2 SM120 Two-Stage Sampler",
}
