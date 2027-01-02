"""Finished drafts on disk, so a draft is never drawn twice. No engine and no ComfyUI in here: runs on a CPU.

One draft = <id>.safetensors (small film + finished sound) and <id>.mp4 (what the board plays). Later it may get
<id>.big_<hash>.safetensors (the enlarged film) and <id>.final_<hash>.safetensors (the full-size result, saved before
it is decoded). The id covers everything that changes the draft, the engine's own code included. All safe to delete.
"""
from __future__ import annotations

import hashlib
import json
import os

import torch
from safetensors.torch import load_file, save_file

FOLDER = "magi2_drafts"
# The engine files that decide how a picture looks. An edit to one of them means new drafts.
PICTURE_CODE = (
    "any_attention.py", "compiled/index.json", "expert_files.py", "experts.py", "flash_kernels.py", "fp8_dense.py", "generate_magi2_win.py", "int8_dense.py", "mmq_gpu.py", "packed_gpu.py", "sage_quant.py", "triton_mhc.py",
    "triton_rope_gate.py", "triton_router.py", "two_stage_core.py",
)


def digest(value, length: int = 16) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:length]


def code_print(engine_dir: str) -> str:
    h = hashlib.sha256()
    for name in PICTURE_CODE:
        with open(os.path.join(engine_dir, name), "rb") as f:
            h.update(name.encode() + b"\0" + f.read().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def cond_print(cond: dict) -> str:
    """The prompt and references as the model gets them, whatever file or node they came from."""
    h = hashlib.sha256()
    for name in ("text", "ref_images", "ref_videos", "ref_audios"):
        value = cond.get(name)
        tensors = [value] if torch.is_tensor(value) else list(value or [])
        h.update(f"{name}:{len(tensors)};".encode())
        for t in tensors:
            t = t.detach().cpu().contiguous()
            h.update(f"{t.dtype}{tuple(t.shape)}".encode())
            h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    h.update(json.dumps([None if p is None else int(p) for p in cond.get("audio_parents") or []]).encode())
    for keep in [*(cond.get("ref_keep") or []), *(cond.get("video_keep") or [])]:
        h.update(f"{tuple(keep.shape)}".encode() + keep.numpy().tobytes())
    return h.hexdigest()


def file_print(path: str) -> list:
    st = os.stat(path)
    return [os.path.basename(path), st.st_size, st.st_mtime_ns]


class Store:
    def __init__(self, output_dir: str):
        self.root = os.path.join(output_dir, FOLDER)

    def path(self, name: str, ext: str = "safetensors") -> str:
        return os.path.join(self.root, f"{name}.{ext}")

    def save(self, name: str, **tensors) -> None:
        """Written aside, then moved in whole: a file that exists is complete."""
        os.makedirs(self.root, exist_ok=True)
        aside = self.path(name) + ".part"
        save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, aside)
        os.replace(aside, self.path(name))

    def load(self, name: str, *wanted: str) -> dict | None:
        """The tensors, or None when they are missing or damaged (then they are simply made again)."""
        path = self.path(name)
        if not os.path.isfile(path):
            return None
        try:
            got = load_file(path)
        except Exception as e:
            print(f"[magi2-draft] {os.path.basename(path)} cannot be read ({e}): making it again", flush=True)
            return None
        return got if all(k in got for k in wanted) else None

    def has_clip(self, name: str) -> bool:
        return os.path.isfile(self.path(name, "mp4"))
