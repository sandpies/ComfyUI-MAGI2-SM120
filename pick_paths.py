"""What the path lists on the nodes offer, so nobody has to type a path: what is on this PC, and a look into its folders for Browse."""
from __future__ import annotations

import os
import string

import folder_paths

import pack_paths

ENDS = {
    "vae": (".pth", ".safetensors"), "lora": (".safetensors",), "cond": (".pt",), "mp4": (".mp4",),
    "video": (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"), "audio": (".wav", ".mp3", ".flac", ".ogg", ".m4a"),
}  # fmt: skip
FOLDERS = ("model", "second", "encoder", "folder")


def drives() -> list[str]:
    return [f"{d}:/" for d in string.ascii_uppercase if os.path.isdir(f"{d}:/")] if os.name == "nt" else ["/"]


def _tidy(path: str) -> str:
    return os.path.normpath(path).replace("\\", "/")


def _inside(folder: str) -> list[os.DirEntry]:
    try:
        return sorted((e for e in os.scandir(folder) if not e.name.startswith((".", "$"))), key=lambda e: e.name.lower())
    except OSError:
        return []


def _is_dir(entry: os.DirEntry) -> bool:
    try:
        return entry.is_dir()
    except OSError:
        return False


def holds_model(folder: str) -> bool:
    return os.path.isdir(os.path.join(folder, "base")) and any(os.path.isdir(os.path.join(folder, n)) for n in ("experts", "vae", "text_encoder", "text_encoder_fp8", "text_encoder_4bit"))


def _holds_part(folder: str) -> bool:
    return any(e.name.startswith("model-000") and e.name.endswith(".safetensors") for e in _inside(os.path.join(folder, "base")))


def _files(folder: str, kind: str, newest: int = 0) -> list[str]:
    got = [e for e in _inside(folder) if e.name.lower().endswith(ENDS[kind]) and not _is_dir(e)]
    if newest:
        got = sorted(got, key=lambda e: -e.stat().st_mtime)[:newest]
    return [_tidy(e.path) for e in got]


def found(kind: str, root: str, loras: dict[str, str]) -> dict:
    """{"auto": what an empty field takes, "found": [paths]}"""
    if kind in ("model", "second"):
        near = [e.path for d in drives() for e in _inside(d) if _is_dir(e)] + [os.path.join(folder_paths.models_dir, "magi2")]
        got = [_tidy(f) for f in near if (holds_model if kind == "model" else _holds_part)(f)]
        return {"auto": _tidy(pack_paths.CHECKPOINT) if kind == "model" else _tidy(pack_paths.CHECKPOINT_2) if pack_paths.CHECKPOINT_2 else "", "found": list(dict.fromkeys(got))}
    if kind == "encoder":
        return {"auto": "the list at the top", "found": []}
    if kind == "vae":
        return {"auto": _tidy(os.path.join(root, "vae", "Wan2.2_VAE.pth")), "found": _files(os.path.join(root, "vae"), kind) + [f for d in folder_paths.get_folder_paths("vae") for f in _files(d, kind) if "wan2.2" in f.lower() or "wan2_2" in f.lower()]}
    if kind == "lora":
        return {"auto": "", "found": [_tidy(p) for p in loras.values()]}
    if kind == "cond":
        return {"auto": "", "found": _files(os.path.join(root, "cond_cache"), kind, 30)}
    if kind in ("video", "audio"):
        return {"auto": "", "found": _files(folder_paths.get_input_directory(), kind, 60)}
    if kind == "folder":
        return {"auto": _tidy(os.path.join(root, "cond_cache")), "found": []}
    return {"auto": "", "found": []}


def look(path: str, kind: str) -> dict:
    """One folder for Browse: its folders, and the files that fit."""
    path = str(path or "").strip().strip("\"'")
    if not path:
        return {"path": "", "up": None, "folders": [{"name": d, "path": d, "model": False} for d in drives()], "files": []}
    path = os.path.abspath(path)
    while not os.path.isdir(path):
        if os.path.dirname(path) == path:
            return look("", kind)
        path = os.path.dirname(path)
    up = os.path.dirname(path)
    inside, model = _inside(path), kind in ("model", "second")
    return {
        "path": _tidy(path), "up": "" if up == path else _tidy(up),
        "folders": [{"name": e.name, "path": _tidy(e.path), "model": model and (holds_model(e.path) or _holds_part(e.path))} for e in inside if _is_dir(e)],
        "files": [] if kind in FOLDERS else [{"name": e.name, "path": _tidy(e.path)} for e in inside if e.name.lower().endswith(ENDS[kind]) and not _is_dir(e)],
    }  # fmt: skip
