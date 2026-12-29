"""Where things live on this PC: MAGI2_* environment variables, then paths.json next to the pack, then defaults."""
from __future__ import annotations

import json
import os
import sys

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FILE = os.path.join(PACK, "paths.json")


def _load() -> dict:
    if not os.path.isfile(_FILE):
        return {}
    with open(_FILE, encoding="utf-8") as f:
        return json.load(f)


_SAVED = _load()


def setting(name: str, default: str = "") -> str:
    return os.environ.get(f"MAGI2_{name.upper()}", "").strip() or str(_SAVED.get(name) or "").strip() or default


# MAGI-2 inference code: git clone https://github.com/SandAI-org/MAGI-2 into this pack.
MAGI2_REPO = setting("repo", os.path.join(PACK, "MAGI-2"))
# Checkpoint folder: base/ text_encoder/ vae/ turbo_vae/ ear_vae/ loras/
CHECKPOINT = setting("checkpoint", os.path.normpath(os.path.join(PACK, "..", "..", "models", "magi2")))
# Optional folder on a second drive whose base/ holds some of the expert shards.
CHECKPOINT_2 = setting("checkpoint_2")
# Optional extra library folders, separated by ";" (FlashInfer unpacked outside the venv). The last one wins.
LIBRARIES = [p.strip() for p in setting("libraries").split(";") if p.strip()]


def add_to_path() -> None:
    if not os.path.isfile(os.path.join(MAGI2_REPO, "inference", "pipeline", "pipeline.py")):
        raise RuntimeError(
            f"MAGI-2 inference code not found in {MAGI2_REPO}. Run: git clone https://github.com/SandAI-org/MAGI-2 "
            f'"{os.path.join(PACK, "MAGI-2")}" (or set "repo" in paths.json), then restart ComfyUI.'
        )
    for p in (*LIBRARIES, MAGI2_REPO, os.path.join(PACK, "engine")):
        if os.path.isdir(p):
            if p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)
