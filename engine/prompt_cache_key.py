"""Hash-keyed conditioning cache key builder for MAGI-2 R2VA.

Prevents stale `/tmp/magi2_text_cache.pt` reuse across changed prompts,
reference images, encoder revisions, templates, or processing options.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Iterable


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def build_conditioning_key(
    prompt: str,
    ref_paths: Iterable[str] = (),
    *,
    encoder_rev: str = "Qwen3.5-27B-L61",
    tokenizer_rev: str = "transformers-5.17.0",
    template_id: str = "sandai-zh-v1",
    extra_opts: dict | None = None,
) -> dict:
    refs = []
    for p in ref_paths:
        ap = os.path.abspath(p)
        refs.append({"name": os.path.basename(ap), "size": os.path.getsize(ap), "sha256": _file_sha256(ap)})
    payload = {
        "prompt": prompt,
        "refs": refs,
        "encoder_rev": encoder_rev,
        "tokenizer_rev": tokenizer_rev,
        "template_id": template_id,
        "extra_opts": extra_opts or {},
    }
    canon = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(canon).hexdigest()[:16]
    return {"key": digest, "meta": payload}


def build_run_identity(
    cond_key: dict,
    *,
    seed: int,
    steps: int,
    width: int,
    height: int,
    fps: float,
    seconds: float,
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
) -> dict:
    return {
        "cond_key": cond_key["key"],
        "prompt": cond_key["meta"]["prompt"],
        "refs": cond_key["meta"]["refs"],
        "encoder_rev": cond_key["meta"]["encoder_rev"],
        "seed": seed,
        "steps": steps,
        "size": [width, height],
        "fps": fps,
        "seconds": seconds,
        "video_shift": video_shift,
        "audio_shift": audio_shift,
    }


if __name__ == "__main__":
    k1 = build_conditioning_key("Hello world")
    k2 = build_conditioning_key("Hello world!")
    k3 = build_conditioning_key("Hello world")
    assert k1["key"] != k2["key"], "Prompt change must miss cache"
    assert k1["key"] == k3["key"], "Identical prompt must hit cache"
    print(f"[selftest] PASS k1={k1['key']} k2={k2['key']} (miss OK, hit OK)")
