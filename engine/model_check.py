"""Is the model where the loader looks? One plain answer per part, and what to do when something is missing."""
from __future__ import annotations

import json
import os

LAYERS = range(2, 38)
SSDS = ("auto", "1 SSD", "2 SSDs")


def clean(path: str) -> str:
    """A pasted folder: quotes off ("Copy as path"), and base/ or a file inside it still means the model folder."""
    path = str(path or "").strip().strip("\"'").strip()
    if not path:
        return ""
    path = os.path.normpath(os.path.expandvars(os.path.expanduser(path)))
    if path.lower().endswith(".safetensors"):
        path = os.path.dirname(path)
    if os.path.basename(path).lower() == "base":
        path = os.path.dirname(path)
    return path


def drive_list(first: str, second: str, drives: str = "") -> list[str]:
    own = [d.strip().strip("\"'").strip() for d in str(drives or "").split(";")]
    own = [os.path.normpath(d) for d in own if d]
    if own:
        return own
    bases = [os.path.join(first, "base")]
    if second and os.path.normcase(second) != os.path.normcase(first) and os.path.isdir(os.path.join(second, "base")):
        bases.append(os.path.join(second, "base"))
    return bases


FOLDERS = {"original": "text_encoder", "FP8": "text_encoder_fp8", "4-bit": "text_encoder_4bit"}  # in the model folder, best first


def files_missing(folder: str) -> int:
    """How many weight files are not there. -1: there is no text encoder in this folder."""
    try:
        with open(os.path.join(folder, "model.safetensors.index.json"), encoding="utf-8") as f:
            names = set(json.load(f)["weight_map"].values())
        return sum(not os.path.isfile(os.path.join(folder, n)) for n in names)
    except (OSError, ValueError, KeyError):
        pass
    alone = os.path.isdir(folder) and any(f.endswith(".safetensors") and not f.startswith("model.safetensors-") for f in os.listdir(folder))
    return 0 if alone and os.path.isfile(os.path.join(folder, "config.json")) else -1


def folder_of(root: str, choice: str = "auto") -> str:
    """The text encoder that was picked, or the best one that is there."""
    if choice in FOLDERS:
        return os.path.join(root, FOLDERS[choice])
    return next((p for p in (os.path.join(root, f) for f in FOLDERS.values()) if files_missing(p) == 0), os.path.join(root, FOLDERS["original"]))


def packed_missing(folder: str) -> list[int]:
    folders = [folder]
    if os.path.isfile(note := os.path.join(folder, "paired.json")):  # mini: every expert twice, the good copy in a folder of its own
        with open(note, encoding="utf-8") as f:
            folders.append(os.path.normpath(os.path.join(folder, json.load(f)["good"])))
    return [n for n in LAYERS if not all(os.path.isfile(os.path.join(d, f"experts_L{n:02d}.safetensors")) for d in folders)]


def check(first: str, second: str = "", drives: str = "", ssds: str = "auto", other: str = "", experts: str = "") -> dict:
    """{"folder", "second", "ok", "parts": [{"name", "state": ok | missing | optional, "text"}], "error", "hint"}
    experts: a folder with other expert weights. The 36 NVFP4 files are not needed then, and model-00001 only until the FP8 pack is made."""
    has = lambda *p: os.path.isfile(os.path.join(first, *p))
    parts: list[dict] = []

    def add(name, state, text):
        parts.append({"name": name, "state": state, "text": text})

    bases = drive_list(first, second, drives)
    shard = lambda b, n: os.path.isfile(os.path.join(b, f"model-{n:05d}-of-00037.safetensors"))
    layers = [[b for b in bases if shard(b, n)] for n in LAYERS]
    fp8 = has("base", "non_exp_fp8.bin") and has("base", "non_exp_fp8.json")
    main = has("base", "model-00001-of-00037.safetensors")
    found = sum(bool(x) for x in layers) + main
    where = f", on {len(bases)} SSDs" if len(bases) > 1 else ", on 1 SSD"
    hint = ""
    if experts:
        add("Video model", "ok" if main or fp8 else "missing", "found" if main or fp8 else "model-00001 or the FP8 pack is needed")
        packed = os.path.isfile(os.path.join(experts, "experts_L02.safetensors")) or os.path.basename(os.path.dirname(experts)) == "experts"
        gone = len(packed_missing(experts)) if packed else 0
        text = f"{len(LAYERS) - gone} of {len(LAYERS)} files" if packed else "MAGI-MQ"
        add("Experts", "missing" if gone else "ok", f"{os.path.basename(experts)}, {text}")
    else:
        add("Video model", "ok" if found == 37 else "missing", f"{found} of 37 files{where}")
    if not experts and not str(drives or "").strip():
        if ssds == "2 SSDs" and len(bases) == 1:
            typed = second and os.path.normcase(second) != os.path.normcase(first)
            add("Second SSD", "missing", f"no base folder in {second}" if typed else "pick its folder in the list, or choose 1 SSD")
        elif found < 37 and ssds == "1 SSD":
            both = drive_list(first, other)
            if len(both) > 1 and all(any(shard(b, n) for b in both) for n in LAYERS):
                hint = f"The other files are in {other}: choose 2 SSDs"
    here = [name for name, folder in FOLDERS.items() if files_missing(os.path.join(first, folder)) == 0]
    left = files_missing(os.path.join(first, "text_encoder"))
    add("Text encoder", "ok" if here else "missing", f"found: {', '.join(here)}. In use on auto: {here[0]}. Pick another one in text_encoder on the prompt node." if len(here) > 1 else f"found: {here[0]}" if here else "not found" if left < 0 else f"{left} files missing")
    picture = has("vae", "Wan2.2_VAE.pth") and has("turbo_vae", "config.json") and has("turbo_vae", "model.safetensors")
    add("Picture decoders", "ok" if picture else "missing", "found" if picture else "not found")
    sound = has("ear_vae", "pretrained_weight", "ear_vae_44k.pyt") and has("base", "audio_latent_stats.safetensors")
    add("Sound decoder", "ok" if sound else "missing", "found" if sound else "not found")
    add("FP8 pack", "ok" if fp8 else "optional", "found, saves 12 GB of RAM" if fp8 else "not made yet (run the setup)")
    error = ""
    gone = [p["name"].lower() for p in parts if p["state"] == "missing"]
    if not os.path.isdir(first):
        error = f"The model folder does not exist: {first}"
    elif gone:
        error = f"Not complete in {first}: {', '.join(gone)}" + (f". {hint}" if hint else "")
    return {"folder": os.path.normpath(first), "second": os.path.normpath(second) if len(bases) > 1 and not str(drives or "").strip() else "", "ok": not error, "parts": parts, "error": error, "hint": hint}
