"""Reference board: what the user dropped on the node -> the model's reference groups and prompt text."""
from __future__ import annotations

import json
import os
import re

LIMITS = {"image": 50, "video": 10, "audio": 10}
NAMES = {"image": "pictures", "video": "videos", "audio": "sounds"}
# Megapixels a picture, or a frame of a video, goes in with. 0 = full, the most MAGI-2 was made for: 1 for a picture, 0.46 (896 x 512) for a video.
SIZES = {"image": [0, 0.75, 0.5, 0.25], "video": [0, 0.3, 0.2, 0.1]}
# What each role writes after "ref_N is". The first role of a kind is the plain one.
ROLES = {
    "image": {
        "Reference": "a reference image.",
        "Character": "the character reference. Preserve facial identity, hairstyle, outfit, and natural skin texture.",
        "Outfit": "the outfit reference. Preserve its cut, colours and materials.",
        "Place": "the location reference. Preserve its layout, materials and light.",
        "Prop": "the prop reference. Preserve its shape, colour and markings.",
        "Style": "the style reference. Take only its colour, light and texture.",
        "Pose": "the pose reference. Follow only its body position.",
    },
    "video": {
        "Reference": "a reference video.",
        "Motion": "the motion reference. Follow its movement and timing.",
        "Camera": "the camera reference. Follow its camera movement and framing.",
        "Character": "the character reference. Preserve facial identity, hairstyle, outfit, and way of moving.",
        "Place": "the location reference. Preserve its layout, materials and light.",
    },
    "audio": {
        "Reference": "a reference sound.",
        "Voice": "the voice reference. Match its tone, accent and pace.",
        "Music": "the music reference. Match its mood and tempo.",
        "Ambience": "the ambience reference. Match its background sound.",
    },
}
_HEADING = re.compile(r"^[ \t]*REFERENCES?[ \t]*:?[ \t]*$", re.M)


def parse_board(value) -> list[dict]:
    items = json.loads(value) if isinstance(value, str) and value.strip() else (value or [])
    if not isinstance(items, list):
        raise ValueError("the reference board must be a list")
    out = []
    for n, it in enumerate(items, 1):
        if not isinstance(it, dict) or it.get("kind") not in LIMITS or not it.get("file"):
            raise ValueError(f"ref_{n} on the board is not a picture, video or sound")
        roles = ROLES[it["kind"]]
        out.append({
            "file": str(it["file"]), "kind": it["kind"],
            "role": it.get("role") if it.get("role") in roles else next(iter(roles)),
            "note": " ".join(str(it.get("note") or "").split()), "sound": it.get("sound", True) is not False,
            "size": it.get("size") if it.get("size") in SIZES.get(it["kind"], ()) else 0,
        })
    for kind, limit in LIMITS.items():
        count = sum(r["kind"] == kind for r in out)
        if count > limit:
            raise ValueError(f"MAGI-2 takes at most {limit} {NAMES[kind]}, the board has {count}")
    return out


def compose(prompt: str, refs: list[dict]) -> str:
    """The prompt with one line per reference. A slot the prompt already introduces ("ref_1 is ...") keeps the
    user's own words; a JSON caption is left alone."""
    if not refs or prompt.lstrip().startswith("{"):
        return prompt
    lines = []
    for n, r in enumerate(refs, 1):
        if re.search(rf"\bref_{n} (?:is|are)\b", prompt):
            continue
        note = r["note"]
        if note and note[-1] not in ".!?":
            note += "."
        lines.append(f"ref_{n} is {ROLES[r['kind']][r['role']]}" + (f" {note}" if note else ""))
    if not lines:
        return prompt
    block = "\n".join(lines)
    head = _HEADING.search(prompt)
    if head:
        return f"{prompt[:head.end()]}\n\n{block}\n{prompt[head.end():].lstrip(chr(10))}"
    return f"REFERENCE\n\n{block}\n\n{prompt.lstrip()}"


def wrong_mentions(prompt: str, count: int) -> list[str]:
    """Slots the prompt calls that are not on the board."""
    found = re.findall(r"\bref_(\d+|\?)", prompt)
    return sorted({f"ref_{x}" for x in found if x == "?" or not 1 <= int(x) <= count})


def resolve(name: str, root: str) -> str:
    root = os.path.realpath(root)
    path = os.path.realpath(os.path.join(root, name))
    if os.path.splitdrive(path)[0].lower() != os.path.splitdrive(root)[0].lower() or os.path.commonpath([path, root]) != root:
        raise ValueError(f"{name} is outside ComfyUI's input folder")
    return path


def to_groups(refs: list[dict], root: str) -> list[dict]:
    groups = []
    for n, r in enumerate(refs, 1):
        path = resolve(r["file"], root)
        if not os.path.isfile(path):
            raise ValueError(f"ref_{n} is missing from ComfyUI's input folder: {r['file']}")
        group = {f"{r['kind']}_path": path}
        if r["kind"] == "video" and r["sound"]:
            group["audio_path"] = path  # parse_groups drops it again when the video is silent
        groups.append(group)
    return groups


def sizes(refs: list[dict]) -> dict[str, list]:
    """The chosen sizes of the pictures and of the videos, each in the order of the board."""
    return {kind: [r["size"] for r in refs if r["kind"] == kind] for kind in SIZES}


def slot_layout(groups: list[dict]) -> list[str]:
    """Which kind sits in which slot: part of the cache key, since ref_N depends on it."""
    return ["+".join(k[:-5] for k in ("image_path", "video_path", "audio_path") if k in g) for g in groups]
