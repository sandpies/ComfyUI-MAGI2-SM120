"""What the expert weights look like on disk, one class per format. No GPU work here: which bytes to read, where they go in
a unit's block of memory, and who the weights are (for the saved films). A unit is what is read and used in one go."""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from typing import NamedTuple

LAYERS = range(2, 38)
HEADS, EXPERTS, WIDTH, INNER = 16, 256, 512, 2048


class Read(NamedTuple):
    path: str
    offset: int
    length: int
    at: int  # its place in the unit's block


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


class Nvfp4Files:
    """The NVFP4 shards by RBA: a layer is 8 parts of 864 MiB, two heads each."""

    codec, profile, units, heads_per_unit = "nvfp4", "NVFP4", 8, 2
    SHAPES = ((512, 4096, 256), (512, 131072), (512, 512, 1024), (512, 65536))  # gate|up, their scales, down, its scales
    SIZES = tuple(a * b * (c[0] if c else 1) for a, b, *c in SHAPES)
    unit_bytes = sum(SIZES)

    def __init__(self, meta, layers=LAYERS):
        self.meta, self.layers = meta, tuple(layers)  # meta(layer) -> path, start of the data, (offset, length) of every field

    def reads(self, layer: int, unit: int) -> list[Read]:
        path, start, fields = self.meta(layer)
        out, at = [], 0
        for (offset, length), size in zip(fields[4 * unit : 4 * unit + 4], self.SIZES):
            if length != size:
                raise ValueError(f"Unexpected expert field size {length} in {path}")
            out.append(Read(path, start + offset, length, at))
            at += length
        return out

    def heads(self, layer: int, unit: int, block) -> list[tuple[int, tuple]]:
        fields, at = [], 0
        for shape, size in zip(self.SHAPES, self.SIZES):
            fields.append(block[at : at + size].view(shape))
            at += size
        return [(2 * unit + i, tuple(f[i * EXPERTS : (i + 1) * EXPERTS] for f in fields)) for i in range(2)]

    def layer_bytes(self, layer: int) -> int:
        return self.units * self.unit_bytes

    def identity(self) -> dict:
        prints = []
        for layer in self.layers:
            path, start, _ = self.meta(layer)
            with open(path, "rb") as f:
                prints.append([layer, os.path.getsize(path), hashlib.sha256(f.read(start)).hexdigest()[:16]])
        return {"checkpoint": _digest(prints), "profile": self.profile, "codec": self.codec}


MAGIC, HEAD = b"MMQG\x01\x00\x00\x00", 4096
V1, V2 = "mmqgpu_v1", "mmqgpu_v2_lossless_scales"
PROFILES = ("333_G64", "433_G64", "444_G32", "444_G16")
_PLANES = ("gu_hi1b", "gu_ref1", "gu_ref2", "dn_hi1b", "dn_ref1")
_NAMES = (re.compile(r"(?:^|[_-])L(\d+)[_-]H(\d+)(?:[_.-]|$)", re.I), re.compile(r"(?:^|[_-])layer[_-]?(\d+)[_-]head[_-]?(\d+)(?:[_.-]|$)", re.I))
_BYTES = {"uint8": 1, "int8": 1, "bool": 1, "float8_e4m3fn": 1, "float16": 2, "int32": 4, "float32": 4}


def _wanted(h: dict) -> dict[str, tuple[str, list[int]]]:
    """Every field the decoder uses: name -> (type, shape). Written out here so a changed file is refused, not misread."""
    e, d, i, g = h["num_experts"], h["d_model"], h["inter_dim"], h["gs"]
    planes = {k: max(1, int(h["active_planes"][k])) for k in _PLANES}  # an empty plane is stored as one row of zeros
    bit = i * d // 8
    want = {
        "gu_base_2b": ("uint8", [e, 4 * bit]), "dn_base_2b": ("uint8", [e, 2 * bit]),
        "gu_base_hi1b": ("uint8", [planes["gu_hi1b"], bit]), "gu_ref1": ("uint8", [planes["gu_ref1"], bit]), "gu_ref2": ("uint8", [planes["gu_ref2"], bit]),
        "dn_base_hi1b": ("uint8", [planes["dn_hi1b"], bit]), "dn_ref1": ("uint8", [planes["dn_ref1"], bit]),
        "gu_hi1b_idx": ("int32", [e, 2]), "gu_ref1_idx": ("int32", [e, 2]), "gu_ref2_idx": ("int32", [e, 2]),
        "dn_hi1b_idx": ("int32", [e]), "dn_ref1_idx": ("int32", [e]),
        "gu_s_ch": ("float16", [e, 2 * i]), "dn_s_ch": ("float16", [e, d]), "gu_lut": ("float32", [e, 2, 32]),
    }  # fmt: skip
    if h["schema"] == V1:
        want |= {"gu_s_rel": ("float8_e4m3fn", [e, 2 * i, d // g]), "dn_s_rel": ("float8_e4m3fn", [e, d, i // g])}
    else:
        want |= {"gu_s_nib": ("uint8", [e, 2 * i * (d // g) // 2]), "dn_s_nib": ("uint8", [e, d * (i // g) // 2]),
                 "gu_s_raw_idx": ("int32", [e]), "dn_s_raw_idx": ("int32", [e])}  # fmt: skip
    return want


def read_header(path: str) -> dict:
    """The header of one .mmqgpu head, checked against the file: geometry, field sizes, borders and length."""

    def wrong(why: str):
        return ValueError(f"{os.path.basename(path)}: {why}")

    with open(path, "rb") as f:
        raw = f.read(HEAD)
    if len(raw) < HEAD or raw[:8] != MAGIC:
        raise wrong("not a .mmqgpu file")
    n = struct.unpack("<I", raw[8:12])[0]
    try:
        h = json.loads(raw[12 : 12 + n]) if n <= HEAD - 12 else None
        if h["schema"] not in (V1, V2):
            raise wrong(f"unknown version {h['schema']}")
        if (h["num_experts"], h["d_model"], h["inter_dim"]) != (EXPERTS, WIDTH, INNER) or h["gs"] not in (16, 32, 64, 128, 256):
            raise wrong(f"unexpected size: {h['num_experts']} experts, {h['d_model']} x {h['inter_dim']}, groups of {h['gs']}")
        want, layout, size = _wanted(h), h["layout"], int(h["payload_bytes"])
        for name, (kind, shape) in want.items():
            if layout[name][2:] != [shape, kind]:
                raise wrong(f"{name} is {layout[name][2:]}, expected {[shape, kind]}")
        end = 0
        for name, (offset, length, shape, kind) in sorted(layout.items(), key=lambda kv: kv[1][0]):
            count = _BYTES[kind]
            for k in shape:
                count *= k
            if offset < end or offset % 4 or length != count or offset + length > size:
                raise wrong(f"{name} does not fit where the header puts it")
            end = offset + length
    except (KeyError, TypeError, IndexError, json.JSONDecodeError) as e:
        raise wrong(f"damaged header ({type(e).__name__}: {e})") from None
    if os.path.getsize(path) != HEAD + size:
        raise wrong(f"{os.path.getsize(path)} bytes, expected {HEAD + size}: the file is not complete")
    h["header_print"] = hashlib.sha256(raw).hexdigest()[:16]
    return h


def profile_of(h: dict) -> str:
    """Read from what is stored, not from the file name: bits of gate, up and down, then the scale group."""
    e, a = h["num_experts"], h["active_planes"]
    gate_up = [a[k] / e for k in ("gu_hi1b", "gu_ref1", "gu_ref2")]
    down = [a[k] / e for k in ("dn_hi1b", "dn_ref1")]
    if any(v not in (0, 1, 2) for v in gate_up) or any(v not in (0, 1) for v in down):
        return f"mixed_G{h['gs']}"
    # one of the two halves (gate, up) may have a plane more; the index tables say which, by custom it is the gate
    gate, up = 2 + sum(v >= 1 for v in gate_up), 2 + sum(v == 2 for v in gate_up)
    return f"{gate}{up}{2 + int(sum(down))}_G{h['gs']}"


class MmqFiles:
    """MAGI-MQ, .mmqgpu: one file per head, 16 units a layer. Files may be spread over several folders and drives."""

    codec, units, heads_per_unit = "mmqgpu", HEADS, 1

    def __init__(self, folders: list[str], layers=LAYERS, only: str | None = None):
        self.layers, found, twice = tuple(layers), {}, []
        for folder in folders:
            for top, _, names in os.walk(folder):
                for name in sorted(n for n in names if n.lower().endswith(".mmqgpu")):
                    m = next((m for m in (p.search(name) for p in _NAMES) if m), None)
                    if m is None or int(m[1]) not in self.layers or int(m[2]) >= HEADS:
                        continue
                    path, key = os.path.join(top, name), (int(m[1]), int(m[2]))
                    if only and profile_of(read_header(path)) != only:
                        continue
                    if key in found:
                        twice.append(f"{name} and {os.path.basename(found[key])}")
                    found.setdefault(key, path)
        if twice:
            raise ValueError(f"Two files for the same head ({len(twice)} times), for example {twice[0]}. Keep one quant per folder.")
        lost = [(layer, h) for layer in self.layers for h in range(HEADS) if (layer, h) not in found]
        if lost:
            raise FileNotFoundError(f"{len(lost)} of {len(self.layers) * HEADS} MAGI-MQ files are missing, the first is layer {lost[0][0]}, head {lost[0][1]}.")
        self.paths = found
        self.head = {k: read_header(p) for k, p in found.items()}
        kinds = sorted({profile_of(h) for h in self.head.values()})
        self.profile = kinds[0] if len(kinds) == 1 else "+".join(kinds)
        self.schema = "+".join(sorted({h["schema"] for h in self.head.values()}))
        self.unit_bytes = max(h["payload_bytes"] for h in self.head.values())

    def reads(self, layer: int, unit: int) -> list[Read]:
        return [Read(self.paths[layer, unit], HEAD, self.head[layer, unit]["payload_bytes"], 0)]

    def heads(self, layer: int, unit: int, block) -> list[tuple[int, tuple]]:
        return [(unit, (self.head[layer, unit], block))]

    def layer_bytes(self, layer: int) -> int:
        return sum(self.head[layer, h]["payload_bytes"] for h in range(HEADS))

    def identity(self) -> dict:
        # The header has no checksum of the weights, so size and time of the file stand in for it.
        prints = [[*k, os.path.getsize(p), os.stat(p).st_mtime_ns, self.head[k]["header_print"]] for k, p in sorted(self.paths.items())]
        return {"checkpoint": _digest(prints), "profile": self.profile, "codec": self.schema}
