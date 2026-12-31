"""What the expert weights look like on disk, one class per format. No GPU work here: which bytes to read, where they go in
a unit's block of memory, and who the weights are (for the saved films). A unit is what is read and used in one go."""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from typing import NamedTuple

import numpy as np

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


class PackedFiles:
    """Our own packed experts: one safetensors file per layer (experts_L02.safetensors), read a head at a time.
    Values lie in even steps, frequent ones in short codes, 1024 values to a block, one 8-bit scale per 64."""

    codec, units = "packed", HEADS
    FORMAT = "even steps, 1024 values a block, one 8-bit log scale per 64, canonical codes up to 12 bits"
    BY_USE = "even steps by use, 1024 values a block, one 8-bit log scale per 64, canonical codes up to 12 bits for each kind of expert"  # more bits for the experts that do more
    ROWS = {"gate_up": (2 * INNER, WIDTH), "down": (WIDTH, INNER)}
    KINDS = {"words": "U32", "lengths": "U16", "scale": "U8", "scale_range": "F32", "code": "U8"}

    def __init__(self, folder: str, layers=LAYERS):
        self.layers, self.paths, self.head, steps = tuple(layers), {}, {}, set()
        self.codes = {}  # the code lengths of each head, read once here: asking the card for them made the PC wait in every head
        for layer in self.layers:
            path = os.path.join(folder, f"experts_L{layer:02d}.safetensors")
            if not os.path.exists(path):
                raise FileNotFoundError(f"{os.path.basename(path)} is missing in {folder}")
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                raw = f.read(n)
                h = json.loads(raw)
                codes = {}
                for name, v in h.items():
                    if name.endswith(".code"):
                        f.seek(8 + n + v["data_offsets"][0])
                        codes[name] = f.read(v["data_offsets"][1] - v["data_offsets"][0])
            about = h.pop("__metadata__", {})
            if about.get("format") not in (self.FORMAT, self.BY_USE) or about.get("layer") != str(layer):
                raise ValueError(f"{os.path.basename(path)} is not a packed expert file of layer {layer}")
            if os.path.getsize(path) != 8 + n + max(v["data_offsets"][1] for v in h.values()):
                raise ValueError(f"{os.path.basename(path)} is not complete")
            steps.add(about["step"])
            self.paths[layer] = (path, hashlib.sha256(raw).hexdigest()[:16])
            for head in range(HEADS):
                self.head[layer, head] = self._places(h, head, 8 + n, path, about["format"] == self.BY_USE)
                self.codes[layer, head] = {name: codes[f"H{head:02d}.{name}.code"] for name in self.ROWS}
        if len(steps) > 1:
            raise ValueError(f"Expert files of different versions or sizes in {folder}. Run the setup again; it replaces the old ones.")
        self.profile = f"packed_{steps.pop()}".replace(" ", "_").replace(",", "")
        self.unit_bytes = max(size for _, _, size in self.head.values())

    def _places(self, h: dict, head: int, start: int, path: str, by_use: bool = False):
        """The reads of one head (neighbours in one go) and where each field lies in the block."""
        want = []
        for name, (rows, width) in self.ROWS.items():
            shapes = {"lengths": [EXPERTS * rows * width // 1024], "scale": [EXPERTS, rows, width // 64], "scale_range": [2], "code": [31]}
            if by_use:
                shapes |= {"code": [h[f"H{head:02d}.{name}.code"]["shape"][0], 31], "kind": [EXPERTS]}
            for part, kind in (self.KINDS | {"kind": "U8"} if by_use else self.KINDS).items():
                v = h[f"H{head:02d}.{name}.{part}"]
                if v["dtype"] != kind or v["shape"] != shapes.get(part, v["shape"]):
                    raise ValueError(f"{os.path.basename(path)}: H{head:02d}.{name}.{part} is {v['dtype']} {v['shape']}")
                want.append((*v["data_offsets"], f"{name}.{part}", v["dtype"], v["shape"]))
        reads, fields, at, last = [], {}, 0, None
        for a, b, name, kind, shape in sorted(want):
            if last != a:
                at = -(-at // 64) * 64
                reads.append([start + a, 0, at])
            fields[name] = (at, b - a, kind, shape)
            reads[-1][1] += b - a
            at, last = at + b - a, b
        return [Read(path, o, n, p) for o, n, p in reads], fields, at

    def reads(self, layer: int, unit: int) -> list[Read]:
        return self.head[layer, unit][0]

    def heads(self, layer: int, unit: int, block) -> list[tuple[int, tuple]]:
        return [(unit, (self.head[layer, unit][1], block, self.codes[layer, unit]))]

    def layer_bytes(self, layer: int) -> int:
        return sum(self.head[layer, h][2] for h in range(HEADS))

    def identity(self) -> dict:
        prints = [[k, os.path.getsize(p), os.stat(p).st_mtime_ns, d] for k, (p, d) in sorted(self.paths.items())]
        return {"checkpoint": _digest(prints), "profile": self.profile, "codec": self.codec}


class PairedFiles:
    """Every expert twice: a rough copy in this folder and a good copy in another one (paired.json says where, and how many are busy).
    A step reads the good copy of the experts that did the most in the step before, and the rough copy of all others. The first step
    of a film has no step before it: it reads the good copy of every expert.
    Reads are whole pages that lie in the block just as they come from the drive, so a unit goes to the card in one piece."""

    codec, units, NOTE = "paired", HEADS, "paired.json"
    ROUGH = "even steps, 1024 values a block, one 8-bit log scale per 64, canonical codes up to 12 bits for two values"
    PAGE, NEAR = 4096, 131072  # a gap up to NEAR is read along: cheaper than one more read
    PARTS = tuple((n, EXPERTS * r * w) for n, (r, w) in PackedFiles.ROWS.items())

    def __init__(self, folder: str, layers=LAYERS):
        with open(os.path.join(folder, self.NOTE), encoding="utf-8") as f:
            note = json.load(f)
        self.busy, self.layers = max(1, min(EXPERTS, int(note["busy"]))), tuple(layers)
        self.places, self.small, prints = {}, {}, []
        self.sources = (folder, os.path.normpath(os.path.join(folder, note["good"])))
        for good, where in enumerate(self.sources):
            for layer in self.layers:
                prints.append(self._open(layer, good, os.path.join(where, f"experts_L{layer:02d}.safetensors")))
        self.checkpoint, self.profile = _digest(prints), f"paired_{self.busy}"
        self.chosen, self.plans = None, {}
        self.unit_bytes = max(self._plan(layer, h, np.ones(EXPERTS, bool))[2] for layer in self.layers for h in range(HEADS)) + 64

    def _open(self, layer: int, good: int, path: str):
        """Where each expert's words, block lengths and scales start in the file. The few small fields stay in memory."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"{os.path.basename(path)} is missing in {os.path.dirname(path)}")
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            raw = f.read(n)
            h = json.loads(raw)
            about, start = h.pop("__metadata__", {}), 8 + n
            if about.get("format") != (PackedFiles.BY_USE if good else self.ROUGH) or about.get("layer") != str(layer):
                raise ValueError(f"{path} is not the {'good' if good else 'rough'} expert file of layer {layer}")
            if os.path.getsize(path) != start + max(v["data_offsets"][1] for v in h.values()):
                raise ValueError(f"{path} is not complete")

            def field(name, kind):
                a, b = h[name]["data_offsets"]
                f.seek(start + a)
                return np.frombuffer(f.read(b - a), kind)

            for head in range(HEADS):
                at, sizes, small = [], [], {}
                for name, count in self.PARTS:
                    key = f"H{head:02d}.{name}."
                    long = field(key + "lengths", "<u2").reshape(EXPERTS, -1).sum(1, dtype=np.int64) * 4
                    words, lengths, scale = (start + h[key + part]["data_offsets"][0] for part in ("words", "lengths", "scale"))
                    if words % 4 or lengths % 2 or long.sum() != h[key + "words"]["shape"][0] * 4 or h[key + "scale"]["shape"][0] != EXPERTS:
                        raise ValueError(f"{path}: {key}words does not fit its block lengths")
                    one, each = np.arange(EXPERTS, dtype=np.int64), count // EXPERTS
                    at += [words + long.cumsum() - long, lengths + one * (each // 512), scale + one * (each // 64)]
                    sizes += [long, np.full_like(long, each // 512), np.full_like(long, each // 64)]
                    low, step = field(key + "scale_range", "<f4").tolist()
                    small[name] = {"code": field(key + "code", "u1").reshape(-1, 31 if good else 225).tolist(), "range": (low, step),
                                   "kind": field(key + "kind", "u1") if good else np.zeros(EXPERTS, "u1")}  # fmt: skip
                self.places[layer, head, good] = path, np.stack(at), np.stack(sizes), os.path.getsize(path)
                self.small[layer, head, good] = small
        return [path, os.path.getsize(path), os.stat(path).st_mtime_ns, hashlib.sha256(raw).hexdigest()[:16]]

    # ------------------------------------------------------------------ one step
    def begin(self, chosen: dict | None) -> None:
        """chosen: which experts of a (layer, head) are busy. None: the first step, all good."""
        self.chosen, self.plans = chosen, {}

    def _plan(self, layer: int, head: int, busy) -> tuple:
        """The reads, and where in the block the fields of every expert start: [part * 3 + words, lengths, scale][expert]."""
        page, reads, at, places = self.PAGE, [], 0, np.zeros((2 * 3, EXPERTS), dtype=np.int64)
        for good in (0, 1):
            who = np.flatnonzero(busy if good else ~busy)
            if not who.size:
                continue
            path, starts, sizes, whole = self.places[layer, head, good]
            a, b = starts[:, who].ravel(), (starts + sizes)[:, who].ravel()
            order = np.argsort(a, kind="stable")
            first, last = a[order] // page * page, -(-b[order] // page) * page
            new = np.ones(first.size, bool)
            new[1:] = first[1:] > last[:-1] + self.NEAR
            run = np.cumsum(new) - 1
            begins = first[new]
            ends = last[np.append(np.flatnonzero(new)[1:] - 1, first.size - 1)]
            put = at + np.append(0, np.cumsum(ends - begins)[:-1])
            where = np.empty(a.size, dtype=np.int64)
            where[order] = a[order] - begins[run] + put[run]
            places[:, who] = where.reshape(6, -1)
            reads += [Read(path, o, min(e, whole) - o, p) for o, e, p in zip(begins.tolist(), ends.tolist(), put.tolist())]
            at += int((ends - begins).sum())
        return reads, places, at

    def plan(self, layer: int, head: int) -> tuple:
        got = self.plans.get((layer, head))
        if got is None:
            busy = np.ones(EXPERTS, bool) if self.chosen is None else self.chosen[layer, head]
            reads, places, size = self._plan(layer, head, busy)
            if size + 64 > self.unit_bytes:
                raise ValueError(f"layer {layer}, head {head} needs {size} bytes, there is room for {self.unit_bytes}")
            got = self.plans[layer, head] = reads, places, busy
        return got

    def reads(self, layer: int, unit: int) -> list[Read]:
        return self.plan(layer, unit)[0]

    def heads(self, layer: int, unit: int, block) -> list[tuple[int, tuple]]:
        _, places, busy = self.plan(layer, unit)
        return [(unit, (places, busy, self.small[layer, unit, 0], self.small[layer, unit, 1], block))]

    def layer_bytes(self, layer: int) -> int:
        """What the first step reads. Later ones read less, see [experts] in the log."""
        return sum(sum(r.length for r in self._plan(layer, h, np.ones(EXPERTS, bool))[0]) for h in range(HEADS))

    def identity(self) -> dict:
        return {"checkpoint": self.checkpoint, "profile": self.profile, "codec": self.codec}
