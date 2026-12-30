"""Runs our own GPU kernels from the compiled files in engine/compiled, so nobody needs triton installed.
The source stays next to its caller, under @gpu_code.jit. After an edit there: python dev/build_kernels.py (needs triton).
MAGI2_TRITON=1 compiles from source instead."""
from __future__ import annotations

import ctypes
import hashlib
import inspect
import json
import os
import sys

import torch

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compiled")
FROM_SOURCE = os.environ.get("MAGI2_TRITON", "") == "1"
if FROM_SOURCE:
    import triton
    import triton.language as tl
else:
    triton = tl = None

_TYPES = {torch.bfloat16: "bf2", torch.float32: "fp4", torch.int32: "i4", torch.int64: "i8", torch.uint8: "u1"}
_CUDA = None
_INDEX: dict | None = None


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _cuda():
    global _CUDA
    if _CUDA is None:
        _CUDA = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        _CUDA.cuLaunchKernel.argtypes = [ctypes.c_void_p, *[ctypes.c_uint] * 7, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    return _CUDA


def _check(code: int, what: str) -> None:
    if code:
        raise RuntimeError(f"CUDA error {code} while {what}")


def source_print(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).replace("\r\n", "\n").encode()).hexdigest()[:16]


def describe(args, options: dict) -> tuple[str, list[bool]]:
    """What must match exactly, and which arguments are a multiple of 16 (a promise some compiled versions rely on)."""
    kinds = [_TYPES[a.dtype] if isinstance(a, torch.Tensor) else "int" for a in args]
    even = [(a.data_ptr() if isinstance(a, torch.Tensor) else int(a)) % 16 == 0 for a in args]
    return json.dumps([kinds, {k: options[k] for k in sorted(options)}]), even


class _Version:
    def __init__(self, entry: dict):
        self.needs, self.warps, self.shared, self.sizes = entry["needs"], entry["warps"], entry["shared"], entry["sizes"]
        with open(os.path.join(FOLDER, entry["file"]), "rb") as f:
            self.code = f.read()
        self.module, self.function = ctypes.c_void_p(), ctypes.c_void_p()
        _check(_cuda().cuModuleLoadData(ctypes.byref(self.module), self.code), f"loading {entry['file']}")
        _check(_cuda().cuModuleGetFunction(ctypes.byref(self.function), self.module, entry["name"].encode()), f"finding {entry['name']}")

    def launch(self, grid, args) -> None:
        # triton adds two scratch pointers at the end; ours use none
        values = [a.data_ptr() if isinstance(a, torch.Tensor) else int(a) for a in args] + [0, 0]
        cells = []
        for value, size in zip(values, self.sizes, strict=True):
            if size == 4 and not -(2**31) <= value < 2**31:
                raise ValueError(f"{value} is too large for this kernel")
            cells.append((ctypes.c_uint64 if size == 8 else ctypes.c_int32)(value))
        pointers = (ctypes.c_void_p * len(cells))(*[ctypes.addressof(c) for c in cells])
        x, y, z = (*grid, 1, 1)[:3]
        stream = torch.cuda.current_stream().cuda_stream
        _check(_cuda().cuLaunchKernel(self.function, x, y, z, 32 * self.warps, 1, 1, self.shared, stream, pointers, None), "starting a kernel")


class _Kernel:
    def __init__(self, fn):
        self.fn, self.name, self.versions = fn, fn.__name__, {}

    def _find(self, args, options) -> _Version:
        global _INDEX
        if _INDEX is None:
            with open(os.path.join(FOLDER, "index.json"), encoding="utf-8") as f:
                _INDEX = json.load(f)
        exact, even = describe(args, options)
        known = self.versions.get(exact)
        if known is None:
            mine = _INDEX.get(self.name, {"source": "", "versions": []})
            if mine["source"] != source_print(self.fn):
                raise RuntimeError(f"{self.name} was changed after it was compiled. Run dev/build_kernels.py")
            known = [_Version(v) for v in mine["versions"] if v["exact"] == exact]
            known.sort(key=lambda v: -sum(v.needs))  # the most specialised one first
            self.versions[exact] = known
        for version in known:
            if all(have or not need for have, need in zip(even, version.needs)):
                return version
        raise RuntimeError(f"No compiled version of {self.name} for {exact}, aligned {even}")

    def __getitem__(self, grid):
        return lambda *args, **options: self._find(args, options).launch(grid, args) if min(grid) > 0 else None


def jit(fn):
    return triton.jit(fn) if FROM_SOURCE else _Kernel(fn)
