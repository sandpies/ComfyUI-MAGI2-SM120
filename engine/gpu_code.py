"""Runs our own GPU kernels from the compiled files in engine/compiled, so nobody needs triton installed.
They are stored as portable code (PTX for sm_80): the driver finishes them for the card in the PC, any card from the RTX 30 series on.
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
    from triton.language.extra import libdevice
else:
    triton = tl = libdevice = None

_TYPES = {torch.bfloat16: "bf2", torch.float32: "fp4", torch.int32: "i4", torch.int64: "i8", torch.uint8: "u1", torch.int8: "i1", torch.float8_e4m3fn: "f1"}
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


def need_card(device=None) -> None:
    """The oldest cards these kernels work on: RTX 30 series."""
    if torch.cuda.get_device_capability(device) < (8, 0):
        raise RuntimeError(f"{torch.cuda.get_device_name(device)} is too old for MAGI-2: it needs an RTX 30 series card or newer.")


def _load(module, code: bytes, file: str) -> None:
    rc = _cuda().cuModuleLoadData(ctypes.byref(module), code)
    if rc and file.endswith(".ptx"):
        need_card()
        if rc in (218, 222):  # INVALID_PTX, UNSUPPORTED_PTX_VERSION
            raise RuntimeError(f"The graphics driver cannot finish {file} (CUDA error {rc}). Please update the NVIDIA driver.")
    _check(rc, f"loading {file}")


def _more_shared(function, size: int) -> None:
    if size > 48 * 1024:  # 8 = CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        _check(_cuda().cuFuncSetAttribute(function, 8, size), "asking for more shared memory")


def allow_shared(kernel, size: int) -> None:
    """For a kernel PyTorch compiled. PyTorch 2.8 has no way to ask for more than 48 KB, so we ask the driver ourselves."""
    if hasattr(kernel, "set_shared_memory_config"):
        kernel.set_shared_memory_config(size)
    else:
        _more_shared(kernel.func, size)


def source_print(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).replace("\r\n", "\n").encode()).hexdigest()[:16]


def describe(args, options: dict) -> tuple[str, list[bool]]:
    """What must match exactly, and which arguments are a multiple of 16 (a promise some compiled versions rely on)."""
    kinds = ["none" if a is None else _TYPES[a.dtype] if isinstance(a, torch.Tensor) else "int" for a in args]
    even = [(a.data_ptr() if isinstance(a, torch.Tensor) else int(a)) % 16 == 0 for a in args if a is not None]
    return json.dumps([kinds, {k: options[k] for k in sorted(options)}]), even


class Program:
    """One compiled kernel whose arguments we lay out ourselves, as one block of bytes."""

    def __init__(self, file: str, shared: int, threads: int):
        with open(os.path.join(FOLDER, file), "rb") as f:
            self.code = f.read()
        self.file, self.shared, self.threads = file, shared, threads
        self.module, self.function = ctypes.c_void_p(), ctypes.c_void_p()

    def _load(self) -> None:
        cu, count = _cuda(), ctypes.c_uint()
        _check(cu.cuModuleLoadData(ctypes.byref(self.module), self.code), f"loading {self.file}")
        _check(cu.cuModuleGetFunctionCount(ctypes.byref(count), self.module), "counting kernels")
        found = (ctypes.c_void_p * count.value)()
        _check(cu.cuModuleEnumerateFunctions(found, count, self.module), "listing kernels")
        if count.value != 1:
            raise RuntimeError(f"{self.file} holds {count.value} kernels, expected 1")
        function = ctypes.c_void_p(found[0])
        _more_shared(function, self.shared)
        self.function = function

    def launch(self, grid, block: bytes) -> None:
        if not self.function:
            self._load()
        data, size = ctypes.create_string_buffer(block, len(block)), ctypes.c_size_t(len(block))
        extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(data), 2, ctypes.addressof(size), 0)
        stream = torch.cuda.current_stream().cuda_stream
        _check(_cuda().cuLaunchKernel(self.function, *grid, self.threads, 1, 1, self.shared, stream, None, extra), f"starting {self.file}")


def texture(address: int, kind: int, dims, strides, box, swizzle: int) -> bytes:
    """A tensor map, made by the driver. kind: 0 bytes, 1 uint16, 9 bfloat16, 13 packed 4-bit; swizzle: 0, 2 (64 B), 3 (128 B)."""
    n = len(dims)
    room = ctypes.create_string_buffer(192)
    at = (ctypes.addressof(room) + 63) // 64 * 64
    _check(
        _cuda().cuTensorMapEncodeTiled(
            ctypes.c_void_p(at), kind, n, ctypes.c_void_p(address), (ctypes.c_uint64 * n)(*dims),
            (ctypes.c_uint64 * (n - 1))(*strides), (ctypes.c_uint * n)(*box, *[1] * (n - len(box))),
            (ctypes.c_uint * n)(*[1] * n), 0, swizzle, 2, 0,
        ),
        "describing a tensor",
    )
    return ctypes.string_at(at, 128)


class _Version:
    def __init__(self, entry: dict):
        self.needs, self.warps, self.shared, self.sizes = entry["needs"], entry["warps"], entry["shared"], entry["sizes"]
        with open(os.path.join(FOLDER, entry["file"]), "rb") as f:
            self.code = f.read() + b"\0"  # the driver takes PTX as text with a zero at the end
        self.file, self.name = entry["file"], entry["name"]
        self.module, self.function = ctypes.c_void_p(), ctypes.c_void_p()

    def _load(self) -> None:
        _load(self.module, self.code, self.file)
        function = ctypes.c_void_p()
        _check(_cuda().cuModuleGetFunction(ctypes.byref(function), self.module, self.name.encode()), f"finding {self.name}")
        _more_shared(function, self.shared)
        self.function = function

    def launch(self, grid, args) -> None:
        if not self.function:  # only now: finishing one takes the driver a moment, and a run needs only some of them
            self._load()
        # triton adds two scratch pointers at the end; ours use none
        values = [a.data_ptr() if isinstance(a, torch.Tensor) else int(a) for a in args if a is not None] + [0, 0]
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
