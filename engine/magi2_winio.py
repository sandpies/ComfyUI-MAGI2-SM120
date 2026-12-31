"""Windows native unbuffered async NVMe reader + strict EOF/length validator.

Uses stdlib `ctypes` against kernel32 (zero MSVC build step required):
  - `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` (bypasses OS page cache).
  - Distinct `OVERLAPPED` + manual-reset event per in-flight slot (`QD=1..32`).
  - Queries volume sector size and enforces aligned offset/size/buffer.
  - Strictly validates cumulative payload bytes read vs expected length so
    premature EOF or truncated files raise `IOError` instead of silently passing.

Also includes `--selftest-dir <path>` to verify sustained unbuffered GB/s
against a temporary aligned file (auto-deleted unless `--keep` is set).
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import os
import sys
import time

GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
FILE_SHARE_READ = 0x00000001
CREATE_ALWAYS = 2
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_OVERLAPPED = 0x40000000
FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
ERROR_IO_PENDING = 997
ERROR_HANDLE_EOF = 38
WAIT_OBJECT_0 = 0
INFINITE = 0xFFFFFFFF
MEM_COMMIT = 0x1000
MEM_RESERVE = 0x2000
MEM_RELEASE = 0x8000
PAGE_READWRITE = 0x04


class _OVERLAPPED_OFFSET(ctypes.Structure):
    _fields_ = [("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD)]


class _OVERLAPPED_UNION(ctypes.Union):
    _fields_ = [("s", _OVERLAPPED_OFFSET), ("Pointer", ctypes.c_void_p)]


class OVERLAPPED(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("u", _OVERLAPPED_UNION),
        ("hEvent", wintypes.HANDLE),
    ]


def _k32():
    if sys.platform != "win32":
        raise RuntimeError("magi2_winio requires Windows (win32)")
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    k.CreateFileW.restype = wintypes.HANDLE
    k.ReadFile.argtypes = [
        wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(OVERLAPPED),
    ]
    k.ReadFile.restype = wintypes.BOOL
    k.GetOverlappedResult.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(OVERLAPPED),
        ctypes.POINTER(wintypes.DWORD), wintypes.BOOL,
    ]
    k.GetOverlappedResult.restype = wintypes.BOOL
    k.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    k.CreateEventW.restype = wintypes.HANDLE
    k.ResetEvent.argtypes = [wintypes.HANDLE]
    k.ResetEvent.restype = wintypes.BOOL
    k.WaitForMultipleObjects.argtypes = [wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE), wintypes.BOOL, wintypes.DWORD]
    k.WaitForMultipleObjects.restype = wintypes.DWORD
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL
    k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    k.VirtualAlloc.restype = ctypes.c_void_p
    k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    k.VirtualFree.restype = wintypes.BOOL
    k.GetDiskFreeSpaceW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
    ]
    k.GetDiskFreeSpaceW.restype = wintypes.BOOL
    k.GetFileSizeEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_int64)]
    k.GetFileSizeEx.restype = wintypes.BOOL
    return k


def query_sector_size(path: str) -> int:
    k = _k32()
    root = os.path.splitdrive(os.path.abspath(path))[0] + "\\"
    spc, bps, fc, tc = wintypes.DWORD(), wintypes.DWORD(), wintypes.DWORD(), wintypes.DWORD()
    if not k.GetDiskFreeSpaceW(root, ctypes.byref(spc), ctypes.byref(bps), ctypes.byref(fc), ctypes.byref(tc)):
        return 4096
    return max(4096, int(bps.value))


class AlignedHostBuffer:
    """Page-aligned VirtualAlloc buffer suitable for FILE_FLAG_NO_BUFFERING & cudaHostRegister."""

    def __init__(self, nbytes: int):
        self._k = _k32()
        self.size = ((nbytes + 4095) // 4096) * 4096
        ptr = self._k.VirtualAlloc(None, self.size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        if not ptr:
            raise MemoryError(f"VirtualAlloc({self.size}) failed: err={ctypes.get_last_error()}")
        self.ptr = int(ptr)

    def close(self):
        if getattr(self, "ptr", 0):
            self._k.VirtualFree(ctypes.c_void_p(self.ptr), 0, MEM_RELEASE)
            self.ptr = 0

    def __del__(self):
        try:
            self.close()
        except Exception:  # Python is shutting down: Windows takes the memory back itself
            pass


def read_unbuffered_overlapped(
    path: str,
    file_offset: int,
    payload_bytes: int,
    dst_ptr: int,
    chunk_bytes: int = 8 * 1024 * 1024,
    qd: int = 16,
    align: int = 4096,
) -> int:
    """Read `payload_bytes` from `path` at `file_offset` into `dst_ptr` using async IOCP/OVERLAPPED.

    Validates exact file size & cumulative bytes transferred; raises `IOError` on short read/EOF.
    """
    if file_offset % align != 0 or dst_ptr % align != 0 or chunk_bytes % align != 0:
        raise ValueError(f"Alignment violation (align={align}): off={file_offset} ptr={dst_ptr} chunk={chunk_bytes}")
    k = _k32()
    h = k.CreateFileW(
        path, GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN, None,
    )
    if h == INVALID_HANDLE_VALUE:
        raise IOError(f"CreateFileW failed for {path}: err={ctypes.get_last_error()}")
    ov_list = []
    ev_list = []
    try:
        fsize = ctypes.c_int64()
        if not k.GetFileSizeEx(h, ctypes.byref(fsize)):
            raise IOError(f"GetFileSizeEx failed for {path}: err={ctypes.get_last_error()}")
        if file_offset + payload_bytes > fsize.value:
            raise IOError(
                f"Truncated file {path}: need {file_offset + payload_bytes} B, file has {fsize.value} B"
            )
        read_total_aligned = ((payload_bytes + align - 1) // align) * align
        n_chunks = (read_total_aligned + chunk_bytes - 1) // chunk_bytes
        slots = min(qd, n_chunks)
        for _ in range(slots):
            ov = OVERLAPPED()
            ev = k.CreateEventW(None, True, False, None)
            if not ev:
                raise IOError("CreateEventW failed")
            ov.hEvent = ev
            ov_list.append(ov)
            ev_list.append(ev)

        active: dict[int, tuple[int, int, int]] = {}  # slot -> (chunk_off, req_bytes, expected_min_bytes)
        next_off = 0
        completed_bytes = 0
        eof_seen = False

        def _submit(slot_i: int) -> bool:
            nonlocal next_off
            if next_off >= read_total_aligned:
                return False
            req = min(chunk_bytes, read_total_aligned - next_off)
            exp_min = min(req, max(0, payload_bytes - next_off))
            ov = ov_list[slot_i]
            k.ResetEvent(ov.hEvent)
            ov.Internal = 0
            ov.InternalHigh = 0
            abs_off = file_offset + next_off
            ov.u.s.Offset = abs_off & 0xFFFFFFFF
            ov.u.s.OffsetHigh = (abs_off >> 32) & 0xFFFFFFFF
            nread = wintypes.DWORD(0)
            ok = k.ReadFile(h, ctypes.c_void_p(dst_ptr + next_off), req, ctypes.byref(nread), ctypes.byref(ov))
            if not ok:
                err = ctypes.get_last_error()
                if err != ERROR_IO_PENDING:
                    raise IOError(f"ReadFile failed at off={abs_off}: err={err}")
            active[slot_i] = (next_off, req, exp_min)
            next_off += req
            return True

        for si in range(slots):
            _submit(si)

        while active:
            live_slots = list(active.keys())
            arr = (wintypes.HANDLE * len(live_slots))(*[ev_list[si] for si in live_slots])
            idx = k.WaitForMultipleObjects(len(live_slots), arr, False, INFINITE)
            if idx < WAIT_OBJECT_0 or idx >= WAIT_OBJECT_0 + len(live_slots):
                raise IOError(f"WaitForMultipleObjects failed: rc={idx} err={ctypes.get_last_error()}")
            si = live_slots[idx - WAIT_OBJECT_0]
            c_off, req, exp_min = active.pop(si)
            nbytes = wintypes.DWORD(0)
            if not k.GetOverlappedResult(h, ctypes.byref(ov_list[si]), ctypes.byref(nbytes), True):
                err = ctypes.get_last_error()
                if err == ERROR_HANDLE_EOF and nbytes.value >= exp_min:
                    eof_seen = True
                else:
                    raise IOError(f"GetOverlappedResult failed at off={file_offset + c_off}: err={err} got={nbytes.value}")
            if nbytes.value < exp_min:
                raise IOError(
                    f"Short read on {path} at off={file_offset + c_off}: got {nbytes.value} B, need >= {exp_min} B"
                )
            completed_bytes += min(nbytes.value, exp_min)
            if not eof_seen:
                _submit(si)

        if completed_bytes != payload_bytes:
            raise IOError(f"Payload mismatch on {path}: read {completed_bytes} B, expected {payload_bytes} B")
        return completed_bytes
    finally:
        for ev in ev_list:
            k.CloseHandle(ev)
        k.CloseHandle(h)


def read_many(pieces: list, chunk_bytes: int = 8 * 1024 * 1024, qd: int = 32) -> None:
    """[(path, offset, length, memory)], offsets and memory on a page: up to ``qd`` of them are under way at a time, over all files.
    The room at ``memory`` goes on to the end of the last page. Raises when a file ends too early."""
    k, files, slots, todo = _k32(), {}, [], []
    for path, offset, length, to in pieces:
        if offset % 4096 or to % 4096:
            raise ValueError(f"not on a page: offset {offset}, memory {to}")
        todo += [(path, offset + i, min(chunk_bytes, length - i), to + i) for i in range(0, length, chunk_bytes)]
    todo.reverse()
    active = {}
    try:
        for path in {p[0] for p in pieces}:
            h = k.CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, None)
            if h == INVALID_HANDLE_VALUE:
                raise IOError(f"CreateFileW failed for {path}: err={ctypes.get_last_error()}")
            files[path] = h
        for _ in range(min(qd, 64, len(todo))):
            event = k.CreateEventW(None, True, False, None)
            if not event:
                raise IOError("CreateEventW failed")
            slots.append((OVERLAPPED(), event))

        def submit(i: int) -> None:
            path, offset, need, to = todo.pop()
            ov, event = slots[i]
            k.ResetEvent(event)
            ov.Internal, ov.InternalHigh, ov.hEvent = 0, 0, event
            ov.u.s.Offset, ov.u.s.OffsetHigh = offset & 0xFFFFFFFF, offset >> 32
            if not k.ReadFile(files[path], ctypes.c_void_p(to), (need + 4095) // 4096 * 4096, None, ctypes.byref(ov)):
                err = ctypes.get_last_error()
                if err != ERROR_IO_PENDING:
                    raise IOError(f"ReadFile failed for {path} at {offset}: err={err}")
            active[i] = path, offset, need

        for i in range(len(slots)):
            submit(i)
        got = wintypes.DWORD(0)
        while active:
            live = list(active)
            hit = k.WaitForMultipleObjects(len(live), (wintypes.HANDLE * len(live))(*[slots[i][1] for i in live]), False, INFINITE)
            if not WAIT_OBJECT_0 <= hit < WAIT_OBJECT_0 + len(live):
                raise IOError(f"WaitForMultipleObjects failed: rc={hit} err={ctypes.get_last_error()}")
            i = live[hit - WAIT_OBJECT_0]
            path, offset, need = active.pop(i)
            ok = k.GetOverlappedResult(files[path], ctypes.byref(slots[i][0]), ctypes.byref(got), True)
            if got.value < need:
                raise IOError(f"{path} at {offset}: {got.value} of {need} bytes, err={0 if ok else ctypes.get_last_error()}. Please download it again.")
            if todo:
                submit(i)
    finally:
        for i in active:  # after an error: no read may still write into the memory
            k.GetOverlappedResult(files[active[i][0]], ctypes.byref(slots[i][0]), ctypes.byref(wintypes.DWORD(0)), True)
        for _, event in slots:
            k.CloseHandle(event)
        for h in files.values():
            k.CloseHandle(h)


def _selftest(target_dir: str, size_gib: float, qd: int, chunk_mb: int, keep: bool):
    align = query_sector_size(target_dir)
    nbytes = int(size_gib * 1024**3)
    nbytes = (nbytes // align) * align
    path = os.path.join(target_dir, "_magi2_winio_probe.bin")
    print(f"[winio] sector={align} B | file={path} ({nbytes/1024**3:.2f} GiB) | QD={qd} chunk={chunk_mb} MiB", flush=True)
    buf = AlignedHostBuffer(nbytes)
    try:
        chunk_sz = 16 * 1024 * 1024
        if not os.path.exists(path) or os.path.getsize(path) != nbytes:
            tw0 = time.perf_counter()
            with open(path, "wb") as f:
                off = 0
                ci = 0
                while off < nbytes:
                    w = min(chunk_sz, nbytes - off)
                    # Offset-varying byte per 4 KiB page so offset/OVERLAPPED bugs fail loudly.
                    pat = bytearray(w)
                    for po in range(0, w, 4096):
                        val = ((ci * 37) + (po // 4096) * 13 + 7) & 0xFF
                        end = min(w, po + 4096)
                        pat[po:end] = bytes([val]) * (end - po)
                    f.write(pat)
                    off += w
                    ci += 1
                f.flush()
                os.fsync(f.fileno())
            print(f"[winio] Created offset-varied probe file in {time.perf_counter()-tw0:.1f}s", flush=True)

        t0 = time.perf_counter()
        got = read_unbuffered_overlapped(path, 0, nbytes, buf.ptr, chunk_bytes=chunk_mb * 1024 * 1024, qd=qd, align=align)
        dt = time.perf_counter() - t0
        gbps = (got / 1e9) / max(dt, 1e-6)
        raw = (ctypes.c_uint8 * nbytes).from_address(buf.ptr)
        for ci in range((nbytes + chunk_sz - 1) // chunk_sz):
            base = ci * chunk_sz
            lim = min(nbytes, base + chunk_sz)
            for po in range(0, lim - base, 4096):
                exp = ((ci * 37) + (po // 4096) * 13 + 7) & 0xFF
                if raw[base + po] != exp or raw[min(lim - 1, base + po + 4095)] != exp:
                    raise AssertionError(f"Offset pattern mismatch at off={base+po}: got={raw[base+po]} exp={exp}")
        print(f"[winio] PASS read {got/1e9:.2f} GB in {dt:.3f}s -> {gbps:.2f} GB/s (unbuffered OVERLAPPED + offset-varied verified)", flush=True)

        # Negative test: truncated request must raise IOError
        try:
            read_unbuffered_overlapped(path, 0, nbytes + align, buf.ptr, chunk_bytes=chunk_mb * 1024 * 1024, qd=qd, align=align)
            raise AssertionError("Expected IOError on truncated length check!")
        except IOError:
            print("[winio] PASS negative EOF/truncation check rejected short file", flush=True)
    finally:
        buf.close()
        if (not keep) and os.path.exists(path):
            os.remove(path)


if sys.platform != "win32":
    from magi2_linuxio import AlignedHostBuffer, query_sector_size, read_many, read_unbuffered_overlapped  # noqa: F811


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest-dir", required=True)
    ap.add_argument("--size-gib", type=float, default=1.0)
    ap.add_argument("--qd", type=int, default=16)
    ap.add_argument("--chunk-mb", type=int, default=8)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    _selftest(args.selftest_dir, args.size_gib, args.qd, args.chunk_mb, args.keep)
