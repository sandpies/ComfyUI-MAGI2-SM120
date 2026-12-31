"""Linux side of magi2_winio: the same three names. Reads past the page cache (O_DIRECT), several pieces at a time; where a file system does not offer that, ordinary reads whose pages are given back at once."""
from __future__ import annotations

import ctypes
import errno
import mmap
import os
from concurrent.futures import ThreadPoolExecutor

PAGE = 4096
_libc = ctypes.CDLL(None, use_errno=True)
_libc.pread64.restype, _libc.pread64.argtypes = ctypes.c_ssize_t, [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_pool = None


def query_sector_size(path: str) -> int:
    return PAGE


class AlignedHostBuffer:
    """Memory that starts on a page, as O_DIRECT and cudaHostRegister want it."""

    def __init__(self, nbytes: int):
        self.size = (nbytes + PAGE - 1) // PAGE * PAGE
        self._map = mmap.mmap(-1, self.size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self._map))

    def close(self):
        if getattr(self, "ptr", 0):
            self.ptr = 0
            self._map.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # Python is shutting down: Linux takes the memory back itself
            pass


def _piece(fd: int, at: int, ask: int, to: int, need: int) -> None:
    got = 0
    while got < need:
        n = _libc.pread64(fd, to + got, ask - got, at + got)
        if n < 0 and ctypes.get_errno() == errno.EINTR:
            continue
        if n < 0:
            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
        if n == 0:
            raise IOError(f"the file ends at {at + got}, {need - got} bytes too early")
        got += n


def _read(path: str, flags: int, offset: int, length: int, dst: int, chunk: int, qd: int) -> None:
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(16, "magi2-read")
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | flags)
    whole, waiting = (length + PAGE - 1) // PAGE * PAGE, []
    try:
        for i in range(0, length, chunk):
            if len(waiting) >= qd:
                waiting.pop(0).result()
            waiting.append(_pool.submit(_piece, fd, offset + i, min(chunk, whole - i), dst + i, min(chunk, length - i)))
        while waiting:
            waiting.pop(0).result()
        if not flags:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    finally:
        for w in waiting:  # after an error: nobody may still write into the memory or use the file
            w.exception()
        os.close(fd)


def read_unbuffered_overlapped(path: str, file_offset: int, payload_bytes: int, dst_ptr: int, chunk_bytes: int = 8 << 20, qd: int = 8, align: int = PAGE) -> int:
    """Reads payload_bytes from file_offset to dst_ptr, or raises. The room at dst_ptr must go on to the end of the last page."""
    if file_offset % PAGE or dst_ptr % PAGE or chunk_bytes % PAGE:
        raise ValueError(f"not on a page: offset {file_offset}, memory {dst_ptr}, pieces of {chunk_bytes}")
    if file_offset + payload_bytes > os.path.getsize(path):
        raise IOError(f"{path} is too short: {os.path.getsize(path)} bytes, {file_offset + payload_bytes} needed. Please download it again.")
    try:
        _read(path, os.O_DIRECT, file_offset, payload_bytes, dst_ptr, chunk_bytes, qd)
    except OSError as e:
        if e.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
            raise
        _read(path, 0, file_offset, payload_bytes, dst_ptr, chunk_bytes, qd)  # no direct reads on this file system
    return payload_bytes


def read_many(pieces: list, chunk_bytes: int = 8 << 20, qd: int = 32) -> None:
    """[(path, offset, length, memory)], offsets and memory on a page. Several at a time, over all files."""
    waiting = []
    with ThreadPoolExecutor(min(qd, max(1, len(pieces))), "magi2-many") as pool:
        for path, offset, length, to in pieces:
            waiting.append(pool.submit(read_unbuffered_overlapped, path, offset, length, to, chunk_bytes, 2))
    for w in waiting:
        w.result()


def _number(path: str) -> int | None:
    try:
        with open(path) as f:
            return int(f.read())
    except (OSError, ValueError):  # not there, or "max"
        return None


def free_ram() -> int:
    """What programs can still take without swapping. In a container also not more than its own limit."""
    with open("/proc/meminfo") as f:
        free = next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable"))
    for limit, stat, names in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.stat", ("anon", "shmem", "unevictable")),
                               ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.stat", ("total_rss", "total_shmem", "total_unevictable"))):
        cap = _number(limit)
        if cap is not None:
            with open(stat) as f:
                free = min(free, cap - sum(int(line.split()[1]) for line in f if line.split()[0] in names))
    return max(0, free)


def total_ram() -> int:
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemTotal"))


def cuda_runtime() -> str:
    """The libcudart PyTorch has loaded, else the one that came with it."""
    import glob

    import torch

    with open("/proc/self/maps") as f:
        loaded = [line.split()[-1] for line in f if "libcudart" in line]
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    near = os.path.join(os.path.dirname(torch.__file__), "..", "nvidia")
    found = loaded + glob.glob(lib + "/libcudart*.so*") + glob.glob(near + "/**/libcudart.so*", recursive=True)
    return found[0] if found else "libcudart.so"
