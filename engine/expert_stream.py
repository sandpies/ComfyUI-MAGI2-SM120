"""Experts from the SSD to the card, for every format: Windows overlapped reads into pinned memory, several units ahead,
two blocks on the card that take turns, and units that stay in RAM or on the card when there is room.

    stream.start()                       once per step, as soon as it is clear that the step is computed
    for unit, block in stream.layer(5):  use the block; the next one is on its way meanwhile"""
from __future__ import annotations

import ctypes
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import magi2_winio as wio
import torch

PAGE, CHUNK, DEPTH = 4096, 8 * 1024 * 1024, 8  # DEPTH reads of CHUNK are open at a time
MANY, SMALL = 64, 1024 * 1024  # and so many of SMALL when a unit lies in many places
GIB = 1024**3
KEEP_RAM_FREE = 6 * GIB  # below this Windows starts paging
AUTO = -1.0  # keep as many experts in memory as the film and the PC leave room for
AUTO_RAM_FREE = 12 * GIB  # pinned memory cannot be paged out, and decoding a film still needs some GiB afterwards
AUTO_CARD_FREE = 4 * GIB  # Windows takes about 3 GiB of its promise back once the card fills up
AUTO_CARD_SHARE = 8  # and at least one part in 8 stays free: on a 96 GB card 10 GiB were lost between the blocks


def free_ram() -> int:
    if sys.platform != "win32":
        import magi2_linuxio

        return magi2_linuxio.free_ram()

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *[(n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]]

    s = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.free


def room_for(reads) -> int:
    """Unbuffered reads start and end on a page, so every read gets its own whole pages."""
    return sum((r.offset % PAGE + r.length + PAGE - 1) // PAGE * PAGE for r in reads)


def read_unit(reads, slot, start: int) -> list[tuple[int, int, int]]:
    """Reads a unit into the slot at ``start``. Returns (place in the slot, place in the block, length)."""
    if len(reads) > 8:  # only PairedFiles: whole pages, already in the order of the block. Many reads at a time, one copy
        wio.read_many([(r.path, r.offset, r.length, slot.buf.ptr + start + r.at) for r in reads], SMALL, MANY)
        return [(start, 0, max(r.at + r.length for r in reads))]
    return read_apart(reads, slot, start)


def read_apart(reads, slot, start: int) -> list[tuple[int, int, int]]:
    """One place in the slot for every read, in their order, however many there are."""
    out = []
    for r in reads:
        skip = r.offset % PAGE
        wio.read_unbuffered_overlapped(r.path, r.offset - skip, skip + r.length, slot.buf.ptr + start, chunk_bytes=CHUNK, qd=DEPTH)
        out.append((start + skip, r.at, r.length))
        start += (skip + r.length + PAGE - 1) // PAGE * PAGE
    return out


def spread(units: list, sizes: dict, budget: int) -> list:
    """As many units as fit, spaced evenly over the step: then the drive gains time everywhere, not only at one end."""
    if budget <= 0 or not units:
        return []
    n = min(len(units), int(budget // max(sizes[u] for u in units)))
    return [units[int((i + 0.5) * len(units) / n)] for i in range(n)] if n else []


def units_ahead(files, drives: int, free: int | None = None) -> int:
    """8 units ahead evens out a stalling drive. A PC with little free RAM gets by with fewer; 2 is the least that streams."""
    unit = max(room_for(files.reads(layer, u)) for layer in files.layers for u in range(files.units))
    free = free_ram() if free is None else free
    return max(2, min(8, int((free - KEEP_RAM_FREE) // (unit * drives))))


class MemoryPlan:
    """Budget dense storage, DMA, expert read-ahead and optional resident units together."""
    def __init__(self, bounce_mib):
        self.available = free_ram() - (max(0, bounce_mib) << 20)
        self.stream_dense = False

    def use_slab(self, payload):
        # Leave space for the experts' read queue even on an otherwise empty 32 GB PC.
        self.stream_dense = self.available < payload + KEEP_RAM_FREE + 2 * GIB
        return not self.stream_dense

    def reserve(self, dense_bytes):
        self.available -= dense_bytes

    def ahead(self, files, drives):
        if not self.stream_dense:
            return units_ahead(files, drives)
        return units_ahead(files, drives, self.available)

    @staticmethod
    def dense_card(requested, spare):
        return min(int(requested * GIB), spare)

    @staticmethod
    def expert_card(requested, spare):
        # The caller subtracts only the dense tensors that actually fit.
        if requested < 0:
            return (spare or 0) - max(AUTO_CARD_FREE, (spare or 0) // AUTO_CARD_SHARE)
        return int(requested * GIB) if spare is None else min(int(requested * GIB), spare)

    def cache_bytes(self, requested, queue_bytes):
        free = free_ram()
        if self.stream_dense:
            # VirtualAlloc pages may not have been touched yet.
            free = min(free, self.available - queue_bytes)
        return free - AUTO_RAM_FREE if requested < 0 else min(int(requested * GIB), free - KEEP_RAM_FREE)


class ExpertStream:
    def __init__(self, files, drive_of, drives: int, make_slot, device="cuda", ahead: int = 8, ram_gib: float = 0.0, vram_gib: float = 0.0, plan=None):
        self.plan = plan or MemoryPlan(0)
        self.files, self.drive_of, self.device, self.make_slot = files, drive_of, device, make_slot
        self.ahead = max(2, int(ahead))
        self.ram_gib, self.vram_gib = float(ram_gib), float(vram_gib)
        self.region = max(room_for(files.reads(layer, u)) for layer in files.layers for u in range(files.units))
        self.slots = [make_slot(self.ahead * self.region) for _ in range(drives)]
        self.readers = [ThreadPoolExecutor(max_workers=1) for _ in range(drives)]
        self.blocks = [torch.empty(files.unit_bytes, dtype=torch.uint8, device=device) for _ in range(2)]
        self.copies = torch.cuda.Stream(device=device)
        self.used = [torch.cuda.Event(), torch.cuda.Event()]  # the last use of a block
        for ev in self.used:
            ev.record(torch.cuda.current_stream(device))
        self.in_ram: dict = {}
        self.on_card: dict = {}
        self.most_on_card = 1 << 62  # bytes; less after the card ran out of memory once
        self.filled = False
        self._reset()

    def _reset(self) -> None:
        self.coming, self.queue, self.place, self.turn = {}, [], {}, 0
        self.waited, self.bytes_read, self.part_times = 0.0, 0, [[] for _ in self.slots]

    # ------------------------------------------------------------------ units that stay
    def fill(self, spare_vram: int | None = None) -> None:
        """Reads the units that stay in memory, once. Never more than fits: RAM keeps 6 GiB free, the card what the caller spares.
        Automatic takes what is left of both, with more room to spare; without a word from the caller, nothing on the card."""
        if self.filled or self.files.codec == "paired":  # there every step reads something else
            return
        self.filled = True
        units = [(layer, u) for layer in self.files.layers for u in range(self.files.units) if (layer, u) not in self.in_ram]
        sizes = {u: max(r.at + r.length for r in self.files.reads(*u)) for u in units}  # fields may lie apart in the block
        vram = min(self.plan.expert_card(self.vram_gib, spare_vram), self.most_on_card)
        for u in spread(units, sizes, vram):
            slot = self.slots[self.drive_of(*u)]
            block = torch.empty(sizes[u], dtype=torch.uint8, device=self.device)
            for frm, at, n in read_unit(self.files.reads(*u), slot, 0):
                block[at : at + n].copy_(slot.raw_t[frm : frm + n])
            self.on_card[u] = block
        if not self.in_ram:
            rest = [u for u in units if u not in self.on_card]
            ram = self.plan.cache_bytes(self.ram_gib, len(self.slots) * self.ahead * self.region)
            for u in spread(rest, {u: room_for(self.files.reads(*u)) for u in rest}, ram):
                slot = self.make_slot(room_for(self.files.reads(*u)))
                self.in_ram[u] = (slot, read_unit(self.files.reads(*u), slot, 0))
        if self.on_card or self.in_ram:
            kept = sum(sum(r.length for r in self.files.reads(*u)) for u in (*self.on_card, *self.in_ram))
            print(f"[experts] {len(self.on_card)} units stay on the card, {len(self.in_ram)} in RAM, of {len(self.files.layers) * self.files.units}: {kept / GIB:.1f} GiB less to read in every step", flush=True)

    # ------------------------------------------------------------------ one step
    def start(self) -> None:
        """Lines up every read of the step and starts the first ones on each drive."""
        self._reset()
        self.queue = [[] for _ in self.slots]
        for layer in self.files.layers:
            for u in range(self.files.units):
                if (layer, u) not in self.on_card and (layer, u) not in self.in_ram:
                    q = self.queue[self.drive_of(layer, u)]
                    self.place[layer, u] = (self.drive_of(layer, u), len(q))
                    q.append((layer, u))
        for d, q in enumerate(self.queue):
            for i in range(min(self.ahead, len(q))):
                self._read(d, i, None)

    def _read(self, d: int, i: int, after) -> None:
        def work(unit):
            if after is not None:
                after.synchronize()  # the previous unit in this region has left for the card
            t = time.perf_counter()
            got = read_unit(self.files.reads(*unit), self.slots[d], (i % self.ahead) * self.region)
            self.part_times[d].append((time.perf_counter() - t, sum(n for *_, n in got)))
            return got

        self.coming[self.queue[d][i]] = self.readers[d].submit(work, self.queue[d][i])

    def _send(self, unit):
        """Brings a unit into the block whose turn it is. Returns the block, its number and what to wait for."""
        if unit in self.on_card:
            return self.on_card[unit], None, None
        b, self.turn = self.turn, self.turn ^ 1
        if unit in self.in_ram:
            slot, spans = self.in_ram[unit]
        else:
            d, i = self.place[unit]
            slot, t = self.slots[d], time.perf_counter()
            spans = self.coming.pop(unit).result()
            self.waited += time.perf_counter() - t
            self.bytes_read += sum(n for *_, n in spans)
        with torch.cuda.stream(self.copies):
            self.copies.wait_event(self.used[b])
            for frm, at, n in spans:
                self.blocks[b][at : at + n].copy_(slot.raw_t[frm : frm + n], non_blocking=True)
            there = torch.cuda.Event()  # a new one each time: a late reader must never see a newer recording
            there.record(self.copies)
        if unit not in self.in_ram and i + self.ahead < len(self.queue[d]):
            self._read(d, i + self.ahead, there)
        return self.blocks[b], b, there

    def _is_here(self, unit) -> bool:
        return unit in self.in_ram or unit in self.on_card or self.coming[unit].done()

    def layer(self, layer: int):
        """The units of a layer in order. The next one goes to the card's other block while the caller works on this one."""
        now, n = torch.cuda.current_stream(self.device), self.files.units
        following = None
        for u in range(n):
            block, b, there = following or self._send((layer, u))
            following = self._send((layer, u + 1)) if u + 1 < n and self._is_here((layer, u + 1)) else None
            if there is not None:
                now.wait_event(there)
            yield u, block
            if b is not None:
                self.used[b].record(now)

    def forget_times(self) -> None:
        self.waited, self.part_times = 0.0, [[] for _ in self.slots]

    # ------------------------------------------------------------------ end
    def settle(self) -> None:
        """After a step that broke off: every read and copy under way ends before a buffer is used again."""
        for r in self.readers:
            r.submit(lambda: None).result()  # one worker per drive: this runs after everything already queued
        self.copies.synchronize()
        self.coming.clear()

    def keep_fewer(self) -> bool:
        """After the card ran out of memory: from now on half as much stays there. False when nothing was kept."""
        kept = sum(block.numel() for block in self.on_card.values())
        self.most_on_card = kept // 2
        self.forget()
        return kept > 0

    def forget(self) -> None:
        """Gives the card its room back (another film size, or decoding). The next fill reads those units again."""
        self.on_card.clear()
        self.filled = False

    def close(self) -> None:
        for r in self.readers:
            r.shutdown(wait=True)
        self.copies.synchronize()
        for slot in [*self.slots, *(s for s, _ in self.in_ram.values())]:
            slot.close()
        self.slots, self.blocks = [], []
        self.in_ram.clear(), self.on_card.clear(), self.coming.clear()
