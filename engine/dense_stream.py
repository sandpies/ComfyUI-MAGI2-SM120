"""Stream the mixed FP8 pack in layer order, using the expert drive's single read queue."""
from collections import defaultdict

from expert_files import Read
from expert_stream import read_apart, room_for


class DenseStream:
    def __init__(self, path, entries, make_slot):
        self.entries = entries
        if any(v["offset"] < 0 or v["nbytes"] <= 0 for v in entries.values()):
            raise ValueError("Invalid offset or size in the FP8 index")
        self.reads = {k: Read(path, v["offset"], v["nbytes"], 0) for k, v in entries.items()}
        self.layers = defaultdict(list)
        for k in entries:
            layer = int(k.split(".")[2]) if k.startswith("block.layers.") else -1
            self.layers[layer].append(k)
        # CPU copies into the DMA bounce buffer finish before the layer advances.
        # Only the bounce buffer needs pinning. Reserve for a later change of VRAM budget.
        size = max(room_for(self.reads[k] for k in keys) for keys in self.layers.values())
        self.slots = [make_slot(size, pin=False) for _ in range(2)]
        self.reserved = 2 * size + room_for(self.reads[k] for k in self.layers[-1])
        self.pending = None
        self.current = {}

    def _load(self, keys, slot):
        spans = read_apart((self.reads[k] for k in keys), slot, 0)
        return {k: slot.raw_t[start:start + n].view(self.entries[k]["type"]).view(self.entries[k]["shape"])
                for k, (start, _, n) in zip(keys, spans)}

    def cache(self, key, device):
        return self._load([key], self.slots[0])[key].to(device, non_blocking=False)

    def configure(self, cached):
        self.plan = {i: [k for k in keys if k not in cached] for i, keys in self.layers.items()}
        self.adapters = {k: v.clone() for k, v in self._load(self.plan[-1], self.slots[0]).items()}

    def start(self, reader):
        self.reader = reader
        self.pending = reader.submit(self._load, self.plan[0], self.slots[0])

    def advance(self, layer):
        self.current = self.pending.result()
        self.pending = None
        following = layer + 1
        if following in self.plan:
            self.pending = self.reader.submit(self._load, self.plan[following], self.slots[following % 2])

    def get(self, key):
        return self.current[key] if key in self.current else self.adapters[key]

    def settle(self):
        # A cancelled step or a first-block cache hit can leave the next layer in flight.
        if self.pending is not None:
            future, self.pending = self.pending, None
            if not future.cancel():
                future.result()

    def close(self):
        self.settle()
        self.current.clear()
        self.adapters = {}
        for slot in self.slots:
            slot.close()
        self.slots.clear()
