"""Films that do not fit on the card in one piece, such as 30 s at 720p.

The model carries four copies of the film through every layer: 48 KB a token, 31 GiB for 30 s at 1280x720 and 25 fps.
Here they lie in normal RAM, as far as the card has no room, and go through it in slices. A layer needs two rounds:
round A ends the layer before and prepares the attention, round B ends the attention and prepares the experts.
Only two things have to see the whole film at once. The attention does, one group of heads at a time, and the experts do,
because each is read once a step. Both work in the same block (16 KB a token): results replace what they were made from.
"""
from __future__ import annotations

import sys
import time

import torch
import torch.nn.functional as F

import any_attention
import flash_kernels
import fp8_dense
import triton_mhc
import triton_rope_gate
import win_vram

ROWS = 16384  # tokens in a slice
GIB = 1024**3
# Bytes a token: the four streams, everything of the ordinary way, and what a film in slices has on the card at once.
STREAMS, WHOLE, AT_ONCE = 48 * 1024, 96 * 1024, 28 * 1024


class Film:
    """The four streams in slices, and the blocks that hold something for every token."""

    def __init__(self, m, S: int, g):
        self.S, self.device, self.width = S, m.device, g.HIDDEN * g.NUM_STREAM
        self.cuts = [(a, min(S, a + ROWS)) for a in range(0, S, ROWS)]
        half = dict(dtype=torch.bfloat16, device=m.device)
        self.block = torch.empty(S, g.HQ * g.HD, **half)  # q, then the attention's result, then the experts' input and result
        self.k, self.v = torch.empty(2, S, g.HKV, g.HD, **half)
        self.gate = torch.empty(S, g.HQ, **half)
        self.post, self.res = torch.empty(S, 4, **half), torch.empty(S, 4, 4, **half)
        self.turn = [torch.empty(ROWS, self.width, **half) for _ in range(3)]
        self.into, self.back = torch.cuda.Stream(m.device), torch.cuda.Stream(m.device)
        size = ROWS * self.width * 2
        room = g.win_vram.read()
        free = torch.cuda.mem_get_info()[0]
        if room:
            free = min(free, room["budget"] - room["on_card"])
        # Still to come: the attention's copies of one group of heads (8 KB a token), a slice's own tensors, two layers' weights.
        here = max(0, int((free - 6 * GIB - S * 8 * 1024) // size))
        self.slots, self.at = [], []
        for i, (a, b) in enumerate(self.cuts):
            if i < here:
                self.at.append(torch.empty(b - a, self.width, **half))
                continue
            slot = g.PinnedWinSlot((b - a) * self.width * 2, pin=True)
            self.slots.append(slot)
            self.at.append(slot.raw_t[: (b - a) * self.width * 2].view(torch.bfloat16).view(b - a, self.width))
        pinned = sum(s.pinned for s in self.slots)
        print(f"[long film] {S} tokens in {len(self.cuts)} slices: {len(self.cuts) - len(self.slots)} on the card, {len(self.slots)} in RAM "
              f"({sum(s.buf.size for s in self.slots) / GIB:.1f} GiB, {pinned} of them pinned)", flush=True)
        self.written, self.empty = [None] * len(self.cuts), [None] * 3  # when a slice was last put away, when a turn was last free

    def slices(self, load: bool = True, store: bool = True):
        """Every slice on the card, one after the other: (first row, end, its streams). The next one arrives while the caller works."""
        now = torch.cuda.current_stream(self.device)
        there, empty = {}, self.empty

        def fetch(i):
            t = self.at[i]
            if t.is_cuda or i in there:
                return
            room = self.turn[i % 3][: t.shape[0]]
            with torch.cuda.stream(self.into):
                if empty[i % 3] is not None:
                    self.into.wait_event(empty[i % 3])
                if self.written[i] is not None:
                    self.into.wait_event(self.written[i])
                if load:
                    room.copy_(t, non_blocking=True)
                there[i] = (room, self.into.record_event())

        for i, (a, b) in enumerate(self.cuts):
            fetch(i)
            if i + 1 < len(self.cuts):
                fetch(i + 1)
            if self.at[i].is_cuda:
                yield a, b, self.at[i]
                continue
            room, ready = there.pop(i)
            now.wait_event(ready)
            yield a, b, room
            done = now.record_event()
            with torch.cuda.stream(self.back):
                self.back.wait_event(done)
                if store:
                    self.at[i].copy_(room, non_blocking=True)
                empty[i % 3] = self.back.record_event()
                if store:
                    self.written[i] = empty[i % 3]

    def close(self):
        torch.cuda.synchronize()
        self.at = []
        for slot in self.slots:
            slot.close()
        self.slots = []
        self.block = self.k = self.v = self.gate = self.post = self.res = None
        self.turn = []


def _card(device="cuda") -> int:
    win = win_vram.read()
    whole = torch.cuda.get_device_properties(device).total_memory
    return min(whole, win["budget"]) if win else whole


def needed(S: int) -> bool:
    """Whether the ordinary way, with everything on the card, has no room for this film."""
    return S * WHOLE > 0.8 * _card()


def in_ram(S: int) -> int:
    """Bytes of normal RAM to leave for the film before anything else settles there."""
    return S * STREAMS if needed(S) else 0


def too_big(S: int, ram: int) -> str:
    """What this film is short of on a PC with this much RAM, or nothing."""
    card = S * AT_ONCE + 6 * GIB
    if needed(S) and card > _card():
        return f"about {card / GIB:.0f} GB on the graphics card"
    if in_ram(S) + 14 * GIB > ram:
        return f"about {(in_ram(S) + 14 * GIB) / GIB:.0f} GB of RAM"
    return ""


def _attention(film, m, g, inv_perm, sinks, valid, keep_frac, tail_keep):
    """Like chunked_attn_sinks_sage, one group of heads after the other, the result in the place of q."""
    HD, S, blk = g.HD, film.S, 64
    nb = (valid + blk - 1) // blk
    full = nb * blk
    k_sel = g.blocks_to_see(nb, tail_keep, keep_frac)
    counts = None
    if full > valid:
        counts = torch.full((nb,), blk, device=m.device, dtype=torch.int32)
        counts[-1] = blk - (full - valid)
    tail_start = max(0, nb - tail_keep)
    q_all = film.block.view(S, g.HQ, HD)
    everyone = None
    if k_sel >= nb:
        everyone = torch.arange(nb, device=m.device, dtype=torch.int32).view(1, 1, 1, nb).expand(1, 8, nb, nb).contiguous()

    def in_order(t):
        out = torch.zeros(1, t.shape[1], full, HD, dtype=t.dtype, device=t.device)
        for h in range(t.shape[1]):
            out[0, h, :valid] = t[:, h].index_select(0, inv_perm)
        return out

    for group in range(g.HKV):
        own = q_all[:, group * 8 : (group + 1) * 8]
        q, k, v = in_order(own), in_order(film.k[:, group : group + 1]), in_order(film.v[:, group : group + 1])
        if everyone is not None:
            q2k = everyone
        else:
            qm = torch.cat([part.float().mean(dim=2) for part in q.view(8, nb, blk, HD).split(512, dim=1)], dim=1)
            km = k.view(nb, blk, HD).float().mean(dim=1)
            q2k = torch.empty(1, 8, nb, k_sel, dtype=torch.int32, device=m.device)
            for st in range(0, nb, 1024):  # the whole table would be 3.4 GiB in a film of 30 s
                ed = min(nb, st + 1024)
                near = torch.matmul(qm[:, st:ed], km.t())
                near[:, :, tail_start:] = 1e9
                near[:, torch.arange(ed - st, device=m.device), torch.arange(st, ed, device=m.device)] = 1e9
                q2k[0, :, st:ed] = near.topk(k_sel, dim=-1).indices.sort(dim=-1).values
                del near
            del qm, km
        q8, q_scale = g.quantize_sage_q_sm120(q)
        k8, v8, k_scale, v_scale, k_mean = g.quantize_sage_kv_sm120(k, v, return_k_mean=True, block_sizes=counts)
        k_corr = torch.cat([torch.einsum("bhsd,bkd->bhs", part.float(), k_mean.float()) for part in q[:, :, :valid].split(32768, dim=2)], dim=2) * (HD ** -0.5)
        del q, k
        if any_attention.wanted():
            got, lse = any_attention.attention(q8, k8, v, q_scale, k_scale, q2k, k_sel, counts)
        else:
            got, lse = flash_kernels.attention(q8, k8, v8, q_scale, k_scale, v_scale, q2k, k_sel, counts)
        del q8, k8, v8, v, q2k
        share = torch.sigmoid(lse[0, :, :valid].float() + k_corr[0] - sinks[group * 8 : (group + 1) * 8].float()[:, None])
        for st in range(0, valid, 32768):
            ed = min(valid, st + 32768)
            own.index_copy_(0, inv_perm[st:ed], (got[0, :, st:ed].float() * share[:, st:ed, None]).transpose(0, 1).to(own.dtype))
        del got, lse, k_corr, share


@torch.no_grad()
def step(m, x, text, coords, modality, time_features, valid):
    """One step of the model, the same sums as StreamingMagi2Win._step."""
    g = sys.modules[type(m).__module__]
    S, dev, ch, H = x.shape[0], m.device, m.chunk, g.HIDDEN
    assert valid == S, "padding is not expected here"
    t0 = time.perf_counter()
    if m._film is None or m._film.S != S:
        m.invalidate_vram_cache()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        m._film = Film(m, S, g)
    film, m._spare = m._film, 0
    if not m._vram_cache_built:
        m._populate_vram_cache()
    if m.dense:
        m.dense.start(m.dense_reader)
    m._ne_events, m._ne_bytes = [], 0
    if m.step_idx == 0 and m.first_step_keep is not None:
        keep_frac = m.first_step_keep
    else:
        keep_frac = 1.0 if m.step_idx < m.dense_first_n else m.keep_frac_late

    perm = torch.argsort(modality, stable=True)
    inv_perm = torch.argsort(perm)
    sizes = [int((modality == k).sum()) for k in (g.VIDEO, g.AUDIO, g.TEXT)]
    ends = [0, sizes[0], sizes[0] + sizes[1], S]
    vid_idx, aud_idx = torch.arange(sizes[0], device=dev), torch.arange(sizes[0], S, device=dev)
    v_gen = m.cur_v_gen if m.cur_v_gen > 0 else sizes[0]
    tail_keep = max(8, (valid - v_gen + 63) // 64 + 1)
    rope = m.rope_mod(coords)
    out = torch.zeros((S, 64), dtype=torch.float32, device=dev)

    weights, fetch_one = {}, type(m)._g

    def weight(name, dtype=None):  # a weight comes to the card once a layer, not once a slice
        if name not in weights:
            weights[name] = fetch_one(m, name)
        w = weights[name]
        if dtype is None or w.dtype == dtype:
            return w
        if (name, dtype) not in weights:
            weights[name, dtype] = w.to(dtype)
        return weights[name, dtype]

    def drop(*parts):
        for key in [k for k in weights if any(p in (k if isinstance(k, str) else k[0]) for p in parts)]:
            del weights[key]

    def kinds(st, ed):
        return [max(0, min(ed, b) - max(st, a)) for a, b in zip(ends, ends[1:])]

    def lora(name, a, b, mod=None):
        if m.lora_bank is not None:
            m.lora_bank.add_chunk(name, a, b, mod_idx=mod)

    def lin(name, a, mod=None, count=1):
        """One weight, or the one of a kind of token."""
        w, sc = weight(name), m.fp8_scales.get(name)
        if count > 1:
            w, sc = w.view(count, -1, w.shape[-1])[mod], (None if sc is None else sc[mod])
        return F.linear(a, w) if sc is None else fp8_dense.fp8_linear_chunked(a, w, sc, None, 1, ch)

    def begin(st, ed, s):
        """The film, the sound and the text as the model's own numbers."""
        s.zero_()
        rows = perm[st:ed]
        for kind, name in enumerate(("video", "audio", "text")):
            a, b = max(st, ends[kind]) - st, min(ed, ends[kind + 1]) - st
            for lo in range(a, b, g.WIDE_ROWS):
                hi = min(b, lo + g.WIDE_ROWS)
                part = text[st + lo - ends[2] : st + hi - ends[2]] if name == "text" else x[rows[lo:hi], : 48 if name == "video" else 64]
                s[lo:hi] = F.linear(part.float(), weight(f"pre_adapter.{name}_embedder.weight", torch.float32), weight(f"pre_adapter.{name}_embedder.bias", torch.float32)).to(torch.bfloat16)
        s[:, : time_features.shape[-1]] = time_features[rows].to(torch.bfloat16)

    def finish(st, ed, s):
        rows = perm[st:ed]
        for kind, width, name in ((0, 48, "video"), (1, 64, "audio")):
            a, b = max(st, ends[kind]) - st, min(ed, ends[kind + 1]) - st
            for lo in range(a, b, g.WIDE_ROWS):
                hi = min(b, lo + g.WIDE_ROWS)
                out[rows[lo:hi], :width] = F.linear(g.rms_norm(s[lo:hi], None, [], 1e-6, torch.float32), weight(f"post_adapter.final_linear_{name}.weight", torch.float32))

    def mix(li, which, norm, st, ed, s, by_kind):
        n = kinds(st, ed)
        p = f"block.layers.{li}"
        return triton_mhc.triton_mhc_pre_chunked(
            s.view(ed - st, g.NUM_STREAM, H), weight(f"{p}.{which}.proj.weight"), weight(f"{p}.{which}.bias"),
            n if li in g.MM_LAYERS else None, 3 if li in g.MM_LAYERS else 1, ch, norm_w=weight(f"{p}.{norm}.pre_norm.weight"), norm_sizes=n if by_kind else None)

    def attention_in(li, st, ed, s):
        p, n, every = f"block.layers.{li}.attention", ed - st, li in g.MM_LAYERS
        nm, sz = (3, kinds(st, ed)) if every else (1, None)
        film.post[st:ed], film.res[st:ed], inp = mix(li, "mhc_attn", "attention", st, ed, s, every)
        film.gate[st:ed] = m._dense_lin(f"{p}.linear_g.weight", inp, sz, nm, ch)
        qkv = m._dense_lin(f"{p}.linear_qkv.weight", inp, sz, nm, ch)
        q, k, v = qkv.split([g.HQ * g.HD, g.HKV * g.HD, g.HKV * g.HD], dim=1)
        same, turn = torch.arange(n, device=dev), rope[perm[st:ed]]
        triton_rope_gate.triton_rmsnorm_gather_rope(q.view(n, g.HQ, g.HD), weight(f"{p}.q_norm.weight"), same, turn, sizes=sz, out=film.block[st:ed].view(n, g.HQ, g.HD))
        triton_rope_gate.triton_rmsnorm_gather_rope(k.view(n, g.HKV, g.HD), weight(f"{p}.k_norm.weight"), same, turn, sizes=sz, out=film.k[st:ed])
        film.v[st:ed] = v.view(n, g.HKV, g.HD)

    def attention_out(li, st, ed, s):
        nm, sz = (3, kinds(st, ed)) if li in g.MM_LAYERS else (1, None)
        n = ed - st
        gated = triton_rope_gate.triton_gather_sigmoid_gate(film.block[st:ed].view(n, g.HQ, g.HD), torch.arange(n, device=dev), film.gate[st:ed])
        proj = m._dense_lin(f"block.layers.{li}.attention.linear_proj.weight", gated, sz, nm, ch)
        triton_mhc.triton_mhc_post_inplace(s.view(n, g.NUM_STREAM, H), proj, film.post[st:ed], film.res[st:ed])

    def by_kind(st, ed, work):
        off = 0
        for kind, n in enumerate(kinds(st, ed)):
            if n:
                work(kind, off, off + n)
            off += n

    def mlp_in(li, st, ed, s):
        """Layers without experts end here. The others hand their experts the input."""
        p = f"block.layers.{li}.mlp"
        post, res, inp = mix(li, "mhc_mlp", "mlp", st, ed, s, True)
        if li not in g.MM_LAYERS:
            m._dense_lin(f"{p}.split_linear.weight", inp, None, 1, ch, out_buf=film.block[st:ed])
            return
        res_mlp = torch.empty_like(inp)

        def one(kind, a, b):
            up = F.linear(inp[a:b], weight(f"{p}.gate_up_proj.weight").view(3, -1, H)[kind])
            lora(f"{p}.gate_up_proj.weight", inp[a:b], up, kind)
            mid = g._swiglu7_bf16(up)
            down = F.linear(mid, weight(f"{p}.down_proj.weight").view(3, H, -1)[kind])
            lora(f"{p}.down_proj.weight", mid, down, kind)
            res_mlp[a:b] = down

        by_kind(st, ed, one)
        triton_mhc.triton_mhc_post_inplace(s.view(ed - st, g.NUM_STREAM, H), res_mlp, post, res)

    def mlp_out(li, st, ed, s):
        """After the experts: what all tokens share, what each kind has for itself, and the experts' result."""
        p = f"block.layers.{li}.mlp"
        post, res, inp = mix(li, "mhc_mlp", "mlp", st, ed, s, True)
        up = lin(f"{p}.shared_gate_up_proj.weight", inp)
        lora(f"{p}.shared_gate_up_proj.weight", inp, up)
        mid = g._swiglu7_bf16(up)
        del up
        total = lin(f"{p}.shared_down_proj.weight", mid)
        lora(f"{p}.shared_down_proj.weight", mid, total)

        def one(kind, a, b):
            up = lin(f"{p}.modality_gate_up_proj.weight", inp[a:b], kind, 3)
            lora(f"{p}.modality_gate_up_proj.weight", inp[a:b], up, kind)
            mid = g._swiglu7_bf16(up)
            down = lin(f"{p}.modality_down_proj.weight", mid, kind, 3)
            lora(f"{p}.modality_down_proj.weight", mid, down, kind)
            total[a:b] += down

        by_kind(st, ed, one)
        m._dense_lin(f"{p}.merge_linear.weight", film.block[st:ed], None, 1, ch, out_buf=total, add_inplace=True)
        triton_mhc.triton_mhc_post_inplace(s.view(ed - st, g.NUM_STREAM, H), total, post, res)

    spent, last = {"A": 0.0, "attention": 0.0, "B": 0.0, "experts": 0.0}, None

    def clock(name):
        nonlocal last
        torch.cuda.synchronize()
        t = time.perf_counter()
        if last:
            spent[last[0]] += t - last[1]
        last = (name, t)

    m._g = weight
    try:
        for li in range(g.NUM_LAYERS):
            if m.check_stop is not None:
                m.check_stop()
            m._stay_in_budget()
            if li == 2:
                m._start_experts()
            if m.dense:
                m.dense.advance(li)
            clock("A")
            before = li - 1 if li and li - 1 not in g.MM_LAYERS else None
            for st, ed, s in film.slices(load=li > 0):
                if li == 0:
                    begin(st, ed, s)
                if before is not None:
                    mlp_out(before, st, ed, s)
                attention_in(li, st, ed, s)
            drop(f"block.layers.{li - 1}.")
            clock("attention")
            _attention(film, m, g, inv_perm, weight(f"block.layers.{li}.attention.sinks", torch.float32), valid, keep_frac, tail_keep)
            clock("B")
            end = li == g.NUM_LAYERS - 1
            for st, ed, s in film.slices(store=not end):
                attention_out(li, st, ed, s)
                mlp_in(li, st, ed, s)
                if end:
                    finish(st, ed, s)
            drop(".attention.", ".mhc_attn.", ".split_linear.")
            clock("experts")
            if li not in g.MM_LAYERS:
                p = f"block.layers.{li}.mlp"
                rw = weight(f"{p}.moe_mlp.router.weight", torch.float32).view(g.MOE_HEADS, g.E, g.D_HEAD)
                rb = weight(f"{p}.moe_mlp.router.expert_bias", torch.float32).view(g.MOE_HEADS, g.E)
                heads = film.block.view(S, g.MOE_HEADS, g.D_HEAD)
                for name in ("shared_gate_up_proj", "shared_down_proj", "modality_gate_up_proj", "modality_down_proj", "merge_linear"):
                    weight(f"{p}.{name}.weight")  # the next layer's round needs them, and the reader moves on before it
                m.experts.layer(li, heads, rw, rb, vid_idx, aud_idx, heads, m.moe_chunk, sizes[1])
        clock("done")
    finally:
        del m._g
    print(f"[step {m.step_idx + 1:2d}] {time.perf_counter() - t0:.1f}s in slices (" + ", ".join(f"{k} {v:.1f}" for k, v in spent.items()) +
          f") | S={valid} | peakVRAM={torch.cuda.max_memory_allocated() / GIB:.2f}/{torch.cuda.max_memory_reserved() / GIB:.2f} GiB | keep={keep_frac * 100:.0f}%{m._memory_report()}", flush=True)
    m.step_idx += 1
    return out
