"""Latent films into pictures. The full Wan 2.2 decoder goes one latent frame at a time with every finished piece moved to RAM: the card needs the same memory for
any length of film. Same numbers as Sand AI's own decode, which keeps the whole film on the card."""
import gc

import torch
from inference.model.vae2_2 import get_vae2_2, unpatchify

TURBO, WAN = "TurboVAED (fast)", "Wan 2.2 (full)"


@torch.no_grad()
def pieces(vae, video, check_stop=None):
    """Latents [48, T, H, W] -> pictures [3, frames, H, W] in -1..1 on the card, piece after piece."""
    model, (mean, scale) = vae.vae, vae.scale
    model.clear_cache()
    try:
        x = model.conv2(video[None] / scale.view(1, -1, 1, 1, 1) + mean.view(1, -1, 1, 1, 1))
        for i in range(x.shape[2]):
            if check_stop is not None:
                check_stop()
            model._conv_idx = [0]
            first = {"first_chunk": True} if i == 0 else {}
            out = model.decoder(x[:, :, i : i + 1], feat_cache=model._feat_map, feat_idx=model._conv_idx, **first)
            out = unpatchify(out, patch_size=2).float()
            yield out.masked_fill_(out.isinf(), float("nan")).clamp_(-1, 1)[0]  # clamping would hide a number that was too large
    finally:
        model.clear_cache()


@torch.no_grad()
def turbo_pieces(turbo, video, check_stop=None):
    if check_stop is not None:
        check_stop()
    out = turbo.decode(video[None])[0]
    for i in range(0, out.shape[1], 16):
        yield out[:, i : i + 16]


def cuts(n: int, most: int, over: int = 8) -> list[tuple[int, int]]:
    """n cut into equal stretches of at most ``most`` that overlap by at least ``over``."""
    if n <= most:
        return [(0, n)]
    k = -(-(n - over) // (most - over))
    size = -(-(n + over * (k - 1)) // k)
    return [(round(i * (n - size) / (k - 1)), round(i * (n - size) / (k - 1)) + size) for i in range(k)]


def ramp(at: tuple[int, int], all_of_them: list[tuple[int, int]], device) -> torch.Tensor:
    """How much one stretch counts at each of its pixels: full in the middle, fading where a neighbour overlaps. Sums to 1."""
    pos = (torch.arange(at[0] * 16, at[1] * 16, device=device) + 0.5) / 16
    mine = lambda a, b, p: torch.minimum(p - a, b - p).clamp(min=0)  # noqa: E731
    n = max(b for _, b in all_of_them)
    far = lambda a, b: mine(a - (n if a == 0 else 0), b + (n if b == n else 0), pos)  # noqa: E731  the film's own edges do not fade
    return far(*at) / sum(far(*o) for o in all_of_them)


@torch.no_grad()
def film(decode, video, tail: int = 0, most: tuple[int, int] = (48, 80), every: int = 1) -> torch.Tensor:
    """Latents [48, T, H, W] -> [frames + tail, H, W, 3] in 0..1, on the CPU. ``decode(latents)`` gives [3, n, H, W] in -1..1, piece by piece. Up to 720p in one go; larger films in overlapping tiles. ``every`` = 2 keeps only every second picture, starting with the first."""
    _, t, h, w = video.shape
    n = (4 * (t - 1)) // every + 1
    # What a piece takes on the card, measured: 5.5 MiB a latent pixel and 3 GiB with the full decoder, 4 MiB and 1 GiB with the fast one.
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated() if video.is_cuda else 1 << 60
    fits = (free - (3 << 30)) / (5.5 * 2**20) if video.dtype == torch.float32 else (free - (1 << 30)) / (4 * 2**20)
    sizes = [most, (32, 56), (24, 40), (16, 28)]
    plans = [m for m in sizes if m[0] * m[1] <= fits] or sizes[-1:]
    if h * w <= min(3640, fits):  # whole pictures first, then only tiles that are really smaller
        plans = [None] + [m for m in plans if min(m) < min(h, w) or max(m) < max(h, w)]
    for i, plan in enumerate(plans):
        try:
            return _film(decode, video, tail, every, n, plan)
        except torch.OutOfMemoryError:  # the free memory can lie in pieces, or another program took some
            if i + 1 == len(plans):
                raise
        gc.collect()  # out here the failed try has let go of its tensors
        torch.cuda.empty_cache()
        print("[magi2-node] The card ran out of memory while decoding: once more in smaller tiles", flush=True)


def _film(decode, video, tail, every, n, most):
    """``most``: the largest tile, or None for whole pictures."""
    _, t, h, w = video.shape
    whole = most is None
    rows, cols = ([(0, h)], [(0, w)]) if whole else (cuts(h, most[h > w]), cuts(w, most[h < w]))
    out = torch.zeros(n + tail, h * 16, w * 16, 3)
    for r in rows:
        for c in cols:
            fade = None if whole else ramp(r, rows, video.device)[:, None, None] * ramp(c, cols, video.device)[None, :, None]
            at = seen = 0
            for p in decode(video[:, :, r[0] : r[1], c[0] : c[1]]):
                skip, seen = -seen % every, seen + p.shape[1]
                p = p[:, skip::every].float().mul(0.5).add_(0.5).clamp_(0, 1).permute(1, 2, 3, 0)
                there = out[at : at + p.shape[0], r[0] * 16 : r[1] * 16, c[0] * 16 : c[1] * 16]
                there.copy_(p) if whole else there.add_((p * fade).cpu())
                at += p.shape[0]
    out[n:] = out[n - 1].clone()
    return out.clamp_(0, 1)


def load(path, device, kind=torch.float32):
    return get_vae2_2(path, device, weight_dtype=kind)


def _sixteen_first(path, device, work):
    """work(vae, kind) with the full decoder in 16 bit: half the memory and less than half the time, 77 dB from 32 bit. A film with
    numbers too large for 16 bit is done once more in 32."""
    for kind in (torch.float16, torch.float32):
        vae = load(path, device, kind)
        try:
            out = work(vae, kind)
        finally:
            del vae
            gc.collect()
            torch.cuda.empty_cache()
        if out is not None:
            return out
        print("[magi2-node] 16 bit is not enough for this film: once more in 32 bit", flush=True)
    raise RuntimeError("The film came out broken: not a number in the picture. Draw it again.")


def unpack(path, device, video, stop=None, tail: int = 0, every: int = 1) -> torch.Tensor:
    """A film's latents -> its pictures [F, H, W, 3] in 0..1, by the full decoder."""
    def work(vae, kind):
        fine = True

        def checked(part):
            nonlocal fine
            for p in pieces(vae, part, stop):
                if not torch.isfinite(p).all():
                    fine = False
                    return
                yield p

        out = film(checked, video.to(device, kind), tail, every=every)
        return out if fine else None
    return _sixteen_first(path, device, work)
