"""Even movement for films drawn at 25 fps. Much of what MAGI-2 learned from was 24 or 30 fps footage turned into 25, and it
draws that stutter too: one picture a second comes twice, and in some shots every fifth step is twice as long.
Here the repeats go out, and NVIDIA's frame generation draws one picture into each of the longest steps. The sound stays in place."""
import importlib.util

import cv2
import numpy as np
import torch

LOOK = dict(winSize=(25, 25), maxLevel=4)
SECOND = 24  # steps looked at in one go when the timing is put right


def ready() -> bool:
    return importlib.util.find_spec("nvvfx") is not None


def _gray(picture) -> np.ndarray:
    a = (picture.numpy() * 255).clip(0, 255).astype(np.uint8)
    scale = min(0.6, 768 / max(a.shape[:2]))
    return cv2.cvtColor(cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)


def _step(a, b) -> float:
    """How far the picture moves from a to b, in pixels. nan: nothing to hold on to, or a cut."""
    p = cv2.goodFeaturesToTrack(a, 400, 0.01, 8)
    if p is None or len(p) < 20:
        return np.nan
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **LOOK)
    r, _, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **LOOK)
    ok = (st[:, 0] == 1) & (np.linalg.norm((r - p)[:, 0], axis=1) < 1)
    return float(np.percentile(np.linalg.norm((q - p)[ok, 0], axis=1), 70)) if ok.sum() > 15 else np.nan


def _usual(v) -> np.ndarray:
    """What is normal around each step: the middle value of eleven."""
    v = np.asarray(v, float)
    near = [v[max(0, i - 5) : i + 6] for i in range(len(v))]
    return np.array([np.median(n[np.isfinite(n)]) if np.isfinite(n).any() else np.nan for n in near])


def repeats(moved, changed) -> list[int]:
    """The pictures that only repeat the one before. They come every 25th, from picture 12 on; a single one is chance."""
    moved, changed = np.asarray(moved, float), np.asarray(changed, float)
    still, usual = _usual(moved), _usual(changed)
    found = [i + 1 for i in range(11, len(moved), 25) if changed[i] < 0.5 * usual[i] and not moved[i] > 0.5 * still[i]]
    return [i for i in found if i - 25 in found or i + 25 in found]


def places(keep, ratio, fps: int) -> set[int]:
    """The steps that get a picture drawn into them: the longest ones, as many as it takes for every picture kept to stay
    where it was in time at this fps."""
    fill, size = set(), np.nan_to_num(np.asarray(ratio, float), nan=0.0)
    last = len(keep) - 1
    for a in range(1, last + 1, SECOND):
        b = min(a + SECOND - 1, last)
        lack = round(keep[b] * fps / 25) - b - len(fill)
        if lack > 0:
            for part in np.array_split(range(a, b + 1), min(lack, b + 1 - a)):
                fill.add(int(max(part, key=lambda j: size[j - 1])))
    return fill


def unevenness(ratio, fill=()) -> float:
    """0: every step as long as its neighbours. A step with a picture drawn into it counts as two halves."""
    parts = [r / 2 if j in fill else r for j, r in enumerate(ratio, 1) for _ in range(2 if j in fill else 1) if np.isfinite(r)]
    return float(np.mean(np.minimum(np.abs(np.log2(np.maximum(parts, 0.1))), 2.0))) if parts else 0.0


def _ratios(moved, changed) -> np.ndarray:
    """Every step against what is normal around it. nan: hardly any movement, or a cut."""
    moved, changed, usual = np.asarray(moved, float), np.asarray(changed, float), _usual(moved)
    return np.where((usual > 0.4) & (changed < 4 * np.maximum(_usual(changed), 1e-3)), moved / np.maximum(usual, 0.05), np.nan)


def plan(images, stop=lambda: None):
    """(pictures kept, steps to draw into, fps, unevenness before, after), or None when the film is even as it is."""
    gray = []
    for picture in images:
        stop()
        gray.append(_gray(picture))

    def measure(at):
        stop()
        pairs = [(gray[a], gray[b]) for a, b in zip(at, at[1:])]
        return [_step(a, b) for a, b in pairs], [float(np.abs(a.astype(np.float32) - b).mean()) for a, b in pairs]

    everything = list(range(len(gray)))
    moved, changed = measure(everything)
    twice = set(repeats(moved, changed))
    if not twice:
        return None
    keep = [i for i in everything if i not in twice]
    ratio = _ratios(*measure(keep))
    before = unevenness(_ratios(moved, changed))
    ways = [(unevenness(ratio, fill), fps, fill) for fps in (25, 30) for fill in [places(keep, ratio, fps)]]
    after, fps, fill = min(ways, key=lambda way: way[:2])
    return (keep, fill, fps, before, after) if after < before else None


def _drawer(width: int, height: int):
    """(draw, close): the picture halfway between two others, [H, W, 3] on the card."""
    import nvvfx

    G = nvvfx.VideoFrameGeneration
    holder = G(mode=G.Mode.HIGH, automatic_shot_change_detection_enabled=True, device=torch.cuda.current_device(), image_encoding=nvvfx.ImageEncoding.RGB8)
    fx = holder.__enter__()
    fx.input_width, fx.input_height, fx.frame_multiplier = width, height, 2
    fx.load()

    def draw(a, b):
        a, b = (p.cuda().float().clamp(0, 1).movedim(-1, 0).contiguous() for p in (a, b))
        made = torch.from_dlpack(fx.run(a, b, frame_index=1, shot_change=False).image).clone()
        return (made.float() / 255 if made.dtype == torch.uint8 else made.float()).clamp(0, 1).movedim(0, -1).cpu()

    return draw, lambda: holder.__exit__(None, None, None)


def even(images, stop=lambda: None, drawer=_drawer):
    """images [F, H, W, 3] in 0..1 at 25 fps -> (the film with even steps, its fps, what was done)."""
    found = plan(images, stop)
    if found is None:
        return images, 25.0, "no stutter found, film unchanged"
    keep, fill, fps, before, after = found
    out = torch.empty((len(keep) + len(fill), *images.shape[1:]), dtype=images.dtype)
    draw, close = drawer(images.shape[2], images.shape[1])
    try:
        at = 0
        for j, i in enumerate(keep):
            if j in fill:
                stop()
                out[at] = draw(images[keep[j - 1]], images[i])
                at += 1
            out[at] = images[i]
            at += 1
    finally:
        close()
    return out, float(fps), f"{len(images) - len(keep)} repeated pictures out, {len(fill)} drawn in, {fps} fps, unevenness {before:.2f} -> {after:.2f}"
