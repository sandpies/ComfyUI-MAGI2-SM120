"""The arithmetic of the two-stage sampler. No engine, no kernels, runs on a CPU.

Flow convention of MAGI-2:  x_t = (1 - t) * clean + t * noise,  the model returns v = noise - clean,
one Euler step is x <- x - v * (t - t_next), and the clean guess of a step is x - t * v.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def shift(t: torch.Tensor, s: float) -> torch.Tensor:
    return s * t / (1 + (s - 1) * t)


def draft_grid(h: int, w: int, scale: float) -> tuple[int, int]:
    """Latent height and width of the small film: about ``scale`` of the full one, same shape of picture."""
    return max(2, round(h * scale)), max(2, round(w * scale))


def refine_times(steps: int, start: float, s: float) -> torch.Tensor:
    """``steps + 1`` times from exactly ``start`` down to 0, spaced like a schedule with shift ``s``."""
    if not 0.0 < start <= 1.0:
        raise ValueError("start must be in (0, 1]")
    u0 = start / (s - (s - 1) * start)
    t = shift(torch.linspace(u0, 0.0, steps + 1, dtype=torch.float64), s).float()
    t[0], t[-1] = start, 0.0
    return t


def add_noise(clean: torch.Tensor, noise: torch.Tensor, t: float) -> torch.Tensor:
    return (1.0 - t) * clean + t * noise


def coarse(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """[C, T, H, W] -> the same film with only its broad light and colour (a gaussian blur over H and W)."""
    r = max(1, int(3 * sigma + 0.5))
    g = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    g = torch.exp(-0.5 * (g / sigma) ** 2)
    g = g / g.sum()
    C, T, H, W = x.shape
    y = x.float().reshape(C * T, 1, H, W)
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1))
    return y.reshape(C, T, H, W)


def hold_light(x: torch.Tensor, v: torch.Tensor, t: float, base: torch.Tensor | None, amount: float, sigma: float):
    """Change ``v`` so that the broad light and colour of its clean guess move to those of ``base``."""
    if base is None or amount <= 0.0:
        return v
    clean = x.float() - t * v.float()
    return v - amount * coarse(base - clean, sigma) / t


def run_draft(forward, video, audio, v_ts, a_ts):
    """All steps of the small film, sound included. forward(video, t_video, audio, t_audio) -> (v_video, v_audio)."""
    for i in range(len(v_ts) - 1):
        vv, va = forward(video, float(v_ts[i]), audio, float(a_ts[i]))
        video = video - vv * float(v_ts[i] - v_ts[i + 1])
        audio = audio - va * float(a_ts[i] - a_ts[i + 1])
    return video, audio


def reused(steps: int) -> frozenset:
    """The steps (counted from 0) that take over the result of the step before: every second one after the first quarter, never the last.
    None below 12 steps: a film with turbo has nothing to spare."""
    return frozenset(range(steps // 4, steps - 1, 2)) if steps >= 12 else frozenset()


def run_refine(forward, base, noise, audio, ts, hold, sigma):
    """The full-size steps. ``base``: the enlarged small film. The finished sound is shown to the model, never changed."""
    video = add_noise(base, noise, float(ts[0]))
    for i in range(len(ts) - 1):
        t, t_next = float(ts[i]), float(ts[i + 1])
        vv, _ = forward(video, t, audio, 0.0)
        vv = hold_light(video, vv, t, base, hold[min(i, len(hold) - 1)], sigma)
        video = video - vv * (t - t_next)
    return video


def second_pass(forward, base, noise, audio, hiss, steps: int, denoise: float):
    """The last ``steps`` of a schedule once more, on a film that was sized up. The sound is shown at the same point of its own schedule, never changed."""
    u = [denoise * (steps - i) / steps for i in range(steps + 1)]
    tv, ta = [7 * x / (1 + 6 * x) for x in u], [3 * x / (1 + 2 * x) for x in u]
    video = add_noise(base, noise, tv[0])
    for i in range(steps):
        vv, _ = forward(video, tv[i], (1 - ta[i]) * audio + ta[i] * hiss, ta[i])
        video = video - (tv[i] - tv[i + 1]) * vv.float()
    return video


def enlarge(frames: torch.Tensor, height: int, width: int, device, chunk: int = 16) -> torch.Tensor:
    """[3, F, h, w] pixels in [-1, 1] -> [3, F, height, width], bicubic, a few frames at a time."""
    out = []
    for st in range(0, frames.shape[1], chunk):
        f = frames[:, st : st + chunk].to(device).float().transpose(0, 1)
        f = F.interpolate(f, size=(height, width), mode="bicubic", align_corners=False).clamp_(-1, 1)
        out.append(f.transpose(0, 1).cpu())
    return torch.cat(out, dim=1)
