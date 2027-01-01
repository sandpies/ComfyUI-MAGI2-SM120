"""Fewer passes of the model, tuned on films it really made. Runs on a CPU, knows nothing of the engine.

A film walks a fixed grid of times (16 steps). A plan says at which steps the model is asked, and how each jump to the
next asked step mixes the newest answer with the two before it, for picture and sound apart. Euler with skipping is the
plan with the mix (1, 0, 0). Notes of a film hold no picture: only how alike its steps are, one small table each.
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np
import torch

DEPTH = 3  # answers mixed in one jump


class Notes:
    """Collects the answers of one film and boils them down. ``asked``: steps where the model really ran."""

    def __init__(self, v_ts, a_ts, reused=frozenset()):
        self.ts = [[float(t) for t in v_ts], [float(t) for t in a_ts]]
        self.asked = [i for i in range(len(self.ts[0]) - 1) if i not in reused]
        self.kept, self.at = ([], []), 0

    def watch(self, forward):
        def step(video, tv, audio, ta):
            out = forward(video, tv, audio, ta)
            if self.at in self.asked:
                for box, v in zip(self.kept, out):
                    box.append(v.detach().to("cpu", torch.float16))
            self.at += 1
            return out
        return step

    def table(self) -> dict:
        def alike(box):
            m = torch.stack([v.flatten() for v in box]).float()
            if not torch.isfinite(m).all():
                raise ValueError("a step is not finite")
            return sum((p.double() @ p.double().T) for p in m.split(1 << 20, dim=1)).tolist()
        return {"times": self.ts, "asked": self.asked, "alike": [alike(b) for b in self.kept]}


def save(folder: str, name: str, table: dict, **about) -> str:
    path = os.path.join(folder, f"{name}.json")
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump({**table, **about}, f)
    os.replace(path + ".part", path)
    return path


def _whole(table: dict, kind: int):
    """Times, step sizes and the full likeness table. A skipped step is read off between its asked neighbours."""
    t = np.array(table["times"][kind]); asked = table["asked"]; n = len(t) - 1
    p = np.zeros((n, len(asked)))
    for i in range(n):
        after = next((k for k, a in enumerate(asked) if a >= i), None)
        if after is None:
            p[i, -1] = 1.0
        elif asked[after] == i or after == 0:
            p[i, after] = 1.0
        else:
            a, b = t[asked[after - 1]], t[asked[after]]
            w = (a - t[i]) / (a - b); p[i, after - 1], p[i, after] = 1.0 - w, w
    h = t[:-1] - t[1:]; g = p @ np.array(table["alike"][kind]) @ p.T
    return t, h, g / (h @ g @ h)  # every film counts the same, whatever its size


def second_order(t, past: list[int], to: int) -> np.ndarray:
    """The textbook mix for a jump from past[0] to ``to``: a straight line through the last two answers."""
    c = np.zeros(len(past)); h = t[past[0]] - t[to]; c[0] = h
    if len(past) > 1:
        r = h / (t[past[1]] - t[past[0]]) / 2; c[0] += h * r; c[1] = -h * r
    return c


class Jump:
    """Best mix for one jump over all films, and what it leaves. The mix always covers the whole jump (it adds up to its
    length), so the worst it can do is Euler. ``hold`` pulls it back to Euler: few films say little."""

    def __init__(self, films, hold):
        self.films, self.hold, self.seen = films, hold, {}

    def mix(self, past: tuple, to: int):
        if (past, to) not in self.seen:
            A, b, m = 0.0, 0.0, len(past) - 1; far = self.films[0][1][past[0]:to].sum()
            for t, h, g in self.films:
                turn = np.zeros((m, len(h)))  # one row per older answer: that answer minus the newest
                turn[range(m), list(past[1:])] = 1.0; turn[:, past[0]] = -1.0
                left = np.zeros(len(h)); left[past[0]:to] = h[past[0]:to]; left[past[0]] -= far  # what Euler misses
                A = A + turn @ g @ turn.T; b = b + turn @ g @ left
            d = np.linalg.solve(A + np.diag(self.hold * np.diag(A) + 1e-12), b) if m else np.zeros(0)
            c = np.array([far - d.sum(), *d])
            self.seen[past, to] = c, sum(float(e @ g @ e) for _, h, g in self.films for e in [_miss(h, past, to, c)])
        return self.seen[past, to]


def _miss(h, past, to, c):
    e = np.zeros(len(h)); e[past[0]:to] = h[past[0]:to]; np.subtract.at(e, list(past), c)
    return e


def _pasts(stops, k):
    return tuple(stops[k - j] for j in range(min(k + 1, DEPTH)))


def fit(tables: list[dict], passes: int = 8, hold: float = 0.05, first: int = 1, weigh=(1.0, 1.0)) -> dict:
    """The best steps to ask at, and the mixes, over these films. ``first``: that many steps at the start are never skipped;
    ``weigh``: how much picture and sound count. An early miss sends the film another way, and the tables cannot show that (rain street, 2027-01-01)."""
    n = len(tables[0]["times"][0]) - 1
    if any(t["times"] != tables[0]["times"] for t in tables):
        raise ValueError("films with different step times cannot be tuned together")
    jumps = [Jump([_whole(t, kind) for t in tables], hold) for kind in (0, 1)]
    best = None
    for rest in itertools.combinations(range(first, n), passes - first):
        stops, left = (*range(first), *rest), 0.0
        for k in range(passes):
            to = stops[k + 1] if k + 1 < passes else n
            left += sum(w * j.mix(_pasts(stops, k), to)[1] for w, j in zip(weigh, jumps))
            if best and left >= best[0]:
                break
        else:
            best = left, stops
    return make([_whole(tables[0], k)[0] for k in (0, 1)], best[1], lambda kind, past, to: jumps[kind].mix(past, to)[0])


def make(times, stops, mix) -> dict:
    n = len(times[0]) - 1; ends = [*stops[1:], n]
    return {"steps": n, "stops": list(stops), "mix": [[mix(kind, _pasts(stops, k), ends[k]).tolist() for k in range(len(stops))] for kind in (0, 1)]}


def plain(times, stops, order: int = 1) -> dict:
    """The same stops untuned: 1 = Euler, 2 = textbook second order."""
    def mix(kind, past, to):
        t = np.array(times[kind]); c = second_order(t, list(past), to)
        return c if order == 2 else np.array([t[past[0]] - t[to]] + [0.0] * (len(past) - 1))
    return make(times, stops, mix)


def left_over(table: dict, plan: dict) -> list[float]:
    """Part of the way each jump misses on this film, root of the sum of squares: picture, sound."""
    out = []
    for kind in (0, 1):
        _, h, g = _whole(table, kind); ends = [*plan["stops"][1:], plan["steps"]]
        es = [_miss(h, _pasts(plan["stops"], k), ends[k], np.array(plan["mix"][kind][k])) for k in range(len(ends))]
        out.append(float(np.sqrt(sum(e @ g @ e for e in es))))
    return out


def run(forward, video, audio, v_ts, a_ts, plan: dict):
    """A whole film with a plan. forward(video, t_video, audio, t_audio) -> (v_video, v_audio)."""
    if len(v_ts) - 1 != plan["steps"]:
        raise ValueError(f"this plan is for {plan['steps']} steps")
    past = []
    for k, i in enumerate(plan["stops"]):
        past = [forward(video, float(v_ts[i]), audio, float(a_ts[i])), *past][:DEPTH]
        for c, (vv, va) in zip(zip(plan["mix"][0][k], plan["mix"][1][k]), past):
            video, audio = video - c[0] * vv, audio - c[1] * va
    return video, audio
