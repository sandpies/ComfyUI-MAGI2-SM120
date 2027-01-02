"""Leaves out the parts of a reference video that say nothing new. One latent cell (16 x 16 pixels, 4 frames) is one row in every step; what is left
keeps its exact place and time. New is what the frame before does not already show: something that moves differently from the camera, or that was not
there. The idea of dropping what a video codec would not spend bits on is from CodecOPSD (arXiv 2611.31184); this is our own way to find it."""
from __future__ import annotations

import cv2
import numpy as np
import torch

CELL, GROUP = 16, 4
SPARSE = 4  # of every frame one cell in 4 x 4 always stays: with them the model still sees the place and how the camera moves
MOVE, CHANGE = 1.5, 8.0  # pixels of own movement, and steps of brightness, that count as one point each
HOLD = 0.6  # how much a cell counts for what happens in it 4 frames sooner or later
LEAST, MOST = 0.7, 2.0  # of the average share: what every moment gets at least and at most
CUT = 0.45  # a frame that has so little in common with the one before is a new shot


def _cells(a: np.ndarray, h: int, w: int) -> np.ndarray:
    return a[: h * CELL, : w * CELL].reshape(h, CELL, w, CELL).mean(axis=(1, 3))


def _camera(flow: np.ndarray) -> np.ndarray:
    """The movement of the whole picture (shift, turn, zoom), found from the points that agree on one."""
    h, w = flow.shape[:2]
    y, x = np.mgrid[8:h:16, 8:w:16]
    a = np.stack([x.ravel(), y.ravel()], 1).astype(np.float32)
    m, _ = cv2.estimateAffinePartial2D(a, a + flow[y.ravel(), x.ravel()], method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if m is None:
        return np.zeros_like(flow)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack([m[0, 0] * xx + m[0, 1] * yy + m[0, 2] - xx, m[1, 0] * xx + m[1, 1] * yy + m[1, 2] - yy], -1)


def news(frames: np.ndarray) -> np.ndarray:
    """[latent frames, h, w]: how much each cell of a prepared video [T, H, W, 3] shows that the frames before it do not."""
    T, H, W = frames.shape[:3]
    h, w = H // CELL, W // CELL
    finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    detail = lambda g: _cells(np.abs(g.astype(np.float32) - cv2.GaussianBlur(g, (0, 0), 3)), h, w)  # noqa: E731  a new shot: where there is something to see
    score = np.zeros((T, h, w), np.float32)
    score[0] = 1 + detail(gray[0])
    for i in range(1, T):
        flow = finder.calc(gray[i], gray[i - 1], None)  # where every pixel was one frame earlier
        was = cv2.remap(gray[i - 1], xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        change = _cells(cv2.absdiff(gray[i], was).astype(np.float32), h, w)
        own = _cells(np.linalg.norm(flow - _camera(flow), axis=-1), h, w)
        score[i] = np.minimum(own / MOVE, 8) + change / CHANGE
        if (change > CHANGE).mean() > CUT:
            score[i] = np.maximum(score[i], 1 + detail(gray[i]))
    groups = [score[:1]] + [score[s : s + GROUP] for s in range(1, T, GROUP)]
    return np.stack([g.max(axis=0) for g in groups])


def keep_cells(frames: np.ndarray, drop: float) -> torch.Tensor:
    """Which cells [latent frames, h, w] stay when this share of them goes. Every moment gets its share, so that a small figure far away is not
    lost to a close-up; what is left over goes where the most happens."""
    score = np.stack([cv2.dilate(s, np.ones((3, 3), np.uint8)) * 0.5 + s * 0.5 for s in news(frames)])  # a cell next to news holds its outline
    later, sooner = np.roll(score, -1, 0), np.roll(score, 1, 0)
    later[-1] = sooner[0] = 0
    score = np.maximum(score, HOLD * np.maximum(later, sooner))  # somebody who stands still for a moment stays in the picture
    score[:, ::SPARSE, ::SPARSE] = np.inf
    T, n = len(score), score[0].size
    budget, least, most = round(T * n * (1 - drop)), round(n * (1 - drop) * LEAST), round(n * min(1, (1 - drop) * MOST))
    order = np.argsort(-score.reshape(T, n), axis=1, kind="stable")
    place = np.empty_like(order)
    np.put_along_axis(place, order, np.arange(n)[None], 1)
    always = np.isinf(score).reshape(T, n) | (place < least)
    rank = np.where(always, np.inf, np.where(place < most, score.reshape(T, n), -1)).ravel()
    keep = np.zeros(T * n, bool)
    keep[np.argsort(-rank, kind="stable")[: max(budget, int(always.sum()))]] = True
    return torch.from_numpy(keep.reshape(score.shape))
