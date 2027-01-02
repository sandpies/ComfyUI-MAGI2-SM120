"""Leaves the empty black background of reference sheets out of the film model. One latent cell (16 x 16 pixels) is one row in every step; what is
left keeps its exact place in the picture. The text encoder still gets the whole file."""
from __future__ import annotations

import cv2
import numpy as np
import torch

CELL = 16
DARK = 22  # out of 255: the matte black of sheets is 5-15
SMALLEST = 0.01  # of the picture: a smaller black area is left alone, it can be a dark jacket that runs off the edge
SPARSE = 4  # of the background one cell in 4 x 4 stays, so that the picture still has its frame


def keep_cells(picture: np.ndarray) -> torch.Tensor:
    """Which cells [h, w] of a prepared picture [1, H, W, 3] stay. Only a large black area that reaches the edge of the picture counts as background:
    black hair and clothes inside a figure stay, and so does one cell around everything."""
    pixels = picture[0].max(axis=2)
    h, w = pixels.shape[0] // CELL, pixels.shape[1] // CELL
    cells = pixels[: h * CELL, : w * CELL].reshape(h, CELL, w, CELL).transpose(0, 2, 1, 3).reshape(h, w, -1)
    black = (cells.max(axis=2) < DARK).astype(np.uint8)
    black = cv2.morphologyEx(black, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # a thin black line does not join a jacket to the background
    _, areas = cv2.connectedComponents(black, connectivity=4)
    edge = np.unique(np.concatenate([areas[0], areas[-1], areas[:, 0], areas[:, -1]]))
    size = np.bincount(areas.ravel())
    background = np.isin(areas, [a for a in edge if a > 0 and size[a] >= SMALLEST * h * w])
    keep = cv2.dilate((~background).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    keep[::SPARSE, ::SPARSE] = True
    return torch.from_numpy(keep)


def trim(seq, keeps: list, audio_rows: int):
    """Takes the left-out cells of the pictures and videos out of a Sequence. Rows are in the order film, sound, text, reference sounds, pictures, videos."""
    rows = torch.ones(seq.total, dtype=torch.bool, device=seq.static_x.device)
    at = seq.V + seq.A + (seq.text.shape[0] - (seq.total - seq.valid)) + audio_rows
    for keep in keeps:
        rows[at : at + keep.numel()] = keep.flatten().to(rows.device)
        at += keep.numel()
    gone = int((~rows).sum())
    seq.static_x, seq.modality, seq.coords = seq.static_x[rows], seq.modality[rows], seq.coords[rows]
    seq.valid, seq.total = seq.valid - gone, seq.total - gone
    return gone
