"""How large a reference goes into the film model. Full is Sand AI's own size; a smaller one is fewer cells to look at in every step."""
from __future__ import annotations

import math

import numpy as np
from inference.pipeline import references as sand
from PIL import Image


def _side(pixels: int, size: float) -> int:
    return max(64, round(pixels * math.sqrt(size) / 32) * 32)


def picture(path, size: float = 0.0) -> np.ndarray:
    """[1, H, W, 3] as Sand AI prepares it, on a canvas of the same shape with ``size`` megapixels. 0: full. The black bars end on whole 16 px cells."""
    if not size:
        return sand.prepare_reference_image(path)
    image = sand.load_image(path)
    width, height = (_side(x, size) for x in sand._select_bucket(*image.size))
    fit_w, fit_h = sand._contain_size(*image.size, width, height)
    left, right = sand._cell_pad((width - fit_w) // 2), sand._cell_pad(width - fit_w - (width - fit_w) // 2)
    top, bottom = sand._cell_pad((height - fit_h) // 2), sand._cell_pad(height - fit_h - (height - fit_h) // 2)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(image.resize((max(16, width - left - right), max(16, height - top - bottom)), Image.Resampling.LANCZOS), (left, top))
    return np.asarray(canvas).copy()[None]


def other_canvas(height: int, width: int, size: float = 0.0) -> tuple[int, int]:
    """Height and width of another shape: a square, or 4:3 if it was one already."""
    full = (1024, 1024) if height != width else (896, 1200)
    return tuple(_side(x, size) for x in full) if size else full


def video(path, size: float = 0.0) -> np.ndarray:
    """[T, H, W, 3] as Sand AI prepares it, with at most ``size`` megapixels a frame. 0: full, which is 896 x 512."""
    if not size:
        return sand.prepare_reference_video(path)
    full = sand.REFERENCE_VIDEO_PIXELS
    try:
        sand.REFERENCE_VIDEO_PIXELS = min(full, round(size * 1e6))
        return sand.prepare_reference_video(path)
    finally:
        sand.REFERENCE_VIDEO_PIXELS = full
