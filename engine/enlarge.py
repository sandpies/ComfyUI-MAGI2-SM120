"""Pictures of a small film at full size: by NVIDIA's video upscaler where it runs, by plain enlarging everywhere else."""
import importlib.util

import torch

import two_stage_core as ts_core


def about() -> str:
    """Which of the two would be used here. Part of the name a finished film is kept under."""
    return "nvidia" if importlib.util.find_spec("nvvfx") else "bicubic"


def _nvidia(frames, height: int, width: int, device, stop):
    import nvvfx

    out = torch.empty(3, len(frames), height, width)
    with nvvfx.VideoSuperRes(quality=nvvfx.QualityLevel["ULTRA"]) as up:
        up.output_width, up.output_height = width, height
        up.load()
        for i, f in enumerate(frames):
            stop()
            out[:, i] = torch.from_dlpack(up.run(f.to(device).permute(2, 0, 1).contiguous()).image).float().clamp(0, 1).cpu()
    return out.mul_(2).sub_(1)


def pictures(frames: torch.Tensor, height: int, width: int, device, stop=lambda: None) -> tuple[torch.Tensor, str]:
    """[F, h, w, 3] in 0..1 -> [3, F, height, width] in -1..1, and who did it."""
    if about() == "nvidia":
        try:
            return _nvidia(frames, height, width, device, stop), "NVIDIA"
        except (ImportError, OSError, RuntimeError) as e:  # an older card or driver: the film still gets finished
            print(f"[magi2-2nd-pass] NVIDIA's upscaler does not run here ({e}): plain enlarging, a little softer", flush=True)
    return ts_core.enlarge(frames.permute(3, 0, 1, 2) * 2 - 1, height, width, device), "plain enlarging"
