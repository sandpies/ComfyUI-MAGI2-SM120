"""The film while it is drawn, on the MAGI-2 Live Preview node. After every step the model's guess of the finished film is decoded by a tiny
VAE for Wan 2.2 (taew2_2, 23 MB, in models/vae_approx), or turned into rough colors without one, and sent as a small moving picture."""
import base64
import io
import os
import time
from typing import NamedTuple

import folder_paths
import torch
from PIL import Image
from server import PromptServer

AUTO, QUICK = "auto", "none (rough colors)"
GET = "https://huggingface.co/lightx2v/Autoencoders/resolve/main/taew2_2.safetensors"
_KEPT: dict = {}


class Watch(NamedTuple):
    """What a Live Preview node asks for. It travels with the engine and changes nothing in the film."""

    node: str
    tiny_vae: str = ""  # full path, empty = rough colors
    size: int = 512  # the longer side in pixels
    fps: int = 8


def files() -> list[str]:
    """The tiny VAEs for Wan 2.2 in models/vae_approx. Only those fit MAGI-2."""
    return [f for f in folder_paths.get_filename_list("vae_approx") if "taew2_2" in os.path.basename(f).lower() and f.lower().endswith(".safetensors")]


def path_of(choice: str) -> str:
    found = files()
    if choice == AUTO:
        choice = found[0] if found else QUICK
    return "" if choice == QUICK else folder_paths.get_full_path_or_raise("vae_approx", choice)


def _rough(latent) -> torch.Tensor:
    """[48, T, h, w] -> [T, h, w, 3] in 0..1 with ComfyUI's own color table: one point per 16 pixels, no decoding."""
    if "table" not in _KEPT:
        from comfy.latent_formats import Wan22

        _KEPT["table"] = torch.tensor(Wan22.latent_rgb_factors), torch.tensor(Wan22.latent_rgb_factors_bias)
    colors, base = (t.to(latent.device, torch.float32) for t in _KEPT["table"])
    return (torch.einsum("cthw,cr->thwr", latent.float(), colors) + base + 1) / 2


def _decoded(latent, path: str) -> torch.Tensor:
    """[48, T, h, w] -> [4T - 3, H, W, 3] in 0..1. The little model waits in RAM between steps, so the film keeps the whole card."""
    if _KEPT.get("path") != path:
        from comfy.taesd.taehv import TAEHV
        from safetensors.torch import load_file

        model = TAEHV(latent_channels=48, latent_format=None)
        model.load_state_dict(load_file(path))
        model.show_progress_bar = False
        _KEPT.update(model=model.eval(), path=path)
    model, kind = _KEPT["model"], torch.float16 if latent.device.type == "cuda" else torch.float32
    try:
        return model.to(latent.device, kind).decode(latent[None].to(kind))[0].movedim(0, -1)
    finally:
        model.to("cpu")


def moving(latent, film_fps: float, watch: Watch) -> str:
    """The film as an endless WebP that plays at the film's own speed, in a form the browser shows directly."""
    frames, apart = None, 4 / film_fps  # seconds from one picture to the next
    if watch.tiny_vae:
        try:
            frames, apart = _decoded(latent, watch.tiny_vae), 1 / film_fps
        except torch.cuda.OutOfMemoryError:
            print("[magi2-preview] no room on the card for the tiny VAE: rough colors for this step", flush=True)
        if latent.device.type == "cuda":
            torch.cuda.empty_cache()
    frames = _rough(latent) if frames is None else frames
    every = max(1, round(1 / (watch.fps * apart)))
    frames = (frames[::every].float() * 255).nan_to_num(0).clamp(0, 255).byte().cpu().numpy()
    scale = watch.size / max(frames.shape[1:3])
    size = (round(frames.shape[2] * scale), round(frames.shape[1] * scale))
    frames = [Image.fromarray(f).resize(size, Image.Resampling.BICUBIC) for f in frames]
    out = io.BytesIO()
    frames[0].save(out, "WEBP", save_all=True, append_images=frames[1:], duration=round(1000 * every * apart), loop=0, quality=75, method=0)
    return "data:image/webp;base64," + base64.b64encode(out.getvalue()).decode()


class Steps:
    """The steps of one pass, as the panel shows them: the films, how much the guess still changes, and the time of each step."""

    def __init__(self, watch: Watch, film_fps: float):
        self.watch, self.fps, self.last, self.since = watch, film_fps, None, time.perf_counter()

    @torch.inference_mode()
    def show(self, videos, flows, t: float, text: str, done: float) -> None:
        """The noisy films minus the noise the model sees in them. Whatever goes wrong here, the render goes on."""
        server, took = PromptServer.instance, time.perf_counter() - self.since
        try:
            if getattr(server, "client_id", None) is not None:  # else nobody is watching
                guess = [video.to(flow.device).float() - t * flow.float() for video, flow in zip(videos, flows)]
                small = [g[..., ::2, ::2].cpu() for g in guess]
                change = None if self.last is None else sum(float((a - b).abs().mean()) for a, b in zip(small, self.last)) / len(small)
                films = [moving(g, self.fps, self.watch) for g in guess]
                server.send_sync("magi2_preview", {"node": self.watch.node, "films": films, "text": text, "done": done, "seconds": took, "change": change, "first": self.last is None}, server.client_id)
                self.last = small
        except Exception as e:  # noqa: BLE001
            print(f"[magi2-preview] no preview for this step: {e}", flush=True)
        self.since = time.perf_counter()
