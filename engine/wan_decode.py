"""The full Wan 2.2 decoder, one latent frame at a time with every finished piece moved to RAM: the card needs the same memory for
any length of film. Same numbers as Sand AI's own decode, which keeps the whole film on the card."""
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
            yield unpatchify(out, patch_size=2).float().clamp_(-1, 1)[0]
    finally:
        model.clear_cache()


def load(path, device):
    return get_vae2_2(path, device, weight_dtype=torch.float32)
