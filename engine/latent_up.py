"""Sizes a finished film up in latents, for the second pass: no pictures in between.

The network is Mamad8's "Wan 2.2 latent upscaler v4" (Apache 2.0, trained on OpenVidHD). It sits between layers of the film's own VAE: the first layers of
the decoder open the latents to 1/8 of the picture, the network sizes that up, the last layers of the encoder close it again. This file is our own code for
running it; only the weights are Mamad8's."""
import gc

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

NAME = "wan2.2_latent_upscaler_v4_mamad8.safetensors"
WHERE = "https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler"


NONE = "put a latent upscaler in models/latent_upscale_models"
WANTED = f"The second pass needs a latent upscaler made for the Wan 2.2 VAE. Download {NAME} (234 MB) from {WHERE} into ComfyUI/models/latent_upscale_models and press R. Files for H3, LTX or Hunyuan do not fit."


def fits(path: str) -> bool:
    """Whether this runner can use the file. Reads only its table of contents."""
    try:
        with safe_open(path, "pt") as f:
            return {"deep", "which", "shift", "mean", "std", "draw.into.weight", "read.into.weight"} <= set(f.keys())
    except Exception:  # not a safetensors file, or one still being downloaded
        return False


class Net:
    """The network, straight from its weights. Every call gets the next moments of a shot and remembers what it needs of the last one."""

    def __init__(self, path: str, device, kind=torch.bfloat16):
        w = load_file(path)
        self.opened = int(w.pop("deep"))  # so many blocks of the decoder's second stage run in front of it
        self.mean, self.std = (w.pop(k).to(device).float().view(-1, 1, 1) for k in ("mean", "std"))
        self.w = {k: v.to(device, kind) for k, v in w.items()}
        self.count = {p: 1 + max(int(k[len(p) + 1:].split(".")[0]) for k in w if k.startswith(p + ".")) for p in
                      ("before", "after", "draw.two", "draw.four", "draw.last", "read.two", "read.four")}
        self.forget()

    def forget(self) -> None:
        """A new shot."""
        self.last, self.seen = {}, 0

    def conv(self, name: str, x):
        w = self.w[name + ".weight"]
        return F.conv2d(x, w, self.w[name + ".bias"], padding=w.shape[-1] // 2)

    @staticmethod
    def level(x):
        """Every place with strength 1."""
        return x * torch.rsqrt(x.float().square().mean(1, keepdim=True) + 1e-6).to(x.dtype)

    def blocks(self, part: str, x):
        """Each adds what it sees around a place. A quarter of its channels look one moment back."""
        for i in range(self.count[part]):
            at = f"{part}.{i}"
            h = self.level(x) * self.w[at + ".gain"]
            q = h.shape[1] // 4
            back = torch.cat([self.last.get(at, h[:1, :q]), h[:, :q]])
            self.last[at] = back[-1:].clone()
            x = x + self.conv(at + ".b", F.silu(self.conv(at + ".a", torch.cat([back[:-1], h[:, q:]], 1))))
        return x

    def fine(self, side: str, dots, rough=None):
        """Detail at 1/2 and 1/4 of the picture. "draw": added to the dots before they are sized up. "read": what the sized up dots say, at 1/8."""
        half = self.blocks(side + ".two", self.conv(side + ".into", F.pixel_unshuffle(dots, 2)))
        quarter = self.conv(side + ".down", F.pixel_unshuffle(half, 2))
        if rough is not None:
            quarter = quarter + F.pixel_shuffle(self.conv(side + ".know", rough), 2)
        quarter = self.blocks(side + ".four", quarter)
        if side == "read":
            return self.conv("read.out", F.silu(F.pixel_unshuffle(quarter, 2)))
        half = self.blocks("draw.last", half + F.pixel_shuffle(self.conv("draw.up", quarter), 2))
        return F.pixel_shuffle(self.conv("draw.out", F.silu(half)), 2)

    @staticmethod
    def sized(x, ratio: float, h: int, w: int, how: str):
        """Both ways by the same factor, then cut or filled up to h x w."""
        x = F.interpolate(x, scale_factor=ratio * (1 + 1e-12), mode=how)[..., :h, :w]
        return F.pad(x, (0, w - x.shape[-1], 0, h - x.shape[-2]), mode="replicate")

    def __call__(self, x, ratio: float, h: int, w: int):
        """[moments, channels, h0, w0] out of the decoder -> [moments, channels, h, w] for the encoder."""
        turn = torch.tensor([0 if i == 0 else 1 + (i - 1) % 2 for i in range(self.seen, self.seen + len(x))], device=x.device)  # the first moment of a shot, then the two of a latent frame
        self.seen += len(x)
        flat = self.level(x).to(self.w["which"].dtype).flatten(2)
        x = (self.w["which"][turn] @ flat + self.w["shift"][turn]).unflatten(2, x.shape[-2:]).contiguous(memory_format=torch.channels_last)
        x = self.blocks("before", x)
        dots = F.pixel_shuffle(self.conv("hide", x), 8)
        dots = dots + self.fine("draw", dots, x)
        big = self.sized(dots, ratio, 8 * h, 8 * w, "bicubic")
        x = self.conv("open", F.pixel_unshuffle(big, 8)) + self.sized(self.conv("near", x), ratio, h, w, "bilinear")
        x = self.blocks("after", x + self.fine("read", big))
        return self.conv("close", F.silu(x)).float() * self.std + self.mean


def shots(film) -> list[int]:
    """The latent frames at which a shot begins. What the layers remember of one shot would shine through the next for half a second.
    A cut can fall into a latent frame, which then holds both shots: that one stands alone."""
    x = film.float().transpose(0, 1)
    x = F.normalize((x - x.mean((2, 3), keepdim=True)).flatten(1), dim=1)
    n = len(x)
    near = [1.0] + (x[1:] * x[:-1]).sum(1).tolist()  # of each frame and the one before
    over = [1.0] + (x[2:] * x[:-2]).sum(1).tolist() + [1.0] if n > 2 else [1.0] * n  # of its two neighbours
    apart = {i for i in range(2, n - 2) if (calm := min(near[i - 1], near[i + 2])) > 0.4 and over[i] < min(0.35, calm / 2)}
    begins = {0}
    for i in apart:
        if i - 1 in apart:
            begins.add(i)
        elif i + 1 not in apart:
            begins |= {i, i + 1}
    return sorted(begins)


@torch.no_grad()
def enlarge(film, height: int, width: int, net: Net, vae, stop=lambda: None) -> torch.Tensor:
    """Clean latents [48, T, h, w] -> [48, T, height, width], one latent frame after the other. ``vae``: Sand AI's Wan 2.2 VAE on the card."""
    model, (mean, scale) = vae.vae, vae.scale
    dev, kind = mean.device, next(model.parameters()).dtype
    dec, enc, ratio = model.decoder, model.encoder, width / film.shape[-1]
    z = film[None].to(dev, torch.float32)
    x = model.conv2((z / scale.float().view(1, -1, 1, 1, 1) + mean.float().view(1, -1, 1, 1, 1)).to(kind))

    def through(layers, x, known, at):
        for one in layers:
            kinds = type(one).__name__
            if kinds == "CausalConv3d":
                keep = x[:, :, -2:].clone()
                if keep.shape[2] < 2 and known[at[0]] is not None:
                    keep = torch.cat([known[at[0]][:, :, -1:], keep], 2)
                x, known[at[0]] = one(x, known[at[0]]), keep
                at[0] += 1
            elif kinds in ("ResidualBlock", "DownResidualBlock"):
                x = one(x, known, at)
            else:
                x = one(x)
        return x

    convs = lambda part: sum(type(m).__name__ == "CausalConv3d" for m in part.modules())
    begins, out = shots(film), []
    for a, b in zip(begins, [*begins[1:], x.shape[2]]):
        opened, closed = [None] * convs(dec), [None] * convs(enc)
        net.forget()
        for n, i in enumerate(([a] if a else []) + list(range(a, b))):  # the first latent frame of a clip holds one picture, the others four: a later shot starts twice, its first go is thrown away
            stop()
            at = [0]
            y = through([dec.conv1, *dec.middle], x[:, :, i : i + 1], opened, at)
            y = through(dec.upsamples[1].upsamples[: net.opened], dec.upsamples[0](y, opened, at, n == 0), opened, at)
            y = net(y[0].transpose(0, 1), ratio, 2 * height, 2 * width)
            y = through([*enc.downsamples[2:], *enc.middle, *enc.head], y.transpose(0, 1)[None].to(kind), closed, [0])
            if n or not a:
                out.append(y)
    mu = model.conv1(torch.cat(out, 2)).chunk(2, dim=1)[0].float()
    return ((mu - mean.float().view(1, -1, 1, 1, 1)) * scale.float().view(1, -1, 1, 1, 1))[0]


VERSION = 2  # counts up when the same film comes out differently: saved second passes are then made again


@torch.no_grad()
def calm(film, large) -> tuple[torch.Tensor, int]:
    """The upscaler can draw glittering patches into a picture that is completely black. Nothing in a flat place needs sharpening, so where the
    result strays far from plainly enlarged latents although the film is flat there, the plain ones are used. -> (latents, how many places).
    Measured on 550,000 places of two films: normal ones stray up to 0.4 where it is flattest and never cross the line, the patches up to 2.0."""
    found = 0
    near = lambda x: F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)  # noqa: E731
    for t in range(large.shape[1]):
        plain = F.interpolate(film[:, t][None].to(large.device, torch.float32), large.shape[2:], mode="bilinear", align_corners=False)
        stray = (large[:, t][None].float() - plain).pow(2).mean(1, keepdim=True).sqrt()
        detail = (near(plain**2) - near(plain) ** 2).clamp(min=0).mean(1, keepdim=True).sqrt()
        wrong = (stray > 0.2 + 5 * detail).float()
        if n := int(wrong.sum()):
            found += n
            fade = F.avg_pool2d(F.max_pool2d(wrong, 9, 1, 4), 5, 1, 2, count_include_pad=False)  # the glow around a patch goes too
            large[:, t] = (large[:, t].float() + (plain - large[:, t][None].float())[0] * fade[0]).to(large.dtype)
    return large, found


def sized_up(film, height: int, width: int, file: str, vae_file: str, device, stop=lambda: None) -> torch.Tensor:
    from inference.model.vae2_2 import get_vae2_2
    for kind in (torch.bfloat16, torch.float32):
        net, vae = Net(file, device), get_vae2_2(vae_file, device, weight_dtype=kind)
        try:
            out = enlarge(film, height, width, net, vae, stop)
        finally:
            del net, vae
            gc.collect()
            torch.cuda.empty_cache()
        if torch.isfinite(out).all():
            out, found = calm(film, out)
            if found:
                print(f"[magi2-2nd-pass] the upscaler drew patches into flat black or plain areas: {found} places put right", flush=True)
            return out
    raise RuntimeError("The film came out broken when it was sized up: not a number in it. Draw it again.")
