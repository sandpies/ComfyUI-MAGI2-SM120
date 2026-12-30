"""Sand AI's Refiner in one step: a finished 540p film at 12.5 fps becomes 1920 x 1088 at 25 fps. Own code, written after their
Apache-2.0 release. One step uses every layer once, so a layer is read, used and dropped: the 13.5 GB never sit in RAM."""
import json
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open

MODEL, LORA = "refiner", os.path.join("loras", "refiner_w1t7_1step_r128", "adapters.pt")
SIZES = {"16:9": (1920, 1088), "9:16": (1088, 1920), "4:3": (1664, 1248), "3:4": (1248, 1664), "1:1": (1440, 1440)}
LAYERS, WIDE, HEADS, KV_HEADS, DIM = 30, 4096, 32, 8, 128
BLOCK, NEAR = (8, 4, 4), 2  # every block of 8 x 4 x 4 latent pixels looks at two blocks in each direction, and at the text
VIDEO, TEXT = 0, 2  # which third of a layer's weights a token uses, in the layers that have three
CHUNK = 32768
PARTS = ("attention.pre_norm", "attention.linear_qkv", "attention.linear_g", "attention.linear_proj", "attention.q_norm", "attention.k_norm",
         "mlp.pre_norm", "mlp.up_gate_proj", "mlp.down_proj")  # fmt: skip


def missing(root: str) -> list[str]:
    return [p for p in (os.path.join(root, MODEL, "model.safetensors.index.json"), os.path.join(root, LORA)) if not os.path.isfile(p)]


def start_mix(level: int = 220) -> tuple[float, float]:
    """How much of the enlarged film stays and how much noise goes in (their zero-SNR schedule, 1000 levels)."""
    alphas = torch.cumprod(1 - torch.linspace(0.00085**0.5, 0.0120**0.5, 1000, dtype=torch.float64) ** 2, 0).float().sqrt()
    first, last = alphas[0].item(), alphas[-1].item()
    keep = (alphas[level].item() - last) * first / (first - last)
    return keep, (1 - keep**2) ** 0.5


class Weights:
    def __init__(self, root: str, device):
        self.device, folder = device, os.path.join(root, MODEL)
        with open(os.path.join(folder, "model.safetensors.index.json"), encoding="utf8") as f:
            self.where = json.load(f)["weight_map"]
        self.files = {n: safe_open(os.path.join(folder, n), framework="pt", device="cpu") for n in set(self.where.values())}
        self.lora = torch.load(os.path.join(root, LORA), map_location="cpu", weights_only=True, mmap=True)

    def get(self, name: str) -> torch.Tensor:
        return self.files[self.where[name]].get_tensor(name).to(self.device)

    def layer(self, i: int) -> dict:
        out = {}
        for part in PARTS:
            w = self.get(f"block.layers.{i}.{part}.weight")
            a = self.lora.get(f"block.layers.{i}.{part}.lora_A.student_low")
            if a is not None:
                b = self.lora[f"block.layers.{i}.{part}.lora_B.student_low"]
                w = (w.float() + (b.to(self.device).float() @ a.to(self.device).float()).flatten(0, 1)).to(torch.bfloat16)
            out[part] = w
        return out


def norm(x, weight):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (weight + 1)


def turn(x, sin, cos):
    """Rotary position on the first 96 of 128 channels; the rest stays as it is."""
    a, b, rest = x.split((48, 48, DIM - 96), -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, rest), -1)


def positions(grid, bands):
    axes = [torch.arange(n, device=bands.device, dtype=torch.float32) - (0 if i == 0 else (n - 1) / 2) for i, n in enumerate(grid)]
    angles = [(a[:, None] * bands).view(*[n if j == i else 1 for j, n in enumerate(grid)], -1).expand(*grid, -1) for i, a in enumerate(axes)]
    angles = torch.cat(angles, -1)[..., None, :]  # [T, H, W, 1, 48]
    return angles.sin(), angles.cos()


def spans(n: int, block: int):
    """(block start, block end, first and last position it may look at) along one side of the film."""
    return [(a, min(a + block, n), max(0, a - NEAR * block), min(n, a + (NEAR + 1) * block)) for a in range(0, n, block)]


def attend(q, k, v):
    """q [B, n, 32, 128], k and v [B, 8, m, 128]. Four query heads share one key head: they go in as four times the queries."""
    b, n = q.shape[:2]
    q = q.reshape(b, n, KV_HEADS, HEADS // KV_HEADS, DIM).permute(0, 2, 1, 3, 4).reshape(b, KV_HEADS, -1, DIM)
    out = F.scaled_dot_product_attention(q, k, v)
    return out.reshape(b, KV_HEADS, n, HEADS // KV_HEADS, DIM).permute(0, 2, 1, 3, 4).reshape(b, n, HEADS, DIM)


def views(y, text, tn: int, tf: int, hn: int, hf: int, nears, view: int):
    """What several blocks of one row look at, y [8, T, H, W, 128] and the text [8, L, 128], copied once: [blocks, 8, m, 128]."""
    y = y[:, tn:tf, hn:hf]
    m = y.shape[1] * y.shape[2] * view
    out = torch.empty(len(nears), KV_HEADS, m + text.shape[1], DIM, dtype=y.dtype, device=y.device)
    film = out[:, :, :m].view(len(nears), KV_HEADS, y.shape[1], y.shape[2], view, DIM)
    for i, at in enumerate(nears):
        film[i].copy_(y[:, :, :, at : at + view])
    out[:, :, m:] = text
    return out


def run_layer(w: dict, x, grid, rope, first: bool) -> None:
    """One layer, written straight into x: [film tokens in T, H, W order, then the text]."""
    bf, video = torch.bfloat16, grid[0] * grid[1] * grid[2]
    three = w["attention.pre_norm"].numel() > WIDE
    pick = lambda name, kind: w[name].chunk(3)[kind] if three else w[name]  # noqa: E731
    pieces = [(s, min(s + CHUNK, video), VIDEO) for s in range(0, video, CHUNK)] + [(video, x.shape[0], TEXT)]
    sin, cos = (r.flatten(0, 2) for r in rope)

    k = torch.empty(KV_HEADS, x.shape[0], DIM, dtype=bf, device=x.device)
    v = torch.empty_like(k)
    for s, e, kind in pieces:
        h = norm(x[s:e], pick("attention.pre_norm", kind)).to(bf)
        kv = F.linear(h, pick("attention.linear_qkv", kind)[WIDE:]).float()
        key = norm(kv[:, : KV_HEADS * DIM].reshape(-1, KV_HEADS, DIM), pick("attention.k_norm", kind))
        k[:, s:e] = (turn(key, sin[s:e], cos[s:e]) if kind == VIDEO else key).transpose(0, 1)
        v[:, s:e] = kv[:, KV_HEADS * DIM :].reshape(-1, KV_HEADS, DIM).transpose(0, 1)

    def queries(rows, kind, at=None):
        h = norm(rows, pick("attention.pre_norm", kind)).to(bf)
        q = norm(F.linear(h, pick("attention.linear_qkv", kind)[:WIDE]).float().unflatten(-1, (HEADS, DIM)), pick("attention.q_norm", kind))
        gate = F.linear(h, pick("attention.linear_g", kind)).float().sigmoid()[..., None]
        return (q if at is None else turn(q, *at)).to(bf), gate

    def add(rows, out, gate, kind):
        out = F.linear((out.float() * gate).flatten(-2).to(bf), pick("attention.linear_proj", kind))
        rows.copy_((rows.to(bf) + out) if first else rows + out)

    xv, k3, v3 = x[:video].view(*grid, WIDE), *(y[:, :video].view(KV_HEADS, *grid, DIM) for y in (k, v))
    text_q, text_gate = queries(x[video:], TEXT)  # before anything in x changes
    alike = {}  # blocks along the width that have the same shape and the same view go through together
    for a, b, near, far in spans(grid[2], BLOCK[2]):
        alike.setdefault((b - a, far - near), []).append((a, near))
    for t0, t1, tn, tf in spans(grid[0], BLOCK[0]):
        for h0, h1, hn, hf in spans(grid[1], BLOCK[1]):
            row = xv[t0:t1, h0:h1]
            q, gate = queries(row, VIDEO, (rope[0][t0:t1, h0:h1], rope[1][t0:t1, h0:h1]))
            out = torch.empty_like(q)
            for (wide, view), members in alike.items():
                cut = lambda y, at, n: torch.stack([y[:, :, i : i + n] for i in at]).flatten(1, 3)  # noqa: E731
                starts, nears = zip(*members)
                keys, values = (views(y, z[:, video:], tn, tf, hn, hf, nears, view) for y, z in ((k3, k), (v3, v)))
                got = attend(cut(q, starts, wide), keys, values)
                del keys, values
                for i, a in enumerate(starts):
                    out[:, :, a : a + wide] = got[i].view(t1 - t0, h1 - h0, wide, HEADS, DIM)
            add(row, out, gate, VIDEO)
    add(x[video:], attend(text_q[None], k[None], v[None])[0], text_gate, TEXT)
    del k, v, k3, v3

    for s, e, kind in pieces:
        h = F.linear(norm(x[s:e], pick("mlp.pre_norm", kind)).to(bf), pick("mlp.up_gate_proj", kind)).float()
        glu, line = h[:, ::2].clamp(max=7.0), h[:, 1::2].clamp(-7.0, 7.0)
        h = (glu * torch.sigmoid(1.702 * glu) * (line + 1)).to(bf)
        x[s:e] += F.linear(h, pick("mlp.down_proj", kind)).float()


@torch.inference_mode()
def forward(weights, latent, text, layers: int = LAYERS, each=None) -> torch.Tensor:
    """latent [48, T, H, W], text [L, 5120] -> what the network says is noise minus picture, same shape as latent."""
    grid = tuple(latent.shape[1:])
    get = weights.get
    x = torch.empty(latent[0].numel() + text.shape[0], WIDE, device=latent.device, dtype=torch.float32)
    video = latent[0].numel()
    x[:video] = F.linear(latent.flatten(1).T.float(), get("pre_adapter.video_embedder.weight").float(), get("pre_adapter.video_embedder.bias").float())
    x[video:] = F.linear(text.float(), get("pre_adapter.text_embedder.weight").float(), get("pre_adapter.text_embedder.bias").float())
    for s in range(0, x.shape[0], CHUNK):
        x[s : s + CHUNK] = x[s : s + CHUNK].to(torch.bfloat16)
    rope = positions(grid, get("pre_adapter.rope.bands").float())
    for i in range(layers):
        run_layer(weights.layer(i), x, grid, rope, i == 0)
        if each is not None:
            each()
    end_norm, end = get("post_adapter.final_norm_video.weight").float(), get("post_adapter.final_linear_video.weight").float()
    out = torch.cat([F.linear(norm(x[s : min(s + CHUNK, video)], end_norm), end) for s in range(0, video, CHUNK)])
    return out.T.reshape(latent.shape)


def larger(video, width: int, height: int) -> torch.Tensor:
    """[48, T, h, w] -> [48, 2T - 1, H, W]: twice the frames and the new size, still soft."""
    return F.interpolate(video[None].float(), size=(video.shape[1] * 2 - 1, height // 16, width // 16), mode="trilinear", align_corners=True)[0]


def refine(root: str, video, text, width: int, height: int, noise, each=None) -> torch.Tensor:
    """The finished latent film [48, T, h, w] at 12.5 fps -> [48, 2T - 1, H, W] at 25 fps. ``noise(shape)`` gives the noise."""
    big = larger(video, width, height)
    keep, add = start_mix()
    x = big * keep + noise(tuple(big.shape)) * add
    del big
    return x - forward(Weights(root, x.device), x, text.reshape(-1, text.shape[-1]).to(x.device), each=each)
