"""A long film in overlapping chunks, as Hand-Tie-Clips does it: every chunk takes the same step, they are blended into one film, then comes the next step."""
import torch

SECONDS, OVERLAP = 5.5, 0.8


def plan(frames: int, fps: float = 25.0, seconds: float = SECONDS, shared: float = OVERLAP) -> list[tuple[int, int]]:
    """Equally long chunks (from, to) in latent frames that cover the film, each about this many seconds. A short film is one chunk."""
    overlap = max(2, round(shared * fps / 4))
    length = max(2 * overlap, round((seconds * fps + 3) / 4))
    count = max(1, round((frames - overlap) / (length - overlap)))
    if count == 1:
        return [(0, frames)]
    length = -(-(frames + (count - 1) * overlap) // count)
    starts = [round(i * (frames - length) / (count - 1)) for i in range(count)]
    return [(a, a + length) for a in starts]


def weights(chunks: list[tuple[int, int]], i: int, device=None) -> torch.Tensor:
    """1 inside, falling to almost 0 over the frames shared with a neighbour: the end of a chunk, where it is weakest, counts least."""
    a, b = chunks[i]
    w = torch.ones(b - a, device=device)
    if i and (n := chunks[i - 1][1] - a) > 0:
        w[:n] = torch.arange(1, n + 1, device=device) / (n + 1)
    if i + 1 < len(chunks) and (n := b - chunks[i + 1][0]) > 0:
        w[-n:] = torch.minimum(w[-n:], torch.arange(n, 0, -1, device=device) / (n + 1))
    return w.view(1, -1, 1, 1)


def together(chunks: list[tuple[int, int]], forwards: list):
    """One forward for the whole film out of one for each chunk."""
    def step(video, tv, audio, ta):
        out, total = torch.zeros_like(video, dtype=torch.float32), torch.zeros(1, video.shape[1], 1, 1, device=video.device)
        for i, ((a, b), forward) in enumerate(zip(chunks, forwards)):
            w = weights(chunks, i, video.device)
            out[:, a:b] += forward(video[:, a:b], tv, audio, ta)[0].float() * w
            total[:, a:b] += w
        return out / total, None

    return step


@torch.no_grad()
def match_levels(pictures: torch.Tensor, levels: torch.Tensor, at_once: int = 16) -> torch.Tensor:
    """Every picture [F, H, W, 3] moved, in place, to the mean red, green and blue of its own frame in ``levels`` [F, 3]. As in Hand-Tie-Clips."""
    for s in range(0, pictures.shape[0], at_once):
        part = pictures[s : s + at_once]
        part.add_((levels[s : s + at_once] - part.mean(dim=(1, 2)))[:, None, None]).clamp_(0, 1)
    return pictures
