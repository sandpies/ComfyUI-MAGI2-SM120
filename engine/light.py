"""Runs Sand AI's code without diffusers, soundfile and imageio-ffmpeg. ComfyUI brings PyAV, which holds the same
FFmpeg libraries, so the few fixed ffmpeg calls in that code are answered here instead of by an ffmpeg program."""
from __future__ import annotations

import contextlib
import fractions
import importlib.machinery
import inspect
import os
import sys
import types

import av
import av.filter
import numpy as np
import torch

_TB = fractions.Fraction(1, 1000000)


# ---------------------------------------------------------------------------
# Reading: what "ffmpeg -i file ..." does for the reference pictures, videos and sounds
# ---------------------------------------------------------------------------


def _picture_stream(box):
    return next((s for s in box.streams.video if not s.disposition & av.stream.Disposition.attached_pic), None)


def _first(box, stream):
    return next(iter(box.decode(stream)), None)


def report(path: str) -> str:
    """The lines of ffmpeg's report that Sand AI's code looks for: duration, streams, pixel shape, rotation."""
    try:
        with av.open(path) as box:
            lines = ["  Duration: N/A, "]
            if box.duration is not None:
                cs = (box.duration + 5000) // 10000
                lines = [f"  Duration: {cs // 360000:02d}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}, "]
            picture = _picture_stream(box)
            if picture is not None:
                sar, dar = picture.sample_aspect_ratio, picture.display_aspect_ratio
                shape = f" [SAR {sar.numerator}:{sar.denominator} DAR {dar.numerator}:{dar.denominator}]" if sar and dar else ""
                lines.append(f"  Stream #0:{picture.index}: Video: {picture.codec_context.name}, {picture.width}x{picture.height}{shape}")
                frame = _first(box, picture)
                if frame is not None and frame.rotation:
                    lines.append(f"      displaymatrix: rotation of {frame.rotation:.2f} degrees")
            lines += [f"  Stream #0:{s.index}: Audio: {s.codec_context.name}" for s in box.streams.audio]
            return "\n".join(lines)
    except (av.FFmpegError, OSError) as e:
        return f"{path}: {e}"


def _chain(graph, source, steps: list[tuple[str, str]], sink: str):
    nodes = [source] + [graph.add(name, args) if args else graph.add(name) for name, args in steps] + [graph.add(sink)]
    for a, b in zip(nodes, nodes[1:]):
        a.link_to(b)
    graph.configure()


def _steps(text: str) -> list[tuple[str, str]]:
    return [(name, args) for name, _, args in (part.partition("=") for part in text.split(",") if part)]


def _pump(box, stream, build, take):
    """Every decoded frame through the filters. ``take`` gets each result and says when there is enough."""
    graph = None

    def drain() -> bool:
        while True:
            try:
                out = graph.pull()
            except (av.BlockingIOError, av.EOFError):
                return False
            if take(out):
                return True

    for frame in box.decode(stream):
        if graph is None:
            graph = build(frame)
        try:
            graph.push(frame)
        except av.EOFError:  # past the time limit
            break
        if drain():
            return
    if graph is not None:
        with contextlib.suppress(av.EOFError):
            graph.push(None)
        drain()


def _read_video(path, seconds, filters, most) -> bytes:
    # Phones store upright films lying down, plus a note. ffmpeg turns them first, so this does too.
    turned = {90: [("transpose", "cclock")], 180: [("hflip", ""), ("vflip", "")], 270: [("transpose", "clock")]}
    frames = []
    with av.open(path) as box:
        stream = _picture_stream(box)
        if stream is None:
            raise ValueError(f"no picture in {path}")
        start = box.start_time or 0

        def build(frame):
            graph = av.filter.Graph()
            shift = [("setpts", f"PTS-{start / 1e6:.6f}/TB")] if start else []
            steps = shift + turned.get(round(frame.rotation) % 360, []) + [("trim", f"duration={seconds}")] + _steps(filters)
            source = graph.add_buffer(width=frame.width, height=frame.height, format=frame.format, time_base=stream.time_base)
            _chain(graph, source, [*steps, ("format", "pix_fmts=rgb24")], "buffersink")
            return graph

        def take(frame):
            frames.append(frame.to_ndarray(format="rgb24").tobytes())
            return most is not None and len(frames) >= most

        _pump(box, stream, build, take)
    return b"".join(frames)


def _read_audio(path, seconds, filters, rate) -> bytes:
    parts = []
    with av.open(path) as box:
        if not box.streams.audio:
            raise ValueError(f"no sound in {path}")
        stream, start = box.streams.audio[0], box.start_time or 0

        def build(frame):
            graph = av.filter.Graph()
            shift = [("asetpts", f"PTS-{start / 1e6:.6f}/TB")] if start else []
            source = graph.add_abuffer(sample_rate=frame.sample_rate, format=frame.format, layout=frame.layout, time_base=stream.time_base)
            last = ("aformat", f"sample_fmts=flt:sample_rates={rate}:channel_layouts=stereo")
            _chain(graph, source, [*shift, ("atrim", f"duration={seconds}"), *_steps(filters), last], "abuffersink")
            return graph

        _pump(box, stream, build, lambda frame: parts.append(frame.to_ndarray().astype("<f4").tobytes()))
    return b"".join(parts)


def _run(command, **_):
    """In place of subprocess.run for the ffmpeg calls in Sand AI's code."""
    value = {a: b for a, b in zip(command, command[1:])}
    path = value["-i"]
    if command[-1] == path:
        return types.SimpleNamespace(stdout=b"", stderr=report(path), returncode=0)
    if "-vf" in value:
        most = int(value["-frames:v"]) if "-frames:v" in value else None
        out = _read_video(path, value["-t"], value["-vf"], most)
    else:
        out = _read_audio(path, value["-t"], value.get("-af", ""), value["-ar"])
    return types.SimpleNamespace(stdout=out, stderr=b"", returncode=0)


# ---------------------------------------------------------------------------
# Writing: the draft clips and the extra mp4
# ---------------------------------------------------------------------------


def save_video(path: str, frames: np.ndarray, fps: float, audio=None, sample_rate=44100) -> None:
    """[T, H, W, 3] uint8 ``frames`` as H.264, [S, 2] ``audio`` as AAC. Written aside, so no half file is left."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    aside, rate = path + ".writing", fractions.Fraction(fps).limit_denominator(1000)
    try:
        with av.open(aside, "w", format="mp4") as box:
            picture = box.add_stream("libx264", rate=rate, options={"crf": "17", "preset": "medium", "bf": "0"})
            picture.height, picture.width, picture.pix_fmt = frames.shape[1], frames.shape[2], "yuv420p"
            picture.codec_context.thread_type = "FRAME"  # PyAV cuts pictures into slices otherwise: 15% bigger files
            sound = box.add_stream("aac", rate=sample_rate, layout="stereo") if audio is not None else None
            for image in frames:
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
                box.mux(picture.encode(frame.reformat(format="yuv420p", interpolation="BICUBIC")))
            box.mux(picture.encode(None))
            if sound is not None:
                samples = np.asarray(audio, dtype=np.float32)[: round(len(frames) / fps * sample_rate)]
                samples = np.repeat(samples, 2, axis=1) if samples.shape[1] == 1 else samples
                frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples.reshape(1, -1)), format="flt", layout="stereo")
                frame.sample_rate, frame.pts = sample_rate, 0
                box.mux(sound.encode(frame))
                box.mux(sound.encode(None))
        os.replace(aside, path)
    finally:
        if os.path.exists(aside):
            os.remove(aside)


# ---------------------------------------------------------------------------
# Importing Sand AI's code
# ---------------------------------------------------------------------------


class _ModelMixin(torch.nn.Module):
    """All that the TurboVAED decoder uses of diffusers' base classes."""

    @classmethod
    def from_config(cls, config: dict):
        known = inspect.signature(cls.__init__).parameters
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in config.items() if k in known})


def _stand_ins() -> dict:
    def module(name, **content):
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None)
        m.__dict__.update(content)
        return m

    return {
        "diffusers": module("diffusers", __path__=[]),
        "diffusers.models": module("diffusers.models", __path__=[]),
        "diffusers.models.modeling_utils": module("diffusers.models.modeling_utils", ModelMixin=_ModelMixin),
        "diffusers.configuration_utils": module("diffusers.configuration_utils", ConfigMixin=type("ConfigMixin", (), {}), register_to_config=lambda f: f),
        "soundfile": module("soundfile"),
        "imageio_ffmpeg": module("imageio_ffmpeg", get_ffmpeg_exe=lambda: "ffmpeg"),
    }


def load_magi2() -> None:
    """Import the parts of Sand AI's code that ask for those packages. The stand-ins are gone again afterwards: other
    node packs keep the real packages if they are installed."""
    stand_ins = _stand_ins()
    before = {name: sys.modules.get(name) for name in stand_ins}
    sys.modules.update(stand_ins)
    try:
        import inference.model.text_encoder as text_encoder
        import inference.model.turbo_vaed  # noqa: F401
        import inference.pipeline.pipeline as pipeline
        import inference.pipeline.references as references
    finally:
        for name, module in before.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    references.subprocess = text_encoder.subprocess = types.SimpleNamespace(run=_run)
    pipeline.save_video = save_video
