"""Turning any clip or picture into a uniform shot: 30 fps, square pixels, bt709, stereo 48 kHz sound."""

from __future__ import annotations

import os
import tempfile
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..errors import Cancelled, InputError, MediaError
from ..models import FPS
from . import ff
from .audio import RATE, clean_voice, join_audio

__all__ = [
    "clean_voice", "contact_sheet", "join", "join_audio", "last_frame", "normalise", "sample_frames", "still",
]  # fmt: skip

MAX_SLOWDOWN = 1.15
SAMPLES_PER_FRAME = RATE // FPS
Move = Literal["in", "out", "left", "right", "up", "down", "none"]
Fit = Literal["crop", "blur"]

HDR_TRANSFERS = ("smpte2084", "arib-std-b67")
BT709 = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
COLOUR_TAGS = [
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-color_range",
    "tv",
]
_AAC = ["-c:a", "aac", "-b:a", "192k", "-ar", str(RATE), "-ac", "2", "-f", "mp4"]
# Near-lossless and without B-frames, so the final edit can cut a shot at any frame.
_ENCODE = [
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-bf", "0", "-g", "30", "-pix_fmt", "yuv420p",
    *COLOUR_TAGS, "-r", str(FPS), "-video_track_timescale", "15360", *_AAC,
]  # fmt: skip
_SILENCE = f"anullsrc=r={RATE}:cl=stereo"
_ZOOM = 0.12
_SUPERSAMPLE = 1.5
IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF")


def frame_count(seconds: float) -> int:
    frames = round(seconds * FPS)
    if frames < 1:
        raise InputError(f"A shot of {seconds:g} seconds is too short.")
    return frames


def picture_filters(info: ff.Probe) -> list[str]:
    """Filters that bring any source to progressive, square-pixel, bt709 video before it is scaled."""
    filters = []
    if info.interlaced:
        filters.append("bwdif=mode=send_frame:deint=interlaced")
    if not info.square_pixels:
        filters += ["scale=trunc(iw*sar/2)*2:ih", "setsar=1"]
    if info.transfer in HDR_TRANSFERS:
        filters += [
            f"zscale=tin={info.transfer}:pin=bt2020:min=bt2020nc:rin=tv:t=linear:npl=100",
            "format=gbrpf32le",
            "zscale=p=bt709",
            "tonemap=tonemap=hable:desat=0",
            "zscale=t=bt709:m=bt709:r=tv",
            "format=yuv420p",
        ]
    else:
        # Untagged files follow the usual convention: HD is bt709, SD is bt601.
        known = info.colorspace not in ("", "unknown", "reserved", "gbr")
        matrix = "auto" if known else ("bt709" if max(info.width, info.height) >= 1200 else "bt601")
        filters.append(f"scale=in_color_matrix={matrix}:out_color_matrix=bt709:out_range=tv")
        filters.append("format=yuv420p")
    return [*filters, BT709]


def _fit_filter(fit: Fit, width: int, height: int) -> str:
    cover = "force_original_aspect_ratio=increase:force_divisible_by=2"
    if fit == "crop":
        return f"scale={width}:{height}:{cover}:flags=lanczos,crop={width}:{height},setsar=1"
    if fit != "blur":
        raise InputError(f"Unknown fit {fit!r}; use 'crop' or 'blur'.")
    small_w, small_h = width // 8 * 2, height // 8 * 2
    return (
        f"split[back][front];"
        f"[back]scale={small_w}:{small_h}:{cover},crop={small_w}:{small_h},gblur=sigma=14,"
        f"eq=brightness=-0.10:saturation=0.85,scale={width}:{height},setsar=1[back2];"
        f"[front]scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,"
        f"setsar=1[front2];[back2][front2]overlay=(W-w)/2:(H-h)/2"
    )


def normalise(
    src: Path,
    out: Path,
    *,
    size: tuple[int, int],
    seconds: float,
    tick: ff.Tick,
    start: float = 0,
    keep_audio: bool = False,
    fit: Fit = "crop",
) -> None:
    """Write exactly round(seconds * 30) frames of `src` from `start`, always with a sound track.

    A source that is too short is slowed by at most 15 %, then its last frame is held.
    """
    frames = frame_count(seconds)
    info = ff.probe(src)
    if not info.has_video:
        raise MediaError(f"{Path(src).name} has no picture.")
    available = info.duration - start
    if start < 0 or available < 1 / FPS:
        raise InputError(f"{Path(src).name} is {info.duration:.1f}s long; it has nothing at {start:.1f}s.")
    slow = min(MAX_SLOWDOWN, max(1.0, frames / FPS / available))
    if frames / FPS - available < 2 / FPS:
        slow = 1.0

    picture = ",".join([
        f"setpts=PTS*{slow:.6f}", f"fps={FPS}:start_time=0", f"tpad=stop={frames}:stop_mode=clone",
        f"trim=end_frame={frames}", *picture_filters(info), _fit_filter(fit, *size),
    ])  # fmt: skip
    samples = frames * SAMPLES_PER_FRAME
    if keep_audio and info.has_audio:
        sound = (
            f"[0:a:0]aresample={RATE}:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"atempo={1 / slow:.6f},apad,atrim=end_sample={samples}"
        )
    else:
        sound = f"{_SILENCE},atrim=end_sample={samples}"
    seek = ["-ss", f"{start:.6f}"] if start else []
    with ff.atomic(out) as tmp:
        ff.run(
            [
                *ff.source(src, *seek), "-filter_complex", f"[0:V:0]{picture}[v];{sound}[a]",
                "-map", "[v]", "-map", "[a]", "-map_metadata", "-1", *_ENCODE, tmp,
            ],
            tick=tick, timeout=300 + 60 * seconds,
        )  # fmt: skip
        _expect_frames(tmp, frames, f"{Path(src).name} could not be read properly")


def _expect_frames(video: Path, frames: int, complaint: str) -> None:
    written = ff.probe(video).frames
    if written != frames:
        raise MediaError(f"{complaint} ({written} of {frames} frames).")


def write_concat_list(shots: Sequence[tuple[Path, int]], folder: Path) -> str:
    """List (video, frames) for ffmpeg's concat reader; returns the list's name inside `folder`.

    Links with plain names stand in for the real files, so odd characters in a path never need escaping.
    """
    lines = ["ffconcat version 1.0"]
    for number, (video, frames) in enumerate(shots):
        name = f"{number:05}.mp4"
        os.symlink(Path(video).absolute(), folder / name)
        # `inpoint` ignores the sound's early start (AAC priming), which would shift the picture by a frame;
        # `outpoint`, between two frames, drops a surplus one; `duration` fixes where the next file starts.
        lines += [
            f"file {name}",
            "inpoint 0",
            f"outpoint {(frames - 0.4) / FPS:.6f}",
            f"duration {frames / FPS:.6f}",
        ]
    (folder / "shots.txt").write_text("\n".join(lines) + "\n")
    return "shots.txt"


def join(videos: Sequence[Path], out: Path, tick: ff.Tick) -> None:
    """Join files made by normalise() or still(). Pictures are copied untouched; sound is re-encoded once,

    because AAC files laid end to end would click and drift.
    """
    if not videos:
        raise InputError("There are no clips to join.")
    probes = [ff.probe(video) for video in videos]
    first = probes[0]
    for video, info in zip(videos, probes, strict=True):
        same = (info.width, info.height, info.video_codec) == (first.width, first.height, "h264")
        if not same or info.b_frames or not info.frames or not info.has_audio or abs(info.fps - FPS) > 0.001:
            raise InputError(f"{Path(video).name} must be normalised before it can be joined.")
    inputs: list[str] = []
    graph = []
    for number, (video, info) in enumerate(zip(videos, probes, strict=True), 1):
        inputs += ff.source(video)
        graph.append(
            f"[{number}:a:0]aresample={RATE}:async=1:first_pts=0,apad,"
            f"atrim=end_sample={info.frames * SAMPLES_PER_FRAME}[a{number}]"
        )
    names = "".join(f"[a{number}]" for number in range(1, len(videos) + 1))
    graph.append(f"{names}concat=n={len(videos)}:v=0:a=1[a]")
    frames = sum(info.frames for info in probes)
    with ff.atomic(out) as tmp, tempfile.TemporaryDirectory(prefix="vf-join-") as work:
        folder = Path(work)
        listing = write_concat_list([(v, i.frames) for v, i in zip(videos, probes, strict=True)], folder)
        ff.run(
            [
                "-f", "concat", "-i", listing, *inputs, "-filter_complex", ";".join(graph),
                "-map", "0:v:0", "-map", "[a]", "-c:v", "copy", "-video_track_timescale", "15360", *_AAC, tmp,
            ],
            tick=tick, timeout=600, cwd=folder,
        )  # fmt: skip
        _expect_frames(tmp, frames, "The clips could not be joined properly")


def open_image(path: Path) -> Image.Image:
    """An upright RGB picture; transparent parts become black."""
    Image.init()  # without this, Pillow does not know the less common formats yet
    try:
        with Image.open(path, formats=IMAGE_FORMATS) as image:
            image = ImageOps.exif_transpose(image)
            if image.has_transparency_data:
                image = image.convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", image.size, "black"), image)
            return image.convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise MediaError(f"Cannot read the picture {Path(path).name} ({type(error).__name__}).") from None


def _camera(move: Move, frames: int) -> str:
    """A slow, eased camera move, as a filter.

    The perspective filter samples at fractions of a pixel, which zoompan cannot, so the picture does not shake.
    """
    eased = f"((1-cos(PI*on/{max(1, frames - 1)}))/2)"
    margin = f"{_ZOOM / (1 + _ZOOM):.6f}"  # share of the picture left outside the frame when zoomed in
    # Move -> (share left outside, how much of that is on the left, how much of it is on top)
    moves = {
        "in": (f"{margin}*{eased}", "0.5", "0.5"),
        "out": (f"{margin}*(1-{eased})", "0.5", "0.5"),
        "left": (margin, f"(1-{eased})", "0.5"),
        "right": (margin, eased, "0.5"),
        "up": (margin, "0.5", f"(1-{eased})"),
        "down": (margin, "0.5", eased),
    }
    if move not in moves:
        raise InputError(f"Unknown camera move {move!r}; use {', '.join(moves)} or none.")
    outside, x, y = moves[move]
    left, top = f"W*{outside}*{x}", f"H*{outside}*{y}"
    right, bottom = f"{left}+W*(1-{outside})", f"{top}+H*(1-{outside})"
    return (
        f"perspective=x0='{left}':y0='{top}':x1='{right}':y1='{top}':x2='{left}':y2='{bottom}'"
        f":x3='{right}':y3='{bottom}':interpolation=cubic:sense=source:eval=frame,"
    )


def still(
    image: Path, out: Path, *, size: tuple[int, int], seconds: float, move: Move = "in", tick: ff.Tick
) -> None:
    """Film a picture. `move` is what the camera does: push in, pull out, or travel in a direction."""
    frames = frame_count(seconds)
    camera = "" if move == "none" else _camera(move, frames)
    canvas = tuple(round(n * (_SUPERSAMPLE if camera else 1) / 2) * 2 for n in size)
    graph = (
        f"[0:v]scale=out_color_matrix=bt709:out_range=tv,format=yuv444p,{BT709},{camera}"
        f"scale={size[0]}:{size[1]}:flags=bicubic,setsar=1,format=yuv420p[v];"
        f"{_SILENCE},atrim=end_sample={frames * SAMPLES_PER_FRAME}[a]"
    )
    with ff.atomic(out) as tmp, tempfile.TemporaryDirectory(prefix="vf-still-") as work:
        picture = Path(work) / "picture.png"
        ImageOps.fit(open_image(image), canvas, Image.Resampling.LANCZOS).save(picture, compress_level=1)
        ff.run(
            [
                "-f", "image2", "-pattern_type", "none", "-loop", "1", "-framerate", str(FPS), "-i", picture,
                "-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-frames:v", str(frames), *_ENCODE, tmp,
            ],
            tick=tick, timeout=300 + 60 * seconds,
        )  # fmt: skip


def last_frame(video: Path, out: Path, *, tick: ff.Tick = lambda: None) -> None:
    """Save the last frame, to start the next shot from it."""
    with ff.atomic(out) as tmp:
        # -update rewrites the same picture for every frame of the last second; the last one stays.
        ff.run(
            [*ff.source(video, "-sseof", "-1"), "-map", "0:V:0", "-update", "1", "-q:v", "2", "-f", "image2", tmp],
            tick=tick, timeout=120,
        )  # fmt: skip
        if not tmp.exists():
            raise MediaError(f"{Path(video).name} has no frames near its end.")


def grab_frame(video: Path, info: ff.Probe, seconds: float, out: Path, max_side: int, tick: ff.Tick) -> None:
    """Save one picture; seeks through the file's index, so it is quick anywhere in a long film."""
    at = max(0.0, min(seconds, info.duration - 0.2))
    shrink = f"scale='min(iw,{max_side})':'min(ih,{max_side})':force_original_aspect_ratio=decrease"
    with ff.atomic(out) as tmp:
        ff.run(
            [
                *ff.source(video, "-ss", f"{at:.3f}"), "-map", "0:V:0", "-frames:v", "1",
                "-vf", ",".join([*picture_filters(info), shrink]), "-q:v", "3", "-update", "1", "-f", "image2", tmp,
            ],
            tick=tick, timeout=120,
        )  # fmt: skip
        if not tmp.exists():
            raise MediaError(f"{Path(video).name} has no picture at {seconds:.1f}s.")


def sample_frames(video: Path, seconds: Sequence[float], folder: Path, tick: ff.Tick) -> list[Path]:
    """Save a small picture of the film at each time, in the order given."""
    info = ff.probe(video)
    if not info.has_video:
        raise MediaError(f"{Path(video).name} has no picture.")
    stop = threading.Event()

    def stop_if_asked() -> None:
        if stop.is_set():
            raise Cancelled("Stopped.")

    paths = [Path(folder) / f"frame-{number:04}.jpg" for number in range(len(seconds))]
    with ThreadPoolExecutor(4) as pool:
        jobs = [
            pool.submit(grab_frame, video, info, at, path, 640, stop_if_asked)
            for at, path in zip(seconds, paths, strict=True)
        ]
        try:
            waiting = set(jobs)
            while waiting:
                tick()
                done, waiting = wait(waiting, timeout=ff.TICK_SECONDS)
                for job in done:
                    job.result()
        finally:
            stop.set()
            pool.shutdown(cancel_futures=True)
    return paths


def contact_sheet(
    frames: Sequence[tuple[Path, str]], out: Path, *, columns: int = 4, cell: tuple[int, int] = (480, 270)
) -> None:
    """One overview picture made from (picture, label) pairs; each label is drawn on its picture."""
    if not frames:
        raise InputError("A contact sheet needs at least one picture.")
    gap = 6
    columns = max(1, min(columns, len(frames)))
    rows = -(-len(frames) // columns)
    sheet = Image.new("RGB", (columns * (cell[0] + gap) + gap, rows * (cell[1] + gap) + gap), "#181818")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(max(14, min(cell) // 11))
    for index, (path, label) in enumerate(frames):
        x, y = gap + index % columns * (cell[0] + gap), gap + index // columns * (cell[1] + gap)
        picture = ImageOps.contain(open_image(path), cell)
        sheet.paste(picture, (x + (cell[0] - picture.width) // 2, y + (cell[1] - picture.height) // 2))
        while label and draw.textlength(label, font=font) > cell[0] - 16:
            label = label[:-1]
        if label:
            box = draw.textbbox((x + 8, y + 6), label, font=font)
            draw.rectangle((box[0] - 5, box[1] - 4, box[2] + 5, box[3] + 4), fill="black")
            draw.text((x + 8, y + 6), label, font=font, fill="white")
    with ff.atomic(out) as tmp:
        sheet.save(tmp)
