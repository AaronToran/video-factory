"""Reading a film the user already has: checks, scene cuts, single frames, sound and subtitles."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

from ..errors import InputError, MediaError
from ..models import Word
from . import ff
from .shots import grab_frame

MIN_SCENE = 0.7
MAX_SCENE = 20.0
_CUT_SCORE = 10  # scdet's own recommended threshold, 0-100
_QUIET_CUT = 2


@dataclass(frozen=True)
class Scene:
    start: float
    end: float


def check_source(path: Path) -> ff.Probe:
    """Make sure a file is a readable, unprotected film. Nothing here ever removes copy protection."""
    path = Path(path)
    if not path.is_file():
        raise InputError(f"There is no file at {path}.")
    try:
        info = ff.probe(path)
    except MediaError as error:
        raise InputError(str(error)) from None
    if info.encrypted:
        raise InputError(
            f"{path.name} is copy-protected (DRM). This program does not remove protection; use a file without it."
        )
    if not info.has_video:
        raise InputError(f"{path.name} has sound but no picture.")
    if info.duration < 1:
        raise InputError(f"{path.name} is too short, or does not say how long it is.")
    unreadable = f"{path.name} cannot be played; it may be copy-protected or damaged."
    try:
        # Protected or damaged films often have a readable header, so decode one picture for real.
        middle = ff.source(path, "-ss", f"{info.duration * 0.3:.3f}")
        log = ff.run(
            [*middle, "-map", "0:V:0", "-frames:v", "1", "-f", "null", "-"], tick=lambda: None, timeout=90
        )
    except MediaError as error:
        raise InputError(f"{unreadable} {error}") from None
    if "Output file is empty" in log:
        raise InputError(unreadable)
    return info


def find_scenes(path: Path, tick: ff.Tick) -> list[Scene]:
    """Cut points of the whole film, as scenes between 0.7 and 20 seconds long."""
    info = ff.probe(path)
    if not info.has_video or info.duration <= 0:
        raise InputError(f"{Path(path).name} has no picture to search.")
    log = ff.run(
        [
            *ff.source(path, "-skip_loop_filter", "all"), "-map", "0:V:0", "-an", "-sn", "-dn",
            "-vf", f"scale=320:-2:flags=fast_bilinear,scdet=threshold={_CUT_SCORE}", "-f", "null", "-",
        ],
        tick=tick, timeout=600 + 2 * info.duration,
    )  # fmt: skip
    cuts = [float(t) for t in re.findall(r"lavfi\.scd\.time: ([\d.]+)", log)]
    return _tidy(cuts, info.duration)


def cuts_between(path: Path, start: float, end: float, tick: ff.Tick) -> list[float]:
    """Camera cuts in one part of a film, without reading the rest of it."""
    start = max(0.0, start)
    log = ff.run(
        [
            *ff.source(path, "-ss", f"{start:.3f}", "-t", f"{max(0.5, end - start):.3f}"), "-map", "0:V:0", "-an", "-sn", "-dn",
            "-vf", "scale=320:-2:flags=fast_bilinear,scdet=threshold=0", "-f", "null", "-",
        ],
        tick=tick, timeout=300 + 2 * (end - start),
    )  # fmt: skip
    frames = [(float(a), float(b)) for a, b in re.findall(r"lavfi\.scd\.score: ([\d.]+), lavfi\.scd\.time: ([\d.]+)", log)]
    return [round(start + at, 3) for n, (_, at) in enumerate(frames) if _is_cut([score for score, _ in frames[max(0, n - 15) : n + 16]], min(n, 15))]


def _is_cut(scores: list[float], here: int) -> bool:
    """A big change; or a smaller one that stands out, as between two drawings on the same background."""
    score, around = scores[here], sorted(scores[:here] + scores[here + 1 :])
    return score >= _CUT_SCORE or (score >= _QUIET_CUT and bool(around) and score >= 10 * around[len(around) // 2] and score >= max(around))


def _tidy(cuts: list[float], end: float) -> list[Scene]:
    """Join scenes that are too short to a neighbour, and split long ones evenly."""
    edges = [0.0]
    for cut in sorted(cuts):
        if cut - edges[-1] >= MIN_SCENE and end - cut >= MIN_SCENE:
            edges.append(cut)
    edges.append(end)
    scenes = []
    for start, stop in zip(edges, edges[1:], strict=False):
        parts = max(1, -int(-(stop - start) // MAX_SCENE))
        step = (stop - start) / parts
        scenes += [Scene(round(start + i * step, 3), round(start + (i + 1) * step, 3)) for i in range(parts)]
    return scenes


def frame_at(
    path: Path, seconds: float, out: Path, *, max_side: int = 1280, tick: ff.Tick = lambda: None
) -> None:
    """Save one picture of the film; a time past the end gives the last moment."""
    grab_frame(path, ff.probe(path), seconds, out, max_side, tick)


def extract_audio(path: Path, out: Path, tick: ff.Tick) -> None:
    """Save the sound as small mono audio for speech recognition; the type follows the name of `out`."""
    info = ff.probe(path)
    if not info.has_audio:
        raise InputError(f"{Path(path).name} has no sound.")
    rate = [] if Path(out).suffix in (".wav", ".flac") else ["-b:a", "64k"]
    with ff.atomic(out) as tmp:
        ff.run(
            [
                *ff.source(path), "-map", "0:a:0", "-vn", "-af", "aresample=16000:async=1:first_pts=0",
                "-ac", "1", *rate, tmp,
            ],
            tick=tick, timeout=600 + info.duration,
        )  # fmt: skip


_CUE = re.compile(r"((?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*((?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})")
_TAGS = re.compile(r"<[^>]*>|\{\\[^}]*\}")


def _seconds(stamp: str) -> float:
    total = 0.0
    for part in stamp.replace(",", ".").split(":"):
        total = total * 60 + float(part)
    return total


def _decode(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", "replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", "replace")


def read_subtitles(path: Path) -> list[Word]:
    """Words of an .srt or .vtt file. A cue's time is shared between its words by their length."""
    path = Path(path)
    if path.suffix.lower() not in (".srt", ".vtt"):
        raise InputError("Subtitles must be an .srt or .vtt file.")
    try:
        lines = _decode(path.read_bytes()).splitlines()
    except OSError as error:
        raise InputError(f"Cannot open {path.name}: {error.strerror}.") from None
    words: list[Word] = []
    for number, line in enumerate(lines):
        cue = _CUE.search(line)
        if not cue:
            continue
        start, end = _seconds(cue[1]), _seconds(cue[2])
        text = []
        for following in lines[number + 1 :]:
            if not following.strip() or _CUE.search(following):
                break
            text.append(following)
        tokens = html.unescape(_TAGS.sub("", " ".join(text))).split()
        share = (end - start) / max(1, sum(len(t) + 1 for t in tokens))
        if share <= 0:
            continue
        for token in tokens:
            stop = start + share * (len(token) + 1)
            words.append(Word(text=token, start=round(start, 3), end=round(stop, 3)))
            start = stop
    if not words:
        raise InputError(f"{path.name} contains no subtitles.")
    return sorted(words, key=lambda w: w.start)
