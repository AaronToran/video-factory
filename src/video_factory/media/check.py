"""A last look at a finished film, for faults a person would notice at once."""

from __future__ import annotations

import re
from pathlib import Path

from ..errors import MediaError
from ..models import FPS
from . import ff

LONGEST_BLACK = 2.0
LONGEST_FREEZE = 8.0
LONGEST_SILENCE = 10.0


def inspect(
    path: Path,
    expected_seconds: float,
    size: tuple[int, int],
    expect_audio: bool,
    *,
    tick: ff.Tick = lambda: None,
) -> list[str]:
    """Problems in plain English; an empty list means the film looks fine."""
    try:
        info = ff.probe(path)
    except MediaError as error:
        return [str(error)]
    if not info.has_video:
        return ["The film has no picture."]
    problems = []
    if (info.width, info.height) != size:
        problems.append(f"The picture is {info.width}x{info.height} instead of {size[0]}x{size[1]}.")
    if abs(info.duration - expected_seconds) > 0.1:
        problems.append(f"The film lasts {info.duration:.2f}s instead of {expected_seconds:.2f}s.")
    if abs(info.fps - FPS) > 0.01:
        problems.append(f"The film has {info.fps:.2f} frames per second instead of {FPS}.")

    graph = (
        "[0:V:0]scale=360:-2:flags=area,"
        f"blackdetect=d={LONGEST_BLACK}:pic_th=0.99:pix_th=0.04,freezedetect=n=0.0003:d={LONGEST_FREEZE}[v]"
    )
    maps = ["-map", "[v]"]
    if info.has_audio:
        graph += f";[0:a:0]silencedetect=n=-60dB:d={LONGEST_SILENCE},volumedetect[a]"
        maps += ["-map", "[a]"]
    elif expect_audio:
        problems.append("The film has no sound track.")
    try:
        log = ff.run(
            [*ff.source(path), "-filter_complex", graph, *maps, "-f", "null", "-"],
            tick=tick, timeout=600 + 2 * info.duration,
        )  # fmt: skip
    except MediaError as error:
        return [*problems, f"The film cannot be played to the end. {error}"]

    for start, end in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", log):
        problems.append(f"The picture is black from {float(start):.1f}s to {float(end):.1f}s.")
    problems += _stretches(log, "freeze", "The picture is frozen")
    if info.has_audio and expect_audio:
        loudest = re.search(r"max_volume: (-?[\d.]+|-inf) dB", log)
        if not loudest or float(loudest[1]) < -50:
            problems.append("The film is silent.")
        else:
            problems += _stretches(log, "silence", "There is no sound")
    return problems


def _stretches(log: str, kind: str, complaint: str) -> list[str]:
    """Pair each `<kind>_start` with the `<kind>_duration` that follows it, if the film did not end first."""
    found = []
    for match in re.finditer(rf"{kind}_start: (-?[\d.]+)", log):
        length = re.compile(rf"{kind}_duration: ([\d.]+)").search(log, match.end())
        lasting = f"for {float(length[1]):.1f}s" if length else "until the end"
        found.append(f"{complaint} from {max(0.0, float(match[1])):.1f}s {lasting}.")
    return found
