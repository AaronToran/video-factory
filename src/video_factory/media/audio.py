"""Sound helpers shared by the shots and the final edit. Work is done on raw 32-bit PCM, 48 kHz stereo."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Sequence
from pathlib import Path

from ..errors import InputError, MediaError
from . import ff

RATE = 48_000
RAW = ["-f", "f32le", "-ar", str(RATE), "-ac", "2"]
SECOND_BYTES = RATE * 2 * 4
STEREO = f"aresample={RATE}:async=1:first_pts=0,aformat=sample_fmts=flt:channel_layouts=stereo"
VOICE_LOUDNESS = -16.0
MAX_VOICE_SECONDS = 300
_WAV = ["-c:a", "pcm_s16le", "-ar", str(RATE), "-ac", "2", "-f", "wav"]


def loudness(raw: Path, tick: ff.Tick, filters: str = "") -> float | None:
    """Integrated loudness of a raw file in LUFS, or None when it is silent."""
    # The padding lets sounds shorter than one measuring window be measured too.
    measure = f"{filters}apad=pad_dur=1,ebur128=framelog=quiet"
    log = ff.run([*RAW, "-i", raw, "-af", measure, "-f", "null", "-"], tick=tick, timeout=900)
    found = re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", log)
    value = float(found[-1]) if found else float("-inf")
    return value if value > -60 else None


def gain_and_limit(gain_db: float, peak_db: float) -> str:
    """A steady gain, then a limiter at 192 kHz so that peaks between samples are caught as well."""
    return (
        f"volume={gain_db:.2f}dB,aresample={4 * RATE},"
        f"alimiter=limit={10 ** (peak_db / 20):.4f}:attack=5:release=80:level=false:latency=true,aresample={RATE},"
    )


def _trim(threshold_db: int, keep: float) -> str:
    """Remove silence at both ends but keep `keep` seconds of it, so that breaths and soft endings survive."""
    one_end = (
        f"silenceremove=start_periods=1:start_threshold={threshold_db}dB:start_silence={keep}:detection=rms"
    )
    return f"{one_end},areverse,{one_end},areverse"


def join_audio(parts: Sequence[tuple[Path, float]], out: Path, tick: ff.Tick, *, trim: bool = False) -> float:
    """Put each file at its start second on one 48 kHz stereo wav, equally loud as before; returns the total seconds.

    Parts that overlap are heard together. `trim` first removes the silence at both ends of every part.
    """
    if not parts:
        raise InputError("There is no audio to join.")
    inputs: list[str] = []
    graph = []
    for number, (path, start) in enumerate(parts):
        if start < 0:
            raise InputError("Audio cannot start before zero.")
        inputs += ff.source(path)
        cut = f",{_trim(-50, 0.05)}" if trim else ""
        graph.append(f"[{number}:a:0]{STEREO}{cut},adelay={round(start * RATE)}S:all=1[p{number}]")
    names = "".join(f"[p{number}]" for number in range(len(parts)))
    graph.append(f"{names}amix=inputs={len(parts)}:normalize=0:duration=longest:dropout_transition=0[out]")
    with ff.atomic(out) as tmp:
        ff.run(
            [*inputs, "-filter_complex", ";".join(graph), "-map", "[out]", *_WAV, tmp], tick=tick, timeout=600
        )
        return ff.duration(tmp)


def clean_voice(
    src: Path,
    out: Path,
    *,
    start: float | None = None,
    end: float | None = None,
    gain_db: float = 0,
    trim: bool = True,
    tick: ff.Tick,
) -> float:
    """Make a supplied voice recording (or the part from `start` to `end`) ready for the edit.

    Trims silence at both ends (unless `trim` is off), brings speech to about -16 LUFS plus `gain_db`, and returns the seconds.
    """
    src = Path(src)
    info = ff.probe(src)
    if not info.has_audio:
        raise MediaError(f"{src.name} has no sound.")
    begin, stop = start or 0.0, end if end is not None else info.duration
    if begin < 0 or stop <= begin or begin >= info.duration:
        raise MediaError(f"{src.name} has nothing between {begin:.2f}s and {stop:.2f}s.")
    if min(stop, info.duration) - begin > MAX_VOICE_SECONDS:
        raise MediaError(
            f"The voice in {src.name} is longer than {MAX_VOICE_SECONDS // 60} minutes; split it up."
        )
    with tempfile.TemporaryDirectory(prefix="vf-voice-") as work, ff.atomic(out) as tmp:
        raw = Path(work) / "voice.f32"
        # The limit also protects against files that lie about their length.
        limit = min(stop - begin, MAX_VOICE_SECONDS + 1)
        cut = f"{STEREO},atrim=start={begin:.4f}:duration={limit:.4f},asetpts=PTS-STARTPTS"
        ff.run([*ff.source(src), "-map", "0:a:0", "-af", cut, *RAW, raw], tick=tick, timeout=600)
        if raw.stat().st_size > MAX_VOICE_SECONDS * SECOND_BYTES + SECOND_BYTES // 2:
            raise MediaError(
                f"The voice in {src.name} is longer than {MAX_VOICE_SECONDS // 60} minutes; split it up."
            )
        level = loudness(raw, tick) if raw.stat().st_size else None
        if level is None:
            raise MediaError(f"{src.name} is silent, or far too quiet to use.")
        chain = f"{gain_and_limit(VOICE_LOUDNESS - level, -1.5)}{_trim(-45, 0.08) if trim else 'anull'},volume={gain_db:.2f}dB"
        ff.run([*RAW, "-i", raw, "-af", chain, *_WAV, tmp], tick=tick, timeout=600)
        seconds = ff.duration(tmp)
        if seconds < 0.05:
            raise MediaError(f"{src.name} is silent, or far too quiet to use.")
        return seconds
