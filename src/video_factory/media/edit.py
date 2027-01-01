"""The final edit: joins the shots, lays the sound on a sample-exact timeline and encodes the picture once.

Sound is first written to plain PCM files, shot by shot. Every frame is exactly 1600 samples, so nothing can drift.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ..errors import InputError, MediaError
from ..models import FPS
from . import ff
from .audio import RATE, RAW, SECOND_BYTES, STEREO, VOICE_LOUDNESS, gain_and_limit, loudness
from .shots import COLOUR_TAGS, SAMPLES_PER_FRAME, normalise, write_concat_list

FRAME_BYTES = SECOND_BYTES // FPS

LOUDNESS = -14.0
PEAK = -2.0  # leaves room for the AAC encoder to overshoot and still stay under -1.5
MUSIC_LOUDNESS = -23.0
OWN_SOUND_UNDER_VOICE = 0.25  # -12 dB
SFX_LEVEL = 0.7
VOICE_SLACK = 0.1
FADE = 0.2  # each side of the cut
MUSIC_FADE_OUT = 2.5


@dataclass(frozen=True)
class EditShot:
    video: Path
    seconds: float
    voice: Path | None = None
    sfx: Path | None = None
    keep_audio: bool = False
    fade: bool = False  # dip to black on the cut into this shot
    voice_delay: float = 0.0  # small pause before the voice starts; shortened if the shot has no room


def assemble(
    shots: Sequence[EditShot],
    out: Path,
    *,
    size: tuple[int, int],
    music: Path | None = None,
    ass: Path | None = None,
    tick: ff.Tick,
    on_progress: Callable[[float], None] = lambda fraction: None,
) -> float:
    """Make the finished film and return its length in seconds. Shot k starts at the sum of the lengths before it."""
    if not shots:
        raise InputError("There are no shots to edit.")
    # Round the running total, not each shot, so that captions timed in seconds stay right to the end.
    edges, total = [0], 0.0
    for shot in shots:
        total += shot.seconds
        edges.append(round(total * FPS))
    lengths = [b - a for a, b in zip(edges, edges[1:], strict=False)]
    if min(lengths) < 1:
        raise InputError("Every shot must last at least one frame.")
    frames, seconds = edges[-1], edges[-1] / FPS

    with ff.atomic(out) as tmp, tempfile.TemporaryDirectory(prefix=".edit-", dir=tmp.parent) as folder:
        work = Path(folder)
        mix = _mix_sound(shots, lengths, music, work, tick, lambda f: on_progress(0.15 * f))
        level = _final_level(mix, tick)
        listing = _list_shots(shots, lengths, size, work, tick)
        filters = [f"fps={FPS}:start_time=0", f"tpad=stop={FPS}:stop_mode=clone", f"trim=end_frame={frames}"]
        if any(shot.fade for shot in shots):
            _write_fades(shots, edges, size, work / "fades.ass")
            filters.append("ass=fades.ass")
        if ass:
            shutil.copyfile(ass, work / "captions.ass")
            filters.append("ass=captions.ass")
        sound = f"{level}apad,atrim=end_sample={frames * SAMPLES_PER_FRAME}"
        # Relative names inside our own folder: nothing the user named ever needs escaping.
        ff.run(
            [
                "-f", "concat", "-i", listing, *RAW, "-i", mix.name,
                "-filter_complex", f"[0:v:0]{','.join(filters)},format=yuv420p[v];[1:a]{sound}[a]",
                "-map", "[v]", "-map", "[a]", "-map_metadata", "-1",
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-maxrate", "10M", "-bufsize", "20M",
                "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", str(2 * FPS), *COLOUR_TAGS, "-r", str(FPS),
                "-c:a", "aac", "-b:a", "192k", "-ar", str(RATE), "-movflags", "+faststart", "-f", "mp4", tmp,
            ],
            tick=tick, timeout=900 + 20 * seconds, duration=seconds, cwd=work,
            on_progress=lambda f: on_progress(0.15 + 0.85 * f),
        )  # fmt: skip
        written = ff.probe(tmp).frames
        if written != frames:
            raise MediaError(f"The finished film has {written} frames instead of {frames}.")
    on_progress(1.0)
    return seconds


# --- picture -----------------------------------------------------------------------------------------------


def _list_shots(
    shots: Sequence[EditShot], lengths: list[int], size: tuple[int, int], work: Path, tick: ff.Tick
) -> str:
    """List the shots for ffmpeg, first repairing any that are not in the form normalise() makes."""
    ready = []
    with ThreadPoolExecutor(8) as pool:
        probes = pool.map(ff.probe, [shot.video for shot in shots])
        for number, (shot, frames, info) in enumerate(zip(shots, lengths, probes, strict=True)):
            tick()
            standard = (
                (info.width, info.height) == size
                and (info.video_codec, info.pix_fmt, info.colorspace) == ("h264", "yuv420p", "bt709")
                and info.video_index == 0
                and info.b_frames == 0
                and info.square_pixels
                and abs(info.fps - FPS) < 0.001
                and abs(info.frames - frames) <= 1
            )
            video = shot.video
            if not standard:
                video = work / f"repaired-{number}.mp4"
                normalise(shot.video, video, size=size, seconds=frames / FPS, tick=tick)
            ready.append((video, frames))
    return write_concat_list(ready, work)


def _write_fades(shots: Sequence[EditShot], edges: list[int], size: tuple[int, int], out: Path) -> None:
    """Dips to black, drawn as fading black rectangles so that they need no extra encode and move nothing."""
    width, height = size

    def stamp(seconds: float) -> str:
        whole, hundredths = divmod(round(seconds * 100), 100)
        return f"{whole // 3600}:{whole // 60 % 60:02}:{whole % 60:02}.{hundredths:02}"

    events = []
    for number, shot in enumerate(shots):
        if not shot.fade:
            continue
        cut = edges[number] / FPS
        after = min(FADE, (edges[number + 1] - edges[number]) / FPS / 2)
        before = min(FADE, (edges[number] - edges[number - 1]) / FPS / 2) if number else 0.0
        events.append(
            f"Dialogue: 0,{stamp(cut - before)},{stamp(cut + after)},Box,,0,0,0,,"
            f"{{\\an7\\pos(0,0)\\fad({before * 1000:.0f},{after * 1000:.0f})\\p1}}"
            f"m 0 0 l {width} 0 {width} {height} 0 {height}\n"
        )
    out.write_text(
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {width}\nPlayResY: {height}\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, BorderStyle, Outline, Shadow, Alignment\n"
        "Style: Box,Arial,20,&H00000000,1,0,0,7\n\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n" + "".join(events)
    )


# --- sound -------------------------------------------------------------------------------------------------


def _mix_sound(
    shots: Sequence[EditShot],
    lengths: list[int],
    music: Path | None,
    work: Path,
    tick: ff.Tick,
    on_progress: Callable[[float], None],
) -> Path:
    """Voice, effects and music on one timeline, as raw 32-bit PCM."""
    voice, effects, tune, mix = (work / f"{name}.f32" for name in ("voice", "effects", "music", "mix"))
    with voice.open("wb") as voice_bus, effects.open("wb") as effects_bus:
        for number, (shot, frames) in enumerate(zip(shots, lengths, strict=True)):
            tick()
            _shot_sound(number, shot, frames, voice_bus, effects_bus, work, tick)
            on_progress(0.8 * (number + 1) / len(shots))

    seconds = sum(lengths) / FPS
    inputs = [*RAW, "-i", voice, *RAW, "-i", effects]
    voice_gain = _gain_to(VOICE_LOUDNESS, voice, tick)
    if music:
        _loop_music(music, tune, sum(lengths) * FRAME_BYTES, work, tick)
        inputs += [*RAW, "-i", tune]
        fade = min(MUSIC_FADE_OUT, seconds / 4)
        graph = (
            f"[0:a]volume={voice_gain:.2f}dB,asplit[voice][key];"
            f"[2:a]volume={_gain_to(MUSIC_LOUDNESS, tune, tick):.2f}dB,"
            f"afade=t=out:st={seconds - fade:.3f}:d={fade:.3f}[tune];"
            "[tune][key]sidechaincompress=threshold=0.015:ratio=6:attack=30:release=500:knee=4[ducked];"
            "[voice][1:a][ducked]amix=inputs=3:normalize=0:duration=first[mix]"
        )
    else:
        graph = (
            f"[0:a]volume={voice_gain:.2f}dB[voice];[voice][1:a]amix=inputs=2:normalize=0:duration=first[mix]"
        )
    ff.run([*inputs, "-filter_complex", graph, "-map", "[mix]", *RAW, mix], tick=tick, timeout=600 + seconds)
    for used in (voice, effects, tune):
        used.unlink(missing_ok=True)
    on_progress(1.0)
    return mix


def _shot_sound(
    number: int, shot: EditShot, frames: int, voice_bus, effects_bus, work: Path, tick: ff.Tick
) -> None:
    room, seconds = frames * FRAME_BYTES, frames / FPS
    voice, effects = work / "shot-voice.f32", work / "shot-effects.f32"
    inputs: list[str] = []
    graph: list[str] = []
    outputs: list[str | Path] = []

    if shot.voice:
        inputs += ff.source(shot.voice)
        graph.append(f"[0:a:0]{STEREO}[voice]")
        outputs += ["-map", "[voice]", *RAW, voice]
    layers = []
    if shot.keep_audio and ff.probe(shot.video).has_audio:
        layers.append((shot.video, OWN_SOUND_UNDER_VOICE if shot.voice else 1.0))
    if shot.sfx:
        layers.append((shot.sfx, SFX_LEVEL))
    for index, (path, level) in enumerate(layers, inputs.count("-i")):
        inputs += ff.source(path)
        graph.append(f"[{index}:a:0]{STEREO},volume={level}[layer{index}]")
    if layers:
        names = "".join(f"[layer{i}]" for i in range(bool(shot.voice), bool(shot.voice) + len(layers)))
        # Tiny fades at the edges, so that cutting a sound does not click.
        graph.append(
            f"{names}amix=inputs={len(layers)}:normalize=0:duration=longest,"
            f"afade=t=in:d=0.01,afade=t=out:st={max(0, seconds - 0.05):.4f}:d=0.05[effects]"
        )
        outputs += ["-map", "[effects]", "-t", f"{seconds:.6f}", *RAW, effects]
    if inputs:
        ff.run([*inputs, "-filter_complex", ";".join(graph), *outputs], tick=tick, timeout=300)

    lead = 0
    if shot.voice:
        spoken = voice.stat().st_size
        if spoken == 0:
            raise MediaError(f"The voice file of shot {number + 1} is empty.")
        if spoken > room + VOICE_SLACK * SECOND_BYTES:
            raise InputError(
                f"The voice of shot {number + 1} lasts {spoken / SECOND_BYTES:.2f}s but the shot only {seconds:.2f}s."
            )
        if spoken > room:  # a hair too long: speed it up unnoticeably rather than cut off a syllable
            speed = f"{STEREO},atempo={spoken / room + 0.0005:.6f}"
            ff.run(
                [*ff.source(shot.voice), "-map", "0:a:0", "-af", speed, *RAW, voice], tick=tick, timeout=300
            )
            spoken = min(room, voice.stat().st_size)
        spare = (room - spoken) // FRAME_BYTES
        lead = max(0, min(round(shot.voice_delay * FPS), spare)) * FRAME_BYTES
    _append(voice_bus, voice, room, lead)
    _append(effects_bus, effects, room)


def _append(bus, part: Path, room: int, lead: int = 0) -> None:
    """Add exactly `room` bytes to the bus: `lead` of silence, the part (used up), then silence."""
    _silence(bus, lead)
    left = room - lead
    if part.exists():
        with part.open("rb") as file:
            while left and (block := file.read(min(left, 1 << 20))):
                bus.write(block)
                left -= len(block)
        part.unlink()
    _silence(bus, left)


def _silence(bus, count: int) -> None:
    block = bytes(min(count, 1 << 20))
    while count > 0:
        count -= bus.write(block[:count])


def _loop_music(music: Path, out: Path, wanted: int, work: Path, tick: ff.Tick) -> None:
    """Write `wanted` bytes of music. When it must repeat, each end is cross-faded into the next beginning."""
    whole, repeat = work / "whole.f32", work / "repeat.f32"
    limit = f"{wanted / SECOND_BYTES:.6f}"
    ff.run(
        [*ff.source(music), "-map", "0:a:0", "-af", STEREO, "-t", limit, *RAW, whole], tick=tick, timeout=600
    )
    length = whole.stat().st_size
    if length < min(wanted, SECOND_BYTES):
        raise MediaError("The music is shorter than one second.")
    with out.open("wb") as bus:
        if length >= wanted - FRAME_BYTES:
            _append(bus, whole, wanted)
            return
        cross = min(3 * FPS, length // FRAME_BYTES // 4) * SAMPLES_PER_FRAME
        tail = length // 8 - cross
        ff.run(
            [
                *RAW, "-i", whole, "-filter_complex",
                f"[0:a]asplit=3[a][b][c];[a]atrim=start_sample={tail},asetpts=PTS-STARTPTS[end];"
                f"[b]atrim=end_sample={cross}[start];"
                f"[c]atrim=start_sample={cross}:end_sample={tail},asetpts=PTS-STARTPTS[middle];"
                f"[end][start]acrossfade=ns={cross}:c1=qsin:c2=qsin[seam];[seam][middle]concat=n=2:v=0:a=1[r]",
                "-map", "[r]", *RAW, repeat,
            ],
            tick=tick, timeout=600,
        )  # fmt: skip
        with whole.open("rb") as file:
            bus.write(file.read(tail * 8))
        block = repeat.read_bytes()
        while (left := wanted - bus.tell()) > 0:
            tick()
            bus.write(block[:left])
    whole.unlink()
    repeat.unlink()


def _gain_to(target: float, raw: Path, tick: ff.Tick) -> float:
    measured = loudness(raw, tick)
    return 0.0 if measured is None else target - measured


def _final_level(mix: Path, tick: ff.Tick) -> str:
    """Filters that bring the mix to -14 LUFS with a true-peak ceiling.

    Measured first, then applied as one steady gain and a limiter: loudnorm's second pass turns into
    an automatic volume control, which pumps, whenever the peaks do not leave room.
    """
    measured = loudness(mix, tick)
    if measured is None:
        return ""
    gain = LOUDNESS - measured
    limited = loudness(mix, tick, gain_and_limit(gain, PEAK))
    if limited is not None:  # make up for what the limiter took away
        gain += min(3.0, max(0.0, LOUDNESS - limited))
    return gain_and_limit(gain, PEAK)
