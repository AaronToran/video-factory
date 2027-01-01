"""Practice mode: real local files that cost nothing, so the whole factory can be tried without keys."""

from __future__ import annotations

import colorsys
import re
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFont

from ..errors import MediaError
from ..models import SIZES, Character, Line, Script, Shot
from .local import Tick, program, run_program, temp_beside

if TYPE_CHECKING:
    from .video import VideoModel

SPEECH_CHARS_PER_SECOND = 15
FFMPEG_HINT = "Install it with: brew install ffmpeg"
VOICES = [
    {"voice_id": "JBFqnCBsd6RMkjVDRZzb", "name": "Practice voice A", "category": "premade", "description": "Warm narrator", "labels": {}, "preview_url": None},
    {"voice_id": "MockVoiceBBBBBBBBBBB", "name": "Practice voice B", "category": "premade", "description": "Bright and young", "labels": {}, "preview_url": None},
]


def video_models() -> list[VideoModel]:
    from .video import VideoModel

    seconds = tuple(range(2, 31))
    common = {
        "aspects": ("16:9", "9:16", "1:1"),
        "inputs": ("text", "image", "audio"),
        "audio": True,
        "seed": True,
    }
    both = ("first_frame", "last_frame")
    wan = {"duration_seconds_480p": "0.05", "duration_seconds_720p": "0.1", "duration_seconds_1080p": "0.2"}
    seedance = {"video_tokens": "0.0000117", "video_tokens_1080p": "0.0000128"}
    heygen = {"duration_seconds_480p": "0.02", "duration_seconds_768p": "0.035", "duration_seconds_1080p": "0.075"}
    muse = {"video_output_seconds_720p": "0.08"}
    return [
        VideoModel("meta/muse-video-2", seconds[2:], ("720p",), frames=(), skus=muse, **common | {"seed": False}),
        VideoModel("alibaba/happywan", seconds, ("480p", "720p", "1080p"), frames=both, skus=wan, audio_toggle=True, **common),
        VideoModel("alibaba/wan-3.0", seconds, ("480p", "720p", "1080p"), frames=both, skus=wan, audio_toggle=True, **common),
        VideoModel("bytedance/seedance-2.6", seconds[2:], ("720p", "1080p"), frames=both, skus=seedance, audio_toggle=True, **common),
        VideoModel("heygen/heygen-video-1", seconds[3:], ("480p", "768p", "1080p"), frames=both[:1], skus=heygen, **common),
    ]


def image(label: str, out: Path, aspect: str) -> None:
    size = SIZES[aspect]
    part = temp_beside(out)
    kind = "JPEG" if out.suffix.lower() in (".jpg", ".jpeg") else "PNG"
    try:
        _card(label, size).save(part, kind)
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)


def video(out: Path, *, label: str, seconds: float, resolution: str, aspect: str, audio: bool, tick: Tick) -> None:
    """A moving test picture with the start of the prompt written on it."""
    short = {"2k": 1440, "4k": 2160}.get(resolution.lower()) or int(re.sub(r"\D", "", resolution) or 720)
    wide = round(short * 16 / 9 / 2) * 2
    width, height = {"16:9": (wide, short), "9:16": (short, wide)}.get(aspect, (short, short))
    title = temp_beside(out.with_suffix(".png"))
    try:
        _card(label, (width // 2 * 2, height // 6 * 2)).save(title, "PNG")
        args = ["-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=24", "-i", str(title)]
        if audio:
            args += ["-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000,volume=0.3", "-map", "2:a", "-c:a", "aac"]
        args += ["-filter_complex", "[0:v][1:v]overlay=0:(H-h)/2,format=yuv420p[v]", "-map", "[v]"]
        args += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-t", f"{seconds:g}"]
        _ffmpeg(args, out, "mp4", tick)
    finally:
        title.unlink(missing_ok=True)


def speech(text: str, out: Path, tick: Tick) -> float:
    """A tone that rises and falls about four times a second, as long as the text would take to say."""
    seconds = max(0.6, len(text) / SPEECH_CHARS_PER_SECOND)
    pitch = 120 + zlib.crc32(text.encode()) % 100
    _tone(f"0.35*sin(2*PI*{pitch}*t)*(0.55+0.45*sin(2*PI*4*t))", seconds, out, tick)
    return seconds


def music(seconds: float, out: Path, tick: Tick) -> None:
    chord = "+".join(f"sin(2*PI*{note}*t)" for note in (220, 277.18, 329.63))
    _tone(f"0.1*({chord})*(0.7+0.3*sin(2*PI*0.5*t))", seconds, out, tick)


def effect(seconds: float, out: Path, tick: Tick) -> None:
    _tone("0.5*(random(0)*2-1)*exp(-4*t)+0.02*sin(2*PI*90*t)", seconds, out, tick)


def duration(path: Path, tick: Tick) -> float:
    """Length of any sound or video file, real or practice."""
    ffprobe = program("ffprobe", FFMPEG_HINT)
    args = [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]
    code, stdout, _ = run_program(args, tick=tick, timeout=60)
    try:
        return float(stdout.strip()) if code == 0 else 0.0
    except ValueError:
        return 0.0


def script(request: str) -> Script:
    """A small valid script. Its length is the first "N seconds" mentioned in the request, otherwise 30."""
    found = re.search(r"(\d+(?:\.\d+)?)[\s-]*(?:s|secs?|seconds?)\b", request, re.IGNORECASE)
    total = min(max(float(found.group(1)) if found else 30.0, 5.0), 900.0)
    count = max(2, round(total / 6))
    sentence = "This is a practice line, spoken so that the captions and the timing can be checked."
    shots = [
        Shot(
            id=f"shot-{n + 1}",
            visual="still" if n % 3 == 2 else "ai_video",
            duration=total / count,
            prompt=f"Practice shot {n + 1}",
            motion="Slow push in",
            characters=["hero"],
            lines=[Line(speaker="hero" if n % 2 else "narrator", text=sentence)],
            sfx="A door closes" if n == 0 else "",
            on_screen_text="Practice" if n == 0 else "",
            transition="fade" if n == count - 1 else "cut",
        )
        for n in range(count)
    ]
    return Script(
        title="Practice video",
        logline="Made in practice mode.",
        style="Flat test colours",
        music="Calm instrumental",
        characters=[Character(id="hero", name="Hero", look="A person in a red coat")],
        shots=shots,
        description="A practice video.",
        hashtags=["practice"],
    )


def _tone(expression: str, seconds: float, out: Path, tick: Tick) -> None:
    source = f"aevalsrc=exprs='{expression}':sample_rate=44100"
    _ffmpeg(["-f", "lavfi", "-i", source, "-t", f"{seconds:.3f}", "-c:a", "libmp3lame", "-b:a", "128k"], out, "mp3", tick)


def _ffmpeg(args: list[str], out: Path, kind: str, tick: Tick) -> None:
    part = temp_beside(out)
    command = [program("ffmpeg", FFMPEG_HINT), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args]
    try:
        code, _, stderr = run_program([*command, "-f", kind, str(part)], tick=tick, timeout=600)
        if code != 0:
            raise MediaError(f"ffmpeg could not make a practice file: {stderr.strip()[-300:]}")
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)


def _card(label: str, size: tuple[int, int]) -> Image.Image:
    """A coloured card, with a colour that depends on the label so that shots are easy to tell apart."""
    hue = zlib.crc32(label.encode()) % 360 / 360
    top, bottom = (tuple(int(c * 255) for c in colorsys.hsv_to_rgb(hue, 0.6, v)) for v in (0.75, 0.3))
    card = Image.new("RGB", (1, 2))
    card.putpixel((0, 0), top)
    card.putpixel((0, 1), bottom)
    card = card.resize(size, Image.Resampling.BILINEAR)
    lines = re.findall(r".{1,22}(?:\s+|$)|\S{1,22}", " ".join(label.split())[:110])
    font = ImageFont.load_default(max(12, min(size) // 14))
    ImageDraw.Draw(card).multiline_text(
        (size[0] / 2, size[1] / 2), "\n".join(lines[:5]), fill="white", font=font, anchor="mm", align="center"
    )
    return card
