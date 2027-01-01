"""Music and sound effects through ElevenLabs. Both write an MP3."""

from __future__ import annotations

import re
from pathlib import Path

from ..config import ELEVENLABS_BASE_URL, Settings
from . import mock
from .http import Http
from .local import Tick

MUSIC_SECONDS = (3, 600)
EFFECT_SECONDS = (0.5, 30)
MUSIC_PROMPT_CHARS = 4100
_SINGING = re.compile(r"\b(vocals?|vocalists?|singing|singers?|sung|lyrics?|rapp(?:er|ing))\b", re.IGNORECASE)
_NO_SINGING = re.compile(r"\binstrumental\b|\b(no|without|zero)\b[^.,;]{0,20}\b(vocal|sing|sung|lyric|rap)", re.IGNORECASE)


def wants_vocals(prompt: str) -> bool:
    return bool(_SINGING.search(prompt)) and not _NO_SINGING.search(prompt)


def music(settings: Settings, prompt: str, seconds: float, out: Path, tick: Tick) -> None:
    """At most ten minutes; for a longer film the mixer repeats the track."""
    length = _clamp(seconds, MUSIC_SECONDS)
    if settings.mock:
        return mock.music(length, out, tick)
    body = {
        "prompt": prompt[:MUSIC_PROMPT_CHARS],
        "music_length_ms": round(length * 1000),
        "model_id": settings.music_model,
        "force_instrumental": not wants_vocals(prompt),
    }
    Http(settings).request("POST", f"{ELEVENLABS_BASE_URL}/v1/music", json=body, out=out, tick=tick, timeout=900)


def sound_effect(settings: Settings, prompt: str, seconds: float, out: Path, tick: Tick) -> None:
    length = round(_clamp(seconds, EFFECT_SECONDS), 1)
    if settings.mock:
        return mock.effect(length, out, tick)
    body = {"text": prompt, "duration_seconds": length, "model_id": settings.sfx_model}
    Http(settings).request(
        "POST",
        f"{ELEVENLABS_BASE_URL}/v1/sound-generation",
        params={"output_format": "mp3_44100_128"},
        json=body,
        out=out,
        tick=tick,
        timeout=300,
    )


def _clamp(value: float, limits: tuple[float, float]) -> float:
    return min(max(value, limits[0]), limits[1])
