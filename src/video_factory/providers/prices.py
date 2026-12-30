"""List prices in US dollars, used for estimates and for services that do not report the real cost.

Video prices are not here: they come from the live model catalogue (see video.price).
"""

from __future__ import annotations

from ..config import Settings

# https://elevenlabs.io/pricing/api, read 2026-12-29. "The same on every plan"; some library voices cost more.
TTS_PER_1K_CHARS = 0.08  # v4, v3, Multilingual v2
TTS_PER_1K_CHARS_FAST = 0.04  # v4 Turbo, v3 Conversational, Flash and Turbo
MUSIC_PER_MINUTE = 0.15
SFX_PER_MINUTE = 0.12
STT_PER_HOUR = 0.20  # Scribe v3 and v2, batch

# Per finished 2K picture. Google lists $0.0504 for output (https://ai.google.dev/gemini-api/docs/pricing,
# read 2026-12-29); OpenRouter passes on the same $30 per million output tokens. Rounded up to cover input.
IMAGE_USD = {"google/gemini-nano-banana-3": 0.06, "google/gemini-nano-banana-2.1": 0.06}
IMAGE_USD_UNKNOWN = 0.25  # deliberately high for models not listed above; the real cost is reported afterwards


def tts_cost(chars: int, model: str = "eleven_v4") -> float:
    fast = any(word in model for word in ("turbo", "flash", "conversational"))
    return chars / 1000 * (TTS_PER_1K_CHARS_FAST if fast else TTS_PER_1K_CHARS)


def music_cost(seconds: float) -> float:
    return seconds / 60 * MUSIC_PER_MINUTE


def sfx_cost(seconds: float) -> float:
    return seconds / 60 * SFX_PER_MINUTE


def stt_cost(seconds: float) -> float:
    return seconds / 3600 * STT_PER_HOUR


def image_cost(settings: Settings) -> float:
    return 0.0 if settings.mock else IMAGE_USD.get(settings.image_model, IMAGE_USD_UNKNOWN)
