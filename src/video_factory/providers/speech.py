"""Voices, and words with their times, through ElevenLabs."""

from __future__ import annotations

import base64
import re
from pathlib import Path
from urllib.parse import quote

from ..config import ELEVENLABS_BASE_URL, Settings
from ..errors import InputError, ProviderError
from ..models import VoiceSettings, Word
from . import mock
from .http import Http
from .local import Tick, write_file

CONTEXT_CHARS = 600
_TAG = re.compile(r"\[[^\[\]]*\]|<break[^>]*>")
# Japanese and Chinese have no spaces: cut them in short runs, after punctuation where there is any.
_CJK = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_WORD = re.compile(rf"[{_CJK}]{{1,6}}[^\s\w]*|[^\s{_CJK}]+")


def speak(
    settings: Settings,
    text: str,
    voice_id: str,
    out: Path,
    *,
    direction: str = "",
    voice_settings: VoiceSettings | None = None,
    previous: str = "",
    following: str = "",
    language: str = "en",
    tick: Tick,
) -> list[Word]:
    """Record `text` as an MP3 and return its words for the captions, without tags such as [laughs]."""
    if not _word_spans(text):
        raise InputError("There is nothing to say in this line.")
    if settings.mock:
        seconds = mock.speech(_plain(text), out, tick)
        return estimate_words(text, seconds)
    model = settings.tts_model
    body: dict = {"text": _with_direction(model, text, direction), "model_id": model}
    if "multilingual" not in model:  # "not supported for multilingual_v2 models"
        body["language_code"] = language
    chosen = _settings_for(model, voice_settings or VoiceSettings())
    if chosen:
        body["voice_settings"] = chosen
    if not model.startswith("eleven_v3"):  # "Request stitching is not available for the eleven_v3 model"
        if before := _plain(previous)[-CONTEXT_CHARS:]:
            body["previous_text"] = before
        if after := _plain(following)[:CONTEXT_CHARS]:
            body["next_text"] = after
    answer = Http(settings).request(
        "POST",
        f"{ELEVENLABS_BASE_URL}/v1/text-to-speech/{quote(voice_id, safe='')}/with-timestamps",
        params={"output_format": "mp3_44100_128"},
        json=body,
        tick=tick,
        timeout=300,
    )
    try:
        audio = base64.b64decode(answer["audio_base64"])
    except (KeyError, TypeError, ValueError):
        audio = b""
    if not audio:
        raise ProviderError("ElevenLabs answered without any sound. It may still have been charged.")
    write_file(out, audio)
    return _aligned_words(answer.get("alignment")) or estimate_words(text, mock.duration(out, tick))


def estimate_words(text: str, seconds: float) -> list[Word]:
    """Spread the words over a recording of known length, by number of characters."""
    clean = _blank_tags(text)
    spans = _word_spans(text)
    if not spans or seconds <= 0:
        return []
    spoken = [clean[a:b] for a, b in spans]
    step = seconds / (sum(map(len, spoken)) + len(spoken) - 1)
    words, position = [], 0
    for word in spoken:
        words.append(Word(text=word, start=round(position * step, 3), end=round((position + len(word)) * step, 3)))
        position += len(word) + 1
    return words


def list_voices(settings: Settings, search: str = "") -> list[dict]:
    """Voices in the user's ElevenLabs account."""
    if settings.mock:
        return [v for v in mock.VOICES if search.lower() in str(v).lower()]
    params: dict = {"page_size": 50, "include_total_count": "false"}
    if search:
        params["search"] = search
    answer = Http(settings).request("GET", f"{ELEVENLABS_BASE_URL}/v2/voices", params=params)
    keep = ("voice_id", "name", "category", "description", "labels", "preview_url")
    return [{k: voice.get(k) for k in keep} for voice in answer.get("voices", [])]


def transcribe(settings: Settings, audio: Path, tick: Tick) -> list[Word]:
    if settings.mock:
        return mock_transcript(mock.duration(audio, tick))
    answer = Http(settings).request(
        "POST",
        f"{ELEVENLABS_BASE_URL}/v1/speech-to-text",
        data={"model_id": settings.stt_model, "timestamps_granularity": "word", "tag_audio_events": "false"},
        files={"file": audio},
        tick=tick,
        timeout=1800,
    )
    return [
        Word(text=w["text"].strip(), start=w["start"], end=w["end"])
        for w in answer.get("words", [])
        if w.get("type") == "word" and w["text"].strip() and w.get("start") is not None and w.get("end") is not None
    ]


def mock_transcript(seconds: float) -> list[Word]:
    sample = "This is placeholder speech made in practice mode so nothing was sent anywhere. "
    return estimate_words(sample * max(1, round(seconds * 15 / len(sample))), seconds)


def _tags_work(model: str) -> bool:
    return model.startswith(("eleven_v3", "eleven_v4"))


def _with_direction(model: str, text: str, direction: str) -> str:
    """Audio tags steer v3 and v4. Other models would read them aloud, so there they are taken out."""
    if not _tags_work(model):
        return _plain(text)
    direction = re.sub(r"[\[\]<>\s]+", " ", direction).strip()
    return f"[{direction}] {text}" if direction else text


def _settings_for(model: str, wanted: VoiceSettings) -> dict[str, float]:
    chosen = wanted.model_dump(exclude_none=True)
    if _tags_work(model):
        # https://elevenlabs.io/docs/overview/capabilities/text-to-speech/eleven-v4: only Stability and Similarity.
        chosen = {k: v for k, v in chosen.items() if k in ("stability", "similarity_boost")}
        if model.startswith("eleven_v3") and "stability" in chosen:
            chosen["stability"] = round(chosen["stability"] * 2) / 2  # v3 has three steps: 0, 0.5 and 1
    return chosen


def _blank_tags(text: str) -> str:
    """Tags replaced by spaces, so every other character keeps its place."""
    return _TAG.sub(lambda m: " " * len(m.group()), text)


def _plain(text: str) -> str:
    return " ".join(_blank_tags(text).split())


def _word_spans(text: str) -> list[tuple[int, int]]:
    """Where each caption word is. Punctuation standing alone is not a word."""
    matches = _WORD.finditer(_blank_tags(text))
    return [m.span() for m in matches if any(c.isalnum() for c in m.group())]


def _aligned_words(alignment: dict | None) -> list[Word]:
    """Join ElevenLabs' per-character times into words."""
    if not alignment:
        return []
    text, starts, ends = "", [], []
    for piece, start, end in zip(
        alignment.get("characters") or [],
        alignment.get("character_start_times_seconds") or [],
        alignment.get("character_end_times_seconds") or [],
        strict=False,
    ):
        text += piece
        starts += [start] * len(piece)
        ends += [end] * len(piece)
    clean = _blank_tags(text)
    return [
        Word(text=clean[a:b], start=starts[a], end=max(starts[a], ends[b - 1])) for a, b in _word_spans(text)
    ]
