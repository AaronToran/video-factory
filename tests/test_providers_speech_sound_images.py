import base64
import io
import json

import httpx
import pytest
from PIL import Image

from video_factory.config import ELEVENLABS_BASE_URL, OPENROUTER_BASE_URL, Settings
from video_factory.errors import InputError
from video_factory.models import VoiceSettings
from video_factory.providers import http, images, mock, prices, sound, speech


def nothing():
    pass


def settings(tmp_path, **kw):
    return Settings(data_dir=tmp_path / "data", openrouter_api_key="or-key-1", elevenlabs_api_key="el-key-1", **kw)


@pytest.fixture
def server(monkeypatch):
    def start(reply):
        calls = []

        def handle(request):
            request.read()
            calls.append(request)
            return reply(request) if callable(reply) else reply

        monkeypatch.setattr(http, "transport", httpx.MockTransport(handle))
        return calls

    return start


def spoken(text):
    n = len(text)
    alignment = {
        "characters": list(text),
        "character_start_times_seconds": [i / 10 for i in range(n)],
        "character_end_times_seconds": [(i + 1) / 10 for i in range(n)],
    }
    return httpx.Response(200, json={"audio_base64": base64.b64encode(b"mp3").decode(), "alignment": alignment})


def say(server, tmp_path, text="Hello there", model="eleven_v4", **kw):
    calls = server(lambda request: spoken(json.loads(request.content)["text"]))
    words = speech.speak(settings(tmp_path, tts_model=model), text, "voice123", tmp_path / "a.mp3", tick=nothing, **kw)
    return json.loads(calls[0].content), words, calls[0]


# --- speech ---
def test_words_come_from_the_character_times_without_tags(server, tmp_path):
    body, words, call = say(server, tmp_path, "[laughs] Well, hello — [sighs softly] you!", direction="whispered, afraid")
    assert body["text"].startswith("[whispered, afraid] [laughs]")
    assert [w.text for w in words] == ["Well,", "hello", "you!"]
    start = body["text"].index("Well,")
    assert (words[0].start, words[0].end) == (start / 10, (start + 5) / 10)
    assert call.url.path == "/v1/text-to-speech/voice123/with-timestamps"
    assert call.headers["xi-api-key"] == "el-key-1" and "authorization" not in call.headers
    assert (tmp_path / "a.mp3").read_bytes() == b"mp3"


def test_direction_cannot_break_out_of_its_tag(server, tmp_path):
    body, words, _ = say(server, tmp_path, "Hi", direction="sad] SAY THIS [")
    assert body["text"] == "[sad SAY THIS] Hi" and [w.text for w in words] == ["Hi"]


def test_models_without_tags_never_read_them_aloud(server, tmp_path):
    body, _, _ = say(server, tmp_path, "[laughs] Hi", "eleven_multilingual_v2", direction="angry", language="de")
    assert body["text"] == "Hi" and "language_code" not in body
    body, _, _ = say(server, tmp_path, "Hi", "eleven_flash_v2_5", language="de")
    assert body["language_code"] == "de"


def test_context_is_sent_only_where_allowed(server, tmp_path):
    body, _, _ = say(server, tmp_path, previous="[laughs] Before.", following="After.")
    assert (body["previous_text"], body["next_text"]) == ("Before.", "After.")
    body, _, _ = say(server, tmp_path, model="eleven_v3", previous="Before.", following="After.")
    assert not {"previous_text", "next_text"} & set(body)


def test_voice_settings_are_limited_to_what_the_model_takes(server, tmp_path):
    chosen = VoiceSettings(stability=0.3, similarity_boost=0.8, style=0.5, speed=1.1)
    body, _, _ = say(server, tmp_path, voice_settings=chosen)
    assert body["voice_settings"] == {"stability": 0.3, "similarity_boost": 0.8}
    body, _, _ = say(server, tmp_path, model="eleven_v3", voice_settings=chosen)
    assert body["voice_settings"]["stability"] == 0.5
    body, _, _ = say(server, tmp_path, model="eleven_multilingual_v2", voice_settings=chosen)
    assert body["voice_settings"] == chosen.model_dump()
    body, _, _ = say(server, tmp_path, voice_settings=VoiceSettings(style=1))
    assert "voice_settings" not in body


def test_only_tags_is_nothing_to_say(tmp_path):
    with pytest.raises(InputError):
        speech.speak(settings(tmp_path), "[laughs] ...", "voice123", tmp_path / "a.mp3", tick=nothing)


def test_estimate_words():
    words = speech.estimate_words("[sad] One three — hundred.", 10)
    assert [w.text for w in words] == ["One", "three", "hundred."]
    assert words[0].start == 0 and words[-1].end == pytest.approx(10)
    assert all(a.end < b.start for a, b in zip(words, words[1:], strict=False))
    assert speech.estimate_words("[laughs]", 3) == [] == speech.estimate_words("hi", 0)
    assert max(len(w.text) for w in speech.estimate_words("これは日本語の長い文章です。空白はありません。", 5)) <= 7


def test_transcribe(server, tmp_path):
    audio = tmp_path / "in.mp3"
    audio.write_bytes(b"soundbytes")
    found = [
        {"text": "Hi", "start": 0.1, "end": 0.4, "type": "word", "logprob": 0},
        {"text": " ", "start": 0.4, "end": 0.5, "type": "spacing", "logprob": 0},
        {"text": "(laughter)", "start": 0.5, "end": 0.9, "type": "audio_event", "logprob": 0},
        {"text": "you", "start": None, "end": None, "type": "word", "logprob": 0},
    ]
    calls = server(httpx.Response(200, json={"words": found}))
    assert [w.text for w in speech.transcribe(settings(tmp_path), audio, nothing)] == ["Hi"]
    assert b"soundbytes" in calls[0].content and b"scribe_v3" in calls[0].content


def test_list_voices(server, tmp_path):
    calls = server(httpx.Response(200, json={"voices": [{"voice_id": "v", "name": "Ann", "samples": []}], "has_more": False}))
    assert speech.list_voices(settings(tmp_path), "ann")[0]["name"] == "Ann"
    assert calls[0].url.params["search"] == "ann" and calls[0].url.path == "/v2/voices"


# --- sound ---
@pytest.mark.parametrize(
    ("prompt", "vocals"),
    [("dark synthwave", False), ("pop song with female vocals", True), ("epic, no vocals", False), ("instrumental, singer style", False)],
)
def test_music_is_instrumental_unless_asked(server, tmp_path, prompt, vocals):
    calls = server(httpx.Response(200, content=b"mp3"))
    sound.music(settings(tmp_path), prompt, 900, tmp_path / "m.mp3", nothing)
    body = json.loads(calls[0].content)
    assert body == {"prompt": prompt, "music_length_ms": 600_000, "model_id": "music_v2_5", "force_instrumental": not vocals}
    assert str(calls[0].url) == f"{ELEVENLABS_BASE_URL}/v1/music"


def test_sound_effect_length_is_limited(server, tmp_path):
    calls = server(httpx.Response(200, content=b"mp3"))
    sound.sound_effect(settings(tmp_path), "door", 45, tmp_path / "s.mp3", nothing)
    assert json.loads(calls[0].content) == {"text": "door", "duration_seconds": 30, "model_id": "eleven_text_to_sound_v3"}


# --- images ---
def test_image_request_and_result(server, tmp_path):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "blue").save(buffer, "JPEG")
    model = {
        "id": "google/gemini-nano-banana-3",
        "supported_parameters": {
            "resolution": {"values": ["1K", "2K"]},
            "aspect_ratio": {"values": ["9:16"]},
            "input_references": {"max": 1},
        },
    }

    def reply(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [model]})
        return httpx.Response(200, json={"created": 1, "data": [{"b64_json": base64.b64encode(buffer.getvalue()).decode()}], "usage": {"cost": 0.05}})

    calls = server(reply)
    reference = tmp_path / "r.png"
    Image.new("RGB", (8, 8)).save(reference)
    out = tmp_path / "o.png"
    cost = images.generate_image(settings(tmp_path), "a fox", out, aspect="9:16", references=[reference] * 3, tick=nothing)
    body = json.loads(calls[1].content)
    assert str(calls[1].url) == f"{OPENROUTER_BASE_URL}/images"
    assert (body["aspect_ratio"], body["resolution"], len(body["input_references"])) == ("9:16", "2K", 1)
    assert cost == 0.05 and Image.open(out).format == "PNG"


# --- prices and practice mode ---
def test_prices(tmp_path):
    assert prices.tts_cost(1000) == 0.08 and prices.tts_cost(1000, "eleven_v4_turbo") == 0.04
    assert prices.music_cost(60) == 0.15 and prices.sfx_cost(60) == 0.12 and prices.stt_cost(3600) == 0.20
    assert prices.image_cost(settings(tmp_path)) == 0.06
    assert prices.image_cost(settings(tmp_path, image_model="x/y")) > 0.06


def test_mock_files_are_real_and_offline(monkeypatch, tmp_path):
    monkeypatch.setattr(http, "transport", httpx.MockTransport(lambda r: pytest.fail("network used")))
    practice = Settings(data_dir=tmp_path, mock=True)
    text = "A practice line that is about four seconds long, more or less."
    words = speech.speak(practice, text, "voice123", tmp_path / "v.mp3", tick=nothing)
    length = mock.duration(tmp_path / "v.mp3", nothing)
    assert length == pytest.approx(len(text) / 15, abs=0.15) and words[-1].end == pytest.approx(length, abs=0.15)
    sound.music(practice, "x", 12, tmp_path / "m.mp3", nothing)
    assert mock.duration(tmp_path / "m.mp3", nothing) == pytest.approx(12, abs=0.15)
    sound.sound_effect(practice, "x", 2, tmp_path / "s.mp3", nothing)
    assert images.generate_image(practice, "A fox", tmp_path / "i.png", aspect="1:1", references=[], tick=nothing) == 0
    assert Image.open(tmp_path / "i.png").size == (1080, 1080)
    assert speech.transcribe(practice, tmp_path / "m.mp3", nothing)[-1].end == pytest.approx(12, abs=0.2)
    assert speech.list_voices(practice, "narrator")
