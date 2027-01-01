import base64
import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from video_factory.config import OPENRELAY_BASE_URL, OPENROUTER_BASE_URL, Settings
from video_factory.errors import InputError, ModerationError, ProviderError
from video_factory.providers import http, mock, video
from video_factory.providers.video import RemoteJob, VideoRequest

CATALOGUE = json.loads((Path(__file__).parent / "fixtures" / "openrouter_video_models.json").read_text())
MODELS = {m.id: m for m in map(video.parse_model, CATALOGUE["data"])}
JOB_ID = "gen-vid-1789480874-Ab3dEf9hIjKlMnOpQrSt"


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", openrouter_api_key="or-key-1", openrelay_api_key="relay-key-1")


@pytest.fixture
def server(monkeypatch):
    """`routes` maps "METHOD url" to a reply or a list of replies."""

    def start(routes):
        calls = []

        def handle(request):
            if str(request.url) == f"{OPENROUTER_BASE_URL}/videos/models":
                return httpx.Response(200, json=CATALOGUE)
            calls.append(request)
            reply = routes[f"{request.method} {request.url}"]
            return reply.pop(0) if isinstance(reply, list) else reply

        monkeypatch.setattr(http, "transport", httpx.MockTransport(handle))
        monkeypatch.setattr(http, "pause", lambda seconds, tick: None)
        monkeypatch.setattr(video, "pause", lambda seconds, tick: None)
        return calls

    return start


@pytest.fixture
def picture(tmp_path):
    path = tmp_path / "frame.png"
    Image.new("RGB", (90, 160), "red").save(path)
    return path


def ask(model="alibaba/wan-3.0", **kw):
    return VideoRequest(**{"model": model, "prompt": "a fox", "seconds": 5, "resolution": "720p", "aspect": "9:16", **kw})


# --- price ---
@pytest.mark.parametrize("model", MODELS.values(), ids=lambda m: m.id)
def test_every_catalogue_model_has_a_price_or_a_clear_error(model):
    for resolution in model.resolutions or ("720p",):
        for audio in (True, False):
            if model.id == "black-forest-labs/flux-video-upscale":  # priced per megapixel, cannot make clips
                with pytest.raises(ProviderError, match="price"):
                    video.price(model, 5, resolution, "9:16", audio=audio)
                continue
            for refs in (0, 1):
                assert 0.004 < video.price(model, 1, resolution, "16:9", audio=audio, image_refs=refs) < 3


@pytest.mark.parametrize(
    ("model", "seconds", "resolution", "audio", "refs", "expected"),
    [
        ("bytedance/seedance-2.5", 1, "720p", True, 0, 0.2311),
        ("bytedance/seedance-2.6", 1, "4K", True, 0, 3840 * 2160 * 24 / 1024 * 0.0000052),
        ("alibaba/wan-3.0", 5, "720p", False, 1, 0.5),
        ("google/veo-3.1", 8, "4K", True, 0, 4.8),
        ("google/veo-3.1", 8, "1080p", False, 0, 1.6),
        ("google/veo-3.1-fast", 4, "720p", False, 0, 0.32),
        ("google/veo-3.1-fast", 4, "1080p", True, 0, 0.48),
        ("google/gemini-omni-1.2-flash", 10, "720p", False, 0, 0.69504),  # always makes sound
        ("tbc/mischief-2", 5, "768p", True, 0, 0.10),
        ("black-forest-labs/flux-3-1-video", 5, "1080p", True, 0, 1.10),  # quality not chosen: the higher rate
        ("black-forest-labs/flux-3-1-video", 5, "1080p", True, 1, 1.15),
        ("x-ai/grok-imagine-video-1.5", 10, "720p", True, 1, 1.41),
        ("minimax/hailuo-3", 5, "2K", True, 2, 0.73),
        ("heygen/heygen-video-1", 10, "768p", True, 1, 0.54),
        ("meta/muse-video-2", 5, "720p", True, 0, 0.40),
        ("runway/aleph-2", 1, "720p", False, 0, 0.56),  # minimum per clip
    ],
)
def test_prices(model, seconds, resolution, audio, refs, expected):
    actual = video.price(MODELS[model], seconds, resolution, "9:16", audio=audio, image_refs=refs)
    assert actual == pytest.approx(expected, rel=0.005)


def test_unlisted_resolution_uses_the_highest_price():
    assert video.price(MODELS["alibaba/wan-3.0"], 1, "2K", "16:9", audio=False) == pytest.approx(0.2)


def test_openrelay_prices_and_durations(settings):
    model = video.get_model(settings, "openrelay/wan-2.2-i2v")
    assert video.price(model, 5, "480p", "9:16", audio=False, image_refs=1) == pytest.approx(0.15)
    assert video.price(model, 5, "720p", "9:16", audio=True) == pytest.approx(0.25)
    assert video.pick_duration(model, 2) == video.pick_duration(model, 9) == 5


def test_pick_duration():
    veo = MODELS["google/veo-3.1-lite"]  # listed as [8, 4, 6]
    assert [video.pick_duration(veo, s) for s in (1, 4, 4.2, 30)] == [4, 4, 6, 8]
    assert video.pick_duration(MODELS["bytedance/seedance-2.6"], 1) == 4  # never -1
    assert video.pick_duration(MODELS["heygen/heygen-avatar-6"], 7.2) == 8


# --- catalogue ---
def test_list_leaves_out_editors_and_includes_openrelay(settings, server):
    server({})
    ids = [m.id for m in video.list_models(settings)]
    assert "openrelay/wan-2.2-t2v" in ids and "alibaba/wan-3.0" in ids
    assert not {"runway/aleph-2", "black-forest-labs/flux-video-upscale"} & set(ids)
    with pytest.raises(InputError, match="no video model"):
        video.get_model(settings, "nobody/nothing")


# --- OpenRouter ---
def submitted(server, settings, request):
    calls = server({f"POST {OPENROUTER_BASE_URL}/videos": httpx.Response(202, json={"id": JOB_ID, "status": "pending", "polling_url": f"{OPENROUTER_BASE_URL}/videos/{JOB_ID}"})})
    job = video.submit(settings, request, "key-1")
    assert calls[0].headers["idempotency-key"] == "key-1"
    assert calls[0].headers["authorization"] == "Bearer or-key-1"
    return job, json.loads(calls[0].content)


def test_text_only_body(server, settings):
    job, body = submitted(server, settings, ask())
    assert body == {"model": "alibaba/wan-3.0", "prompt": "a fox", "generate_audio": False, "duration": 5, "resolution": "720p", "aspect_ratio": "9:16"}
    assert RemoteJob.from_json(job.to_json()) == job
    assert job.id == JOB_ID


def test_frames_are_sent_without_references(server, settings, picture):
    _, body = submitted(server, settings, ask(first_frame=picture, last_frame=picture, references=[picture]))
    assert [f["frame_type"] for f in body["frame_images"]] == ["first_frame", "last_frame"]
    assert body["frame_images"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "input_references" not in body


def test_last_frame_is_left_out_when_not_advertised(server, settings, picture):
    _, body = submitted(server, settings, ask("alibaba/happyhorse-1.1", first_frame=picture, last_frame=picture))
    assert [f["frame_type"] for f in body["frame_images"]] == ["first_frame"]
    assert body["generate_audio"] is True  # this model has no sound switch, and False would match no endpoint


def test_first_frame_becomes_a_reference_when_frames_are_not_supported(server, settings, picture):
    _, body = submitted(server, settings, ask("meta/muse-video-2", first_frame=picture))
    assert len(body["input_references"]) == 1 and "frame_images" not in body
    assert body["prompt"] == video.OPENING + "a fox"
    _, body = submitted(server, settings, ask("meta/muse-video-2", first_frame=picture, references=[picture]))
    assert len(body["input_references"]) == 2 and body["prompt"] == video.OPENING + video.SHEETS + "a fox"


def test_lipsync_sends_the_sound(server, settings, picture, tmp_path):
    sound = tmp_path / "line.mp3"
    sound.write_bytes(b"mp3")
    _, body = submitted(server, settings, ask("heygen/heygen-video-1", resolution="768p", first_frame=picture, audio=sound))
    assert [r["type"] for r in body["input_references"]] == ["image_url", "audio_url"]
    assert body["input_references"][1]["audio_url"]["url"] == "data:audio/mpeg;base64," + base64.b64encode(b"mp3").decode()
    with pytest.raises(InputError, match="lip-sync"):
        video.submit(settings, ask(audio=sound), "k")


def test_impossible_requests_stop_before_paying(server, settings):
    calls = server({})
    for request in (ask(resolution="4K"), ask(seconds=99), ask("tbc/mischief-1", resolution="720p")):
        with pytest.raises(InputError):
            video.submit(settings, request, "k")
    assert calls == []


def test_unsupported_aspect_is_left_to_the_editor(server, settings):
    _, body = submitted(server, settings, ask("google/veo-3.1", aspect="1:1", seconds=4))
    assert body["aspect_ratio"] == "16:9"


def test_big_pictures_are_made_smaller(tmp_path):
    path = tmp_path / "big.png"
    Image.effect_noise((3000, 2000), 90).save(path)
    head, data = video.data_url(path).split(",", 1)
    raw = base64.b64decode(data)
    assert head == "data:image/jpeg;base64" and len(raw) < 2_500_000
    assert max(Image.open(io.BytesIO(raw)).size) == 1920
    assert video.data_url(path) == f"{head},{data}"


def finished(**kw):
    return httpx.Response(200, json={"id": JOB_ID, "status": "completed", "polling_url": "x", "usage": {"cost": 0.47}, **kw})


def waiting_job(**kw):
    return RemoteJob(**{"service": "openrouter", "id": JOB_ID, "model": "m", "polling_url": f"{OPENROUTER_BASE_URL}/videos/{JOB_ID}", **kw})


def test_wait_polls_downloads_and_returns_the_real_cost(server, settings, tmp_path):
    poll, content = f"GET {OPENROUTER_BASE_URL}/videos/{JOB_ID}", f"{OPENROUTER_BASE_URL}/videos/{JOB_ID}/content?index=0"
    pending = httpx.Response(200, json={"id": JOB_ID, "status": "pending", "polling_url": "x"})
    outage = [httpx.Response(500) for _ in range(http.ATTEMPTS)]
    calls = server({poll: [pending, *outage, finished(unsigned_urls=[content])], f"GET {content}": httpx.Response(200, content=b"film")})
    assert video.wait(settings, waiting_job(), tmp_path / "a.mp4", lambda: None) == 0.47
    assert (tmp_path / "a.mp4").read_bytes() == b"film"
    assert calls[-1].headers["authorization"] == "Bearer or-key-1"


def test_signed_link_is_the_fallback_and_never_gets_the_key(server, settings, tmp_path):
    base = f"{OPENROUTER_BASE_URL}/videos"
    calls = server(
        {
            f"GET {base}/{JOB_ID}": finished(unsigned_urls=["https://evil.example/x"], urls=[f"{base}/media/token"]),
            f"GET {base}/{JOB_ID}/content": httpx.Response(410),
            f"GET {base}/media/token": httpx.Response(302, headers={"location": "https://storage.example/f"}),
            "GET https://storage.example/f": httpx.Response(200, content=b"film"),
        }
    )
    video.wait(settings, waiting_job(polling_url="https://evil.example/steal"), tmp_path / "a.mp4", lambda: None)
    assert "evil.example" not in {c.url.host for c in calls}
    assert all("authorization" not in c.headers for c in calls[-2:])


def test_failed_jobs(server, settings, tmp_path):
    poll = f"GET {OPENROUTER_BASE_URL}/videos/{JOB_ID}"
    for text, kind in (("Generated video rejected by content moderation.", ModerationError), ("GPU exploded", video.ClipFailed)):
        server({poll: httpx.Response(200, json={"id": JOB_ID, "status": "failed", "error": text})})
        with pytest.raises(ProviderError, match=text) as error:
            video.wait(settings, waiting_job(), tmp_path / "a.mp4", lambda: None)
        assert type(error.value) is kind


# --- OpenRelay ---
def relay_routes(**final):
    job = {"id": "video_3f", "status": "queued", "error": None, "cost_nano_usd": None}
    base = f"{OPENRELAY_BASE_URL}/videos"
    return {
        f"POST {base}": httpx.Response(200, json=job),
        f"GET {base}/video_3f": [httpx.Response(200, json=job), httpx.Response(200, json=job | final)],
        f"GET {base}/video_3f/content": httpx.Response(200, content=b"film"),
    }


def test_openrelay_round_trip(server, settings, picture, tmp_path):
    calls = server(relay_routes(status="completed", cost_nano_usd=250_000_000))
    request = ask("openrelay/wan-2.2-t2v", first_frame=picture, last_frame=picture, references=[picture], seed=4)
    job = video.submit(settings, request, "key-2")
    body = json.loads(calls[0].content)
    assert set(body) == {"model", "prompt", "seconds", "size", "seed", "input_reference"}
    assert (body["model"], body["seconds"], body["size"]) == ("openrelay/wan-2.2-i2v", 5, "720x1280")
    assert calls[0].headers["idempotency-key"] == "key-2"
    assert video.wait(settings, job, tmp_path / "a.mp4", lambda: None) == 0.25
    assert {c.headers["authorization"] for c in calls} == {"Bearer relay-key-1"}


def test_openrelay_without_a_picture_uses_the_text_model(server, settings):
    calls = server(relay_routes())
    video.submit(settings, ask("openrelay/wan-2.2-i2v", aspect="1:1", resolution="480p"), "k")
    assert json.loads(calls[0].content) == {"model": "openrelay/wan-2.2-t2v", "prompt": "a fox", "seconds": 5, "size": "832x480"}


@pytest.mark.parametrize(
    ("status", "code", "kind", "retryable"),
    [
        ("failed", "content_policy_violation", ModerationError, False),
        ("failed", "internal_error", video.ClipFailed, False),
        ("expired", "expired", video.JobExpired, True),
    ],
)
def test_openrelay_failures(server, settings, tmp_path, status, code, kind, retryable):
    server(relay_routes(status=status, error={"code": code, "message": "because"}))
    job = RemoteJob("openrelay", "video_3f", "openrelay/wan-2.2-t2v")
    with pytest.raises(ProviderError) as error:
        video.wait(settings, job, tmp_path / "a.mp4", lambda: None)
    assert type(error.value) is kind and error.value.retryable is retryable


def test_openrelay_permission_and_balance_messages(server, settings):
    for status, code, words in ((403, "permission_denied", "videos.write"), (402, "insufficient_balance", "Top it up")):
        reply = httpx.Response(status, json={"error": {"message": "no", "type": "x", "code": code}})
        server({f"POST {OPENRELAY_BASE_URL}/videos": reply})
        with pytest.raises(ProviderError, match=words):
            video.submit(settings, ask("openrelay/wan-2.2-t2v"), "k")


# --- practice mode ---
def test_mock_clip(tmp_path, monkeypatch):
    monkeypatch.setattr(http, "transport", httpx.MockTransport(lambda r: pytest.fail("network used")))
    settings = Settings(data_dir=tmp_path, mock=True)
    model = video.get_model(settings, settings.video_model_standard)
    job = video.submit(settings, ask(model.id, seconds=4, resolution="720p", generate_audio=True), "k")
    ticks = []
    out = tmp_path / "a.mp4"
    assert video.wait(settings, RemoteJob.from_json(job.to_json()), out, lambda: ticks.append(1)) == 0.0
    assert mock.duration(out, lambda: None) == pytest.approx(4, abs=0.1)
    assert video.get_model(settings, "someone/else").id == "someone/else"
