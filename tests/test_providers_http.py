import json

import httpx
import pytest

from video_factory.config import OPENROUTER_BASE_URL, Settings
from video_factory.errors import Cancelled, ConfigError, ModerationError, ProviderError
from video_factory.providers import http
from video_factory.providers.http import Http

URL = f"{OPENROUTER_BASE_URL}/images"
KEY = "sk-or-secret-123"


@pytest.fixture
def server(monkeypatch, tmp_path):
    """Answers requests from a list; an exception in the list is raised instead."""

    def start(*replies):
        calls, waits, queue = [], [], list(replies)

        def handle(request):
            calls.append(request)
            reply = queue.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        monkeypatch.setattr(http, "transport", httpx.MockTransport(handle))
        monkeypatch.setattr(http, "pause", lambda seconds, tick: waits.append(seconds))
        return Http(Settings(data_dir=tmp_path, openrouter_api_key=KEY)), calls, waits

    return start


def test_post_without_key_is_not_repeated_after_a_broken_connection(server):
    client, calls, _ = server(httpx.ReadTimeout("slow"))
    with pytest.raises(ProviderError, match="not known whether") as error:
        client.request("POST", URL, json={})
    assert len(calls) == 1 and not error.value.retryable


@pytest.mark.parametrize("status", [500, 502, 504, 409])
def test_post_without_key_is_not_repeated_after_server_errors(server, status):
    client, calls, _ = server(httpx.Response(status))
    with pytest.raises(ProviderError):
        client.request("POST", URL, json={})
    assert len(calls) == 1


@pytest.mark.parametrize("first", [httpx.ConnectError("no"), httpx.Response(429), httpx.Response(503)])
def test_post_without_key_is_repeated_when_nothing_happened(server, first):
    client, calls, _ = server(first, httpx.Response(200, json={"ok": 1}))
    assert client.request("POST", URL, json={}) == {"ok": 1}
    assert len(calls) == 2


def test_idempotent_post_is_repeated_with_the_same_key_and_body(server):
    client, calls, _ = server(httpx.ReadTimeout("x"), httpx.Response(502), httpx.Response(409), httpx.Response(202, json={"id": "a"}))
    client.request("POST", URL, json={"a": 1}, idempotency_key="k1")
    assert [c.headers["idempotency-key"] for c in calls] == ["k1"] * 4
    assert len({c.content for c in calls}) == 1


def test_retry_after_is_respected(server):
    client, _, waits = server(httpx.Response(429, headers={"retry-after": "7"}), httpx.Response(200, json={}))
    client.request("GET", URL)
    assert waits == [7]


def test_low_balance_waits_only_when_told_to(server):
    client, calls, _ = server(httpx.Response(402, json={"error": {"code": 402, "message": "no credits"}}))
    with pytest.raises(ProviderError, match="balance is too low.*no credits"):
        client.request("POST", URL, json={})
    client, calls, _ = server(httpx.Response(402, headers={"retry-after": "1"}), httpx.Response(200, json={}))
    client.request("POST", URL, json={})
    assert len(calls) == 2


def test_refusal_is_reported_with_its_reason_and_not_repeated(server):
    body = {"error": {"code": 403, "message": "Your input was flagged", "metadata": {"reasons": ["violence"]}}}
    client, calls, _ = server(httpx.Response(403, json=body))
    with pytest.raises(ModerationError, match="flagged.*violence"):
        client.request("POST", URL, json={}, idempotency_key="k")
    assert len(calls) == 1


def test_moderation_outage_is_not_a_refusal(server):
    busy = httpx.Response(503, json={"error": {"message": "Moderation is temporarily unavailable"}})
    client, calls, _ = server(busy, httpx.Response(200, json={}))
    client.request("POST", URL, json={})
    assert len(calls) == 2


def test_errors_never_contain_a_key(server):
    client, _, _ = server(httpx.Response(400, json={"error": {"message": f"bad {KEY} and Bearer other-token"}}))
    with pytest.raises(ProviderError) as error:
        client.request("POST", URL, json={})
    assert KEY not in str(error.value) and "other-token" not in str(error.value)


def test_key_only_goes_to_its_own_origin(server):
    client, calls, _ = server(httpx.Response(200, json={}))
    for url in ("https://evil.example/api/v1/x", "https://openrouter.ai.evil.example/x", "https://openrouter.ai:444/x", "http://openrouter.ai/x"):
        with pytest.raises(ProviderError):
            client.request("GET", url)
    assert calls == []
    client.request("GET", URL)
    assert calls[0].headers["authorization"] == f"Bearer {KEY}"


def test_redirects_are_not_followed_with_a_key(server):
    client, calls, _ = server(httpx.Response(302, headers={"location": "https://evil.example/"}))
    with pytest.raises(ProviderError, match="redirect"):
        client.request("GET", URL)
    assert len(calls) == 1


def test_missing_key_names_the_setting(tmp_path):
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        Http(Settings(data_dir=tmp_path)).request("GET", URL)


def test_broken_download_leaves_no_file(server, tmp_path):
    def broken():
        yield b"half"
        raise httpx.ReadError("cut")

    replies = [httpx.Response(200, content=broken()), httpx.Response(200, content=b"whole")]
    client, _, _ = server(*replies)
    out = tmp_path / "clips" / "a.mp4"
    client.request("GET", URL, out=out)
    assert out.read_bytes() == b"whole"
    assert [p.name for p in out.parent.iterdir()] == ["a.mp4"]


def test_cancel_stops_a_slow_request(monkeypatch, tmp_path):
    import threading
    import time

    release = threading.Event()
    monkeypatch.setattr(http, "transport", httpx.MockTransport(lambda r: release.wait(30) and httpx.Response(200)))
    ticks = []

    def tick():
        ticks.append(1)
        if len(ticks) == 3:
            raise Cancelled("stop")

    started = time.monotonic()
    with pytest.raises(Cancelled):
        Http(Settings(data_dir=tmp_path, openrouter_api_key=KEY)).request("GET", URL, tick=tick)
    release.set()
    assert time.monotonic() - started < 10


def test_cache_is_used_while_fresh_and_when_offline(server, tmp_path):
    import os

    client, calls, _ = server(httpx.Response(200, json={"data": [1]}), httpx.ConnectError("x"), httpx.ConnectError("x"))
    assert client.cached("list", URL) == {"data": [1]}
    assert client.cached("list", URL) == {"data": [1]}
    assert len(calls) == 1 and "authorization" not in calls[0].headers
    os.utime(tmp_path / "cache" / "list.json", (0, 0))
    assert client.cached("list", URL) == {"data": [1]}
    assert len(calls) == 3


def test_elevenlabs_error_shapes(server):
    detail = {"type": "validation_error", "code": "invalid_parameters", "message": "The setting is wrong"}
    for body, text in (({"detail": detail}, "The setting is wrong"), ({"detail": [{"loc": ["body", "text"], "msg": "field required"}]}, "body.text: field required")):
        client, _, _ = server(httpx.Response(422, content=json.dumps(body)))
        with pytest.raises(ProviderError, match=text) as error:
            client.request("POST", URL, json={})
        assert not isinstance(error.value, ModerationError)
