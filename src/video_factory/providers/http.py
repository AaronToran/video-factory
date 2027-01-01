"""All network traffic goes through here: keys, retries, cancelling, and safe error messages."""

from __future__ import annotations

import json as jsonlib
import os
import random
import re
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from ..config import ELEVENLABS_BASE_URL, OPENRELAY_BASE_URL, OPENROUTER_BASE_URL, Settings
from ..errors import ConfigError, ModerationError, ProviderError
from .local import Tick, no_tick, temp_beside, write_file

ATTEMPTS = 8
MAX_BACKOFF = 60.0
MAX_RETRY_AFTER = 300.0
CACHE_SECONDS = 6 * 3600

# Tests replace this with httpx.MockTransport.
transport: httpx.BaseTransport | None = None


@dataclass(frozen=True)
class Service:
    name: str
    base_url: str
    setting: str
    env: str
    top_up: str


SERVICES = (
    Service("OpenRouter", OPENROUTER_BASE_URL, "openrouter_api_key", "OPENROUTER_API_KEY", "https://openrouter.ai/credits"),
    Service("OpenRelay", OPENRELAY_BASE_URL, "openrelay_api_key", "OPENRELAY_API_KEY", "https://app.openrelay.inc"),
    Service("ElevenLabs", ELEVENLABS_BASE_URL, "elevenlabs_api_key", "ELEVENLABS_API_KEY", "https://elevenlabs.io"),
)


def _origin(url: str) -> tuple[str, str | None, int | None]:
    parts = urlsplit(url)
    return parts.scheme, parts.hostname, parts.port


def same_origin(url: str, base: str) -> bool:
    return _origin(url) == _origin(base)


@dataclass
class _Reply:
    status: int
    headers: httpx.Headers
    body: bytes


class Http:
    def __init__(self, settings: Settings):
        self.settings = settings

    def request(
        self,
        method: str,
        url: str,
        *,
        json: Any = None,
        params: dict[str, Any] | None = None,
        data: dict[str, str] | None = None,
        files: dict[str, Path] | None = None,
        out: Path | None = None,
        auth: bool = True,
        idempotency_key: str | None = None,
        tick: Tick = no_tick,
        timeout: float = 120,
        attempts: int = ATTEMPTS,
    ) -> Any:
        """Return the decoded JSON answer, or write the body to `out` and return None.

        A POST without an idempotency key is assumed to cost money, so it is sent again only when the
        service certainly did not do the work: no connection, 429, or "unavailable" (503, 529).
        The key is only ever attached to a request for the service's own origin.
        """
        service = next((s for s in SERVICES if same_origin(url, s.base_url)), None)
        name = service.name if service else "The download server"
        if urlsplit(url).scheme != "https":
            raise ProviderError(f"{name} gave a link that is not https, so it was not used.")
        headers = {"User-Agent": "video-factory/1.0"}
        if auth:
            headers |= self._auth_headers(service)
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        repeatable = method == "GET" or idempotency_key is not None

        def send(stop: threading.Event) -> _Reply:
            limits = httpx.Timeout(timeout, connect=20)
            with ExitStack() as stack:
                # Links that carry their own signature redirect to storage. With a key, never follow.
                client = stack.enter_context(
                    httpx.Client(transport=transport, timeout=limits, follow_redirects=not auth)
                )
                parts = {k: (p.name, stack.enter_context(p.open("rb"))) for k, p in (files or {}).items()}
                reply = stack.enter_context(
                    client.stream(method, url, json=json, params=params, data=data, files=parts or None, headers=headers)
                )
                if out is None or reply.status_code != 200:
                    return _Reply(reply.status_code, reply.headers, reply.read())
                part = temp_beside(out)
                try:
                    with part.open("wb") as handle:
                        for chunk in reply.iter_bytes(1 << 18):
                            if stop.is_set():
                                return _Reply(0, reply.headers, b"")
                            handle.write(chunk)
                    if part.stat().st_size == 0:
                        raise httpx.ReadError("empty file")
                    if not stop.is_set():
                        os.replace(part, out)
                finally:
                    part.unlink(missing_ok=True)
                return _Reply(200, reply.headers, b"")

        may_have_arrived = False
        for attempt in range(1, attempts + 1):
            last = attempt == attempts
            try:
                reply = _in_background(send, tick)
            except httpx.TransportError as error:
                unsent = isinstance(error, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout)
                if not unsent and not repeatable:
                    raise ProviderError(
                        f"The connection to {name} broke while it was working, so it is not known whether the "
                        "request went through or was charged. It was not sent again automatically."
                    ) from None
                may_have_arrived |= not unsent
                if last:
                    raise ProviderError(
                        f"{name} could not be reached. Check the internet connection.",
                        retryable=True,
                        unsent=not may_have_arrived,
                    ) from None
                pause(_backoff(attempt), tick)
                continue

            if 200 <= reply.status < 300:
                return None if out is not None else self._decode(reply, name)
            error = self._error(reply, service, name)
            if isinstance(error, ModerationError) or not _worth_repeating(reply, repeatable):
                raise error
            wait = _retry_after(reply.headers)
            error.retryable = True
            if last or (wait or 0) > MAX_RETRY_AFTER:
                raise error
            pause(wait if wait is not None else _backoff(attempt), tick)
        raise AssertionError("unreachable")

    def cached(self, name: str, url: str, *, tick: Tick = no_tick) -> Any:
        """A public list, kept on disk for six hours; an old copy is better than none when offline."""
        path = self.settings.data_dir / "cache" / f"{name}.json"
        old = None
        try:
            old = jsonlib.loads(path.read_text(encoding="utf-8"))
            if time.time() - path.stat().st_mtime < CACHE_SECONDS:
                return old
        except (OSError, ValueError):
            pass
        try:
            fresh = self.request("GET", url, auth=False, tick=tick, timeout=30, attempts=2)
            if not isinstance(fresh, dict) or not fresh.get("data"):
                raise ProviderError("The list of models came back empty.", retryable=True)
        except ProviderError:
            if old is None:
                raise
            return old
        write_file(path, jsonlib.dumps(fresh).encode())
        return fresh

    def scrub(self, text: str) -> str:
        for secret in self.settings.secrets():
            text = text.replace(secret, "[key]")
        text = re.sub(r"(?i)\bbearer\s+\S+", "[key]", text)
        text = re.sub(r"data:[\w/+.-]+;base64,\S+", "[file]", text)
        return text if len(text) <= 600 else text[:600] + "..."

    def _auth_headers(self, service: Service | None) -> dict[str, str]:
        if service is None:
            raise ProviderError("A link pointed to an unexpected server, so the key was not sent to it.")
        key = getattr(self.settings, service.setting)
        if not key:
            raise ConfigError(f"{service.env} is missing. Add it to the .env file in the project folder.")
        return {"xi-api-key": key} if service.name == "ElevenLabs" else {"Authorization": f"Bearer {key}"}

    def _decode(self, reply: _Reply, name: str) -> Any:
        try:
            return jsonlib.loads(reply.body)
        except ValueError:
            raise ProviderError(f"{name} sent an answer that could not be read.") from None

    def _error(self, reply: _Reply, service: Service | None, name: str) -> ProviderError:
        code, message, details = _read_error(reply.body)
        said = self.scrub(message) or "no reason given"
        status = reply.status
        if status in (400, 403, 422, 451) and is_refusal(f"{code} {message} {details}"):
            reasons = f" ({self.scrub(details)})" if details else ""
            return ModerationError(f"{name} refused this content: {said}{reasons}", status=status)
        if service and status == 401:
            text = f"{name} did not accept {service.env}. Check the key in .env. It said: {said}"
        elif service and status == 402:
            text = f"The {name} balance is too low. Top it up at {service.top_up}. It said: {said}"
        elif status == 403 and name == "OpenRelay":
            text = (
                "The OpenRelay key is not allowed to do this. It needs the videos.write and videos.read "
                f"permissions and access to the model (inference.invoke). It said: {said}"
            )
        elif 300 <= status < 400:
            text = f"{name} tried to redirect a request that carried a key, so it was stopped."
        else:
            text = f"{name} answered with error {status}: {said}"
        return ProviderError(text, status=status)


def pause(seconds: float, tick: Tick) -> None:
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        tick()
        time.sleep(min(left, 2))
    tick()


def is_refusal(text: str) -> bool:
    """Does an error say the content itself was not allowed?"""
    return bool(
        re.search(
            r"content[_ ]policy|moderat|flagged|safety[_ ](system|filter|check|polic|violation)|guardrail|prohibited|copyright|nsfw|bad_prompt"
            r"|terms of (service|use)|usage polic|(violat|against)\w*\W+(\w+\W+){0,4}(polic|terms|guideline)",
            text,
            re.IGNORECASE,
        )
    )


def _in_background(work: Callable[[threading.Event], _Reply], tick: Tick) -> _Reply:
    """Run a slow request in a thread so tick() is still called. If tick raises, the thread is abandoned."""
    done, stop = threading.Event(), threading.Event()
    result: list[Any] = []

    def target() -> None:
        try:
            result.append(work(stop))
        except BaseException as error:  # handed to the caller below
            result.append(error)
        finally:
            done.set()

    tick()
    threading.Thread(target=target, daemon=True).start()
    try:
        while not done.wait(2):
            tick()
    except BaseException:
        stop.set()
        raise
    if isinstance(result[0], BaseException):
        raise result[0]
    return result[0]


def _worth_repeating(reply: _Reply, repeatable: bool) -> bool:
    if reply.status in (429, 503, 529):
        return True
    if reply.status == 402:  # OpenRouter: running requests hold the balance; Retry-After says when to ask again
        return "retry-after" in reply.headers
    # 409: an identical submission is still being processed, or a finished video is not ready to download yet.
    return repeatable and (reply.status in (408, 409) or reply.status >= 500)


def _backoff(attempt: int) -> float:
    return min(MAX_BACKOFF, 2.0 ** (attempt - 1)) * random.uniform(0.75, 1.25)


def _retry_after(headers: httpx.Headers) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        return max(0.0, parsedate_to_datetime(raw).timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def _read_error(body: bytes) -> tuple[str, str, str]:
    """(code, message, details) from the error shapes of OpenRouter, OpenRelay and ElevenLabs."""
    try:
        data = jsonlib.loads(body)
    except ValueError:
        return "", re.sub(r"<[^>]+>|\s+", " ", body[:2000].decode("utf-8", "replace")).strip()[:300], ""
    error = (data.get("error") or data.get("detail") or data) if isinstance(data, dict) else data
    if isinstance(error, list):  # ElevenLabs validation errors: [{"loc": [...], "msg": "..."}]
        items = [e for e in error if isinstance(e, dict)]
        return "", "; ".join(f"{'.'.join(map(str, e.get('loc', [])))}: {e.get('msg', '')}" for e in items), ""
    if not isinstance(error, dict):
        return "", str(error), ""
    metadata = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
    reasons = metadata.get("reasons")
    details = ", ".join(map(str, reasons)) if isinstance(reasons, list) else ""
    code = str(error.get("code") or error.get("status") or "")
    return code, str(error.get("message") or ""), details
