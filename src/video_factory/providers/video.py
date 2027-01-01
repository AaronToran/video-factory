"""Video clips from OpenRouter, or from OpenRelay for model ids that start with "openrelay/"."""

from __future__ import annotations

import base64
import json
import logging
import math
import re
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from urllib.parse import quote

from ..config import OPENRELAY_BASE_URL, OPENROUTER_BASE_URL, Settings
from ..errors import InputError, ModerationError, ProviderError
from . import mock
from .http import Http, is_refusal, pause, same_origin
from .images import data_url
from .local import Tick, no_tick

log = logging.getLogger(__name__)



class ClipFailed(ProviderError):
    """The service tried and could not make this clip."""


class JobExpired(ProviderError):
    """The job ended without a clip or a charge. Order it again with a new idempotency key."""


POLL_SECONDS = 12.0
MAX_WAIT_SECONDS = 90 * 60
MAX_REFERENCES = 3  # the catalogue does not publish limits; three is accepted by the models that take references
MAX_AUDIO_BYTES = 10_000_000
# For models that take a picture only as a guide, such as meta/muse-video-2, and not as an exact first frame.
OPENING = "The video opens exactly on the first reference picture, with the same framing, people and setting, and moves on from there.\n"
SHEETS = "The other reference pictures only show what the people look like. Keep their faces and clothes, and never show those pictures.\n"
# https://openrouter.ai/docs/api_reference/videos.md, "Reference URLs": the only models that take sound as a data URL.
LIPSYNC_MODELS = ("heygen/heygen-video-1", "heygen/heygen-avatar-6", "heygen/heygen-avatar-6-turbo")


@dataclass(frozen=True)
class VideoModel:
    id: str
    durations: tuple[int, ...]  # empty: the model sets the length itself (avatars follow the sound)
    resolutions: tuple[str, ...]
    aspects: tuple[str, ...]
    frames: tuple[str, ...]  # "first_frame", "last_frame"
    inputs: tuple[str, ...]  # "text", "image", "audio", "video"
    audio: bool  # makes sound
    skus: dict[str, str]
    audio_toggle: bool = False  # sound can be switched on and off
    required: tuple[str, ...] = ("text",)
    sizes: tuple[str, ...] = ()
    seed: bool = False


@dataclass(frozen=True)
class VideoRequest:
    model: str
    prompt: str
    seconds: int
    resolution: str
    aspect: str
    first_frame: Path | None = None
    last_frame: Path | None = None
    references: list[Path] = field(default_factory=list)
    generate_audio: bool = False
    audio: Path | None = None  # speech to lip-sync to; only LIPSYNC_MODELS
    seed: int | None = None


@dataclass(frozen=True)
class RemoteJob:
    """A paid job at an outside service. Save to_json() before waiting, so a restart can carry on."""

    service: str  # "openrouter", "openrelay" or "mock"
    id: str
    model: str
    polling_url: str = ""
    submitted_at: float = 0.0
    mock: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> RemoteJob:
        return cls(**json.loads(text))


# https://docs.openrelay.inc/docs/inference/videos.md, read 2026-12-29. Its live list needs a key.
RELAY_SIZES = {
    ("480p", "16:9"): "832x480",
    ("480p", "9:16"): "480x832",
    ("720p", "16:9"): "1280x720",
    ("720p", "9:16"): "720x1280",
}
RELAY_T2V, RELAY_I2V = "openrelay/wan-2.2-t2v", "openrelay/wan-2.2-i2v"


def _relay_model(model_id: str, inputs: tuple[str, ...], frames: tuple[str, ...]) -> VideoModel:
    return VideoModel(
        id=model_id,
        durations=(5,),
        resolutions=("480p", "720p"),
        aspects=("16:9", "9:16"),
        frames=frames,
        inputs=inputs,
        audio=False,
        skus={"duration_seconds_480p": "0.03", "duration_seconds_720p": "0.05"},
        required=inputs,
        sizes=tuple(RELAY_SIZES.values()),
        seed=True,
    )


RELAY_MODELS = [
    _relay_model(RELAY_T2V, ("text",), ()),
    _relay_model(RELAY_I2V, ("text", "image"), ("first_frame",)),
]


# --- catalogue ----------------------------------------------------------------------
def parse_model(entry: dict) -> VideoModel:
    """One entry of OpenRouter's GET /videos/models."""
    parameters: dict = {}
    for output in entry.get("output_modalities") or []:
        parameters |= output.get("supported_parameters") or {}
    return VideoModel(
        id=entry["id"],
        durations=tuple(sorted(d for d in entry.get("supported_durations") or [] if d > 0)),  # -1 is "automatic"
        resolutions=tuple(entry.get("supported_resolutions") or []),
        aspects=tuple(entry.get("supported_aspect_ratios") or []),
        frames=tuple(entry.get("supported_frame_images") or []),
        inputs=tuple(m["type"] for m in entry.get("input_modalities") or []),
        audio=bool(entry.get("generate_audio")),
        skus={k: str(v) for k, v in (entry.get("pricing_skus") or {}).items()},
        audio_toggle="generate_audio" in parameters,
        required=tuple(entry.get("required_input_modalities") or []),
        sizes=tuple(entry.get("supported_sizes") or []),
        seed=bool(entry.get("seed")),
    )


def list_models(settings: Settings) -> list[VideoModel]:
    """Models that can make a new clip. Upscalers and editors, which need a video to start from, are left out."""
    if settings.mock:
        return [*mock.video_models(), *RELAY_MODELS]
    data = Http(settings).cached("video-models", f"{OPENROUTER_BASE_URL}/videos/models")["data"]
    return [*(m for m in map(parse_model, data) if "video" not in m.required), *RELAY_MODELS]


def get_model(settings: Settings, model_id: str) -> VideoModel:
    # OpenRelay's models are built in, so they work even when OpenRouter's list cannot be fetched.
    models = RELAY_MODELS if model_id.startswith("openrelay/") else list_models(settings)
    for model in models:
        if model.id == model_id:
            return model
    if settings.mock and models is not RELAY_MODELS:
        return replace(models[0], id=model_id)
    raise InputError(f"There is no video model called {model_id!r}. Available: {', '.join(m.id for m in models)}.")


# --- price --------------------------------------------------------------------------
_RESOLUTION = re.compile(r"_(\d{3,4}p|[1248]k)(?=_|$)")
# Prices for things this program never asks for: video as input, extending a video, HDR, upscaling.
_NOT_USED = re.compile(r"input_video|video_input|continuation|_hdr|megapixel")


def price(
    model: VideoModel, seconds: float, resolution: str, aspect: str, *, audio: bool, image_refs: int = 0
) -> float:
    """Expected cost in dollars. Where the price list is unclear, the higher price that could apply is used.

    `image_refs` is the number of input files: first and last frame, references, and lip-sync sound.
    Some providers bill a longer minimum length that is not in their price list; the real cost comes from wait().
    """
    audio = _sound(model, audio)
    wanted = resolution.lower()
    rates: list[tuple[str | None, float]] = []  # (resolution or None for any, dollars per second)
    fees = minimum = 0.0
    for sku, raw in model.skus.items():
        try:
            value = float(raw) / (100 if "cents" in sku else 1)
        except ValueError:
            continue
        if _NOT_USED.search(sku) or ("without_audio" if audio else "with_audio") in sku:
            continue
        found = _RESOLUTION.search(sku)
        tier = found.group(1) if found else None
        if sku.startswith("minimum"):
            minimum = max(minimum, value)
        elif "image" in sku:
            fees += value * image_refs
        elif "reference" in sku and not image_refs:
            continue
        elif sku.startswith("video_tokens"):
            rates.append((tier, value * _pixels(model, tier or wanted, aspect) * 24 / 1024))
        elif "second" in sku:
            rates.append((tier, value))
        else:
            log.warning("Unknown price %s on %s was ignored.", sku, model.id)
    fitting = (
        [r for tier, r in rates if tier == wanted] or [r for tier, r in rates if tier is None] or [r for _, r in rates]
    )
    total = max(max(fitting, default=0.0) * seconds + fees, minimum)
    if not fitting or total <= 0 or not math.isfinite(total):
        raise ProviderError(f"The price of {model.id} could not be worked out, so it cannot be used safely. Choose another video model.")
    return total


def _pixels(model: VideoModel, resolution: str, aspect: str) -> float:
    """Pixels per frame: a listed size of this shape if there is one, and never less than the 16:9 picture."""
    short = {"1k": 1080, "2k": 1440, "4k": 2160, "8k": 4320}.get(resolution)
    if short is None:
        match = re.fullmatch(r"(\d{3,4})p", resolution)
        if not match:
            raise InputError(f"{resolution!r} is not a resolution.")
        short = int(match.group(1))
    area = short * short * 16 / 9
    wide, high = map(int, aspect.split(":"))
    listed = [tuple(map(int, size.split("x"))) for size in model.sizes if re.fullmatch(r"\d+x\d+", size)]
    same_shape = [w * h for w, h in listed if abs(w / h - wide / high) < 0.02 and w * h <= area * 1.1]
    return max([area, *same_shape])


def _sound(model: VideoModel, wanted: bool) -> bool:
    """Models without a switch either always or never make sound."""
    return wanted and model.audio if model.audio_toggle else model.audio


def pick_duration(model: VideoModel, wanted: float) -> int:
    if not model.durations:
        return max(1, math.ceil(wanted))
    return next((d for d in model.durations if d >= wanted - 1e-6), model.durations[-1])


def pick_aspect(model: VideoModel, wanted: str) -> str:
    """The wanted aspect, or the one the editor should crop from."""
    if not model.aspects or wanted in model.aspects:
        return wanted
    return "16:9" if "16:9" in model.aspects else model.aspects[0]


# --- submit -------------------------------------------------------------------------
def submit(settings: Settings, request: VideoRequest, idempotency_key: str, *, tick: Tick = no_tick) -> RemoteJob:
    """Order one clip. Calling again with the same key and request within 24 hours never buys a second one."""
    if request.model in (RELAY_T2V, RELAY_I2V):
        request = replace(request, model=RELAY_I2V if request.first_frame else RELAY_T2V)
    model = get_model(settings, request.model)
    resolution = next((r for r in model.resolutions if r.lower() == request.resolution.lower()), None)
    if model.resolutions and resolution is None:
        raise InputError(f"{model.id} cannot make {request.resolution}. It makes: {', '.join(model.resolutions)}.")
    if model.durations and request.seconds not in model.durations:
        raise InputError(f"{model.id} cannot make {request.seconds} s clips. It makes: {', '.join(map(str, model.durations))} s.")
    if request.audio and model.id not in LIPSYNC_MODELS:
        raise InputError(f"{model.id} cannot lip-sync to a sound file. Models that can: {', '.join(LIPSYNC_MODELS)}.")
    request = replace(request, resolution=resolution or request.resolution, aspect=pick_aspect(model, request.aspect))
    if settings.mock:
        details = {
            "label": request.prompt[:60],
            "seconds": request.seconds,
            "resolution": request.resolution,
            "aspect": request.aspect,
            "audio": bool(request.audio) or _sound(model, request.generate_audio),
        }
        return RemoteJob("mock", idempotency_key, model.id, submitted_at=time.time(), mock=details)
    relay = model.id.startswith("openrelay/")
    base = OPENRELAY_BASE_URL if relay else OPENROUTER_BASE_URL
    body = _relay_body(request) if relay else _openrouter_body(model, request)
    answer = Http(settings).request(
        "POST", f"{base}/videos", json=body, idempotency_key=idempotency_key, tick=tick, timeout=180
    )
    if not isinstance(answer, dict) or not answer.get("id"):
        raise ProviderError("The video service accepted the request but gave no job number.", retryable=True)
    return RemoteJob(
        "openrelay" if relay else "openrouter",
        str(answer["id"]),
        model.id,
        polling_url=str(answer.get("polling_url") or ""),
        submitted_at=time.time(),
    )


def _relay_body(request: VideoRequest) -> dict:
    """Any other field is refused with 400 unknown_field."""
    body = {
        "model": request.model,
        "prompt": request.prompt,
        "seconds": request.seconds,
        "size": RELAY_SIZES[request.resolution, request.aspect],
    }
    if request.seed is not None:
        body["seed"] = request.seed
    if request.first_frame:
        body["input_reference"] = data_url(request.first_frame, max_side=1280)
    return body


def _openrouter_body(model: VideoModel, request: VideoRequest) -> dict:
    body: dict = {
        "model": model.id,
        "prompt": request.prompt,
        "generate_audio": _sound(model, request.generate_audio),
    }
    if model.durations:
        body["duration"] = request.seconds
    if model.resolutions:
        body["resolution"] = request.resolution
    if model.aspects:
        body["aspect_ratio"] = request.aspect
    if request.seed is not None and model.seed:
        body["seed"] = request.seed

    # Mixing frame_images with input_references is refused by some models, so only one kind is ever sent.
    # Exact frames win: they were drawn from the references in the first place. Lip-sync sound is a
    # reference, so there the first frame goes along as a reference picture.
    wanted = {"first_frame": request.first_frame, "last_frame": request.last_frame}
    frames = [(path, kind) for kind, path in wanted.items() if path and kind in model.frames]
    if frames and not request.audio:
        body["frame_images"] = [{**_image(path), "frame_type": kind} for path, kind in frames]
        return body
    pictures = [p for p in (request.first_frame, *request.references) if p] if "image" in model.inputs else []
    if "image" in model.required and not pictures:
        raise InputError(f"{model.id} needs a picture to start from.")
    if "audio" in model.required and not request.audio:
        raise InputError(f"{model.id} needs a speech recording to follow.")
    references = [_image(path) for path in pictures[:MAX_REFERENCES]]
    if request.audio:
        references.append({"type": "audio_url", "audio_url": {"url": _audio_url(request.audio)}})
    if references:
        body["input_references"] = references
    if request.first_frame and pictures and not request.audio:
        body["prompt"] = OPENING + (SHEETS if len(references) > 1 else "") + request.prompt
    return body


def _image(path: Path) -> dict:
    return {"type": "image_url", "image_url": {"url": data_url(path)}}


def _audio_url(path: Path) -> str:
    kind = {".mp3": "mpeg", ".wav": "wav", ".m4a": "mp4"}.get(path.suffix.lower())
    if kind is None:
        raise InputError("Lip-sync sound must be an .mp3, .wav or .m4a file.")
    if path.stat().st_size > MAX_AUDIO_BYTES:
        raise InputError("The lip-sync sound file is too large (over 10 MB).")
    return f"data:audio/{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


# --- wait ---------------------------------------------------------------------------
def wait(settings: Settings, job: RemoteJob, out: Path, tick: Tick) -> float | None:
    """Wait for the job and download the clip. Returns the real cost, or None if the service did not say.

    JobExpired: nothing was charged, order again with a new idempotency key. Any other error with
    retryable=True: the clip may still be collected by calling wait() again with the same job.
    """
    if job.service == "mock":
        mock.video(out, tick=tick, **job.mock)
        return 0.0
    http = Http(settings)
    base = OPENRELAY_BASE_URL if job.service == "openrelay" else OPENROUTER_BASE_URL
    own_url = f"{base}/videos/{quote(job.id, safe='')}"
    # Regional hosts are possible; the key only goes to the configured one.
    url = job.polling_url if job.polling_url and same_origin(job.polling_url, base) else own_url
    deadline = time.monotonic() + MAX_WAIT_SECONDS
    while True:
        try:
            state = http.request("GET", url, tick=tick, timeout=60)
        except ProviderError as error:
            if not error.retryable:
                raise
            state = {}  # an outage does not stop the job, which is already paid for
        status = state.get("status")
        if status == "completed":
            break
        if status in ("failed", "cancelled", "expired"):
            raise _failure(http, job, status, state.get("error"))
        if time.monotonic() > deadline:
            raise ProviderError(f"The clip from {job.model} is still not ready after {MAX_WAIT_SECONDS // 60} minutes.", retryable=True)
        pause(POLL_SECONDS, tick)

    _download(http, state, own_url, base, out, tick)
    if job.service == "openrelay":
        nano = state.get("cost_nano_usd")
        return None if nano is None else nano / 1e9
    cost = (state.get("usage") or {}).get("cost")
    return None if cost is None else float(cost)


def _failure(http: Http, job: RemoteJob, status: str, error: object) -> ProviderError:
    code, message = "", ""
    if isinstance(error, dict):  # OpenRelay: {"code", "message"}; OpenRouter: a plain sentence
        code, message = str(error.get("code") or ""), str(error.get("message") or "")
    elif error:
        message = str(error)
    said = http.scrub(message) or "no reason given"
    if is_refusal(f"{code} {message}"):
        return ModerationError(f"{job.model} refused to make this clip: {said}")
    if job.service == "openrelay" and status == "expired":
        return JobExpired("OpenRelay had no free machine for 30 minutes, so the clip expired. Nothing was charged.", retryable=True)
    note = " Nothing was charged." if job.service == "openrelay" else ""
    return ClipFailed(f"{job.model} could not make this clip ({status}): {said}{note}")


def _download(http: Http, state: dict, own_url: str, base: str, out: Path, tick: Tick) -> None:
    if base == OPENRELAY_BASE_URL:
        links = [(f"{own_url}/content", True)]
    else:
        keyed = [u for u in state.get("unsigned_urls") or [] if same_origin(u, base)][:1]
        signed = (state.get("urls") or [])[:1]  # carry their own permission, so they never get the key
        links = [(u, True) for u in keyed or [f"{own_url}/content"]] + [(u, False) for u in signed]
    problem: ProviderError | None = None
    for link, auth in links:
        try:
            http.request("GET", link, out=out, auth=auth, tick=tick, timeout=300)
            return
        except ProviderError as error:
            problem = error
    raise ProviderError(f"The clip was made but could not be downloaded. {problem}", retryable=True)
