"""Still pictures through OpenRouter's /images API."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image, ImageOps

from ..config import OPENROUTER_BASE_URL, Settings
from ..errors import InputError, ProviderError
from . import mock
from .http import Http
from .local import Tick, temp_beside, write_file
from .prices import image_cost

MAX_SEND_BYTES = 1_500_000


def data_url(path: Path, max_side: int = 1920) -> str:
    """The picture as a data URL. Big or unusual files become a smaller JPEG; the same file always gives the same text."""
    try:
        with Image.open(path) as image:
            kind = image.format or ""
            small = max(image.size) <= max_side and path.stat().st_size <= MAX_SEND_BYTES
            if small and kind in ("JPEG", "PNG", "WEBP") and image.getexif().get(0x0112, 1) == 1:
                return f"data:image/{kind.lower()};base64,{base64.b64encode(path.read_bytes()).decode()}"
            picture = ImageOps.exif_transpose(image).convert("RGBA")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise InputError(f"{path.name} could not be read as a picture.") from None
    picture.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    flat = Image.new("RGB", picture.size, "white")
    flat.paste(picture, mask=picture.getchannel("A"))
    buffer = io.BytesIO()
    flat.save(buffer, "JPEG", quality=90)
    return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"


def generate_image(
    settings: Settings, prompt: str, out: Path, *, aspect: str, references: list[Path], tick: Tick
) -> float:
    """Make one picture and return what it cost in dollars. The file type follows the suffix of `out`."""
    if settings.mock:
        tick()
        mock.image(prompt, out, aspect)
        return 0.0
    http = Http(settings)
    supported = _supported(http, settings.image_model, tick)
    body: dict = {"model": settings.image_model, "prompt": prompt}
    if aspect in supported.get("aspect_ratio", {}).get("values", []):
        body["aspect_ratio"] = aspect
    if "2K" in supported.get("resolution", {}).get("values", []):
        body["resolution"] = "2K"  # films are 1080 wide or high, so 1K would be blown up
    most = int(supported.get("input_references", {}).get("max") or 0)
    if references and most:
        body["input_references"] = [
            {"type": "image_url", "image_url": {"url": data_url(p)}} for p in references[: min(most, 16)]
        ]
    answer = http.request("POST", f"{OPENROUTER_BASE_URL}/images", json=body, tick=tick, timeout=300)
    try:
        raw = base64.b64decode(answer["data"][0]["b64_json"])
    except (KeyError, IndexError, TypeError, ValueError):
        raise ProviderError("The picture service answered without a picture. It may still have been charged.") from None
    _save(raw, out)
    cost = (answer.get("usage") or {}).get("cost")
    return float(cost) if cost is not None else image_cost(settings)


def _supported(http: Http, model: str, tick: Tick) -> dict:
    models = http.cached("image-models", f"{OPENROUTER_BASE_URL}/images/models", tick=tick)["data"]
    for entry in models:
        if entry.get("id") == model:
            return entry.get("supported_parameters") or {}
    raise InputError(f"OpenRouter has no picture model called {model!r}. Check VF_IMAGE_MODEL in .env.")


def _save(raw: bytes, out: Path) -> None:
    kind = {".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}.get(out.suffix.lower(), "PNG")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format == kind:
                image.verify()
                write_file(out, raw)
                return
            part = temp_beside(out)
            try:
                image.convert("RGB").save(part, kind)
                part.replace(out)
            finally:
                part.unlink(missing_ok=True)
    except (OSError, SyntaxError, ValueError):
        raise ProviderError("The picture service sent a file that is not a readable picture.") from None
