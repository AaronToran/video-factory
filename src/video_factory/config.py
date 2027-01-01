"""Settings, read from the environment and from the project's .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .errors import ConfigError

ROOT = Path(__file__).resolve().parents[2]
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
ELEVENLABS_BASE_URL = "https://api.elevenlabs.io"
OPENRELAY_BASE_URL = "https://inference.openrelay.inc/v1"
MAX_DURATION_SECONDS = 15 * 60


def read_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=value lines. Quotes are stripped, nothing is expanded or executed."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    openrouter_api_key: str = field(default="", repr=False)
    elevenlabs_api_key: str = field(default="", repr=False)
    openrelay_api_key: str = field(default="", repr=False)
    llm_provider: str = "openrouter"
    llm_model: str = "anthropic/claude-sonnet-5.6"
    claude_code_model: str = "sonnet"
    video_model_draft: str = "openrelay/wan-2.2-i2v"
    video_model_standard: str = "alibaba/wan-3.0"
    video_model_premium: str = "bytedance/seedance-2.6"
    image_model: str = "google/gemini-nano-banana-3"
    tts_model: str = "eleven_v4"
    music_model: str = "music_v2_5"
    sfx_model: str = "eleven_text_to_sound_v3"
    stt_model: str = "scribe_v3"
    default_voice_id: str = "JBFqnCBsd6RMkjVDRZzb"
    max_project_usd: float = 120.0
    max_daily_usd: float = 150.0
    max_script_usd: float = 3.0
    concurrency: int = 3
    videos_at_once: int = 3
    # The user's own footage, for visuals="footage". Only read, never written to.
    footage_dir: Path | None = None
    quality_check: str = "fix"
    mock: bool = False

    def video_model(self, quality: str) -> str:
        return {
            "draft": self.video_model_draft,
            "standard": self.video_model_standard,
            "premium": self.video_model_premium,
        }[quality]

    def secrets(self) -> list[str]:
        return [s for s in (self.openrouter_api_key, self.elevenlabs_api_key, self.openrelay_api_key) if s]


def _number(values: dict[str, str], key: str, default: float, low: float, high: float) -> float:
    raw = values.get(key, "")
    if raw == "":
        return default
    try:
        number = float(raw)
    except ValueError:
        raise ConfigError(f"{key} in .env must be a number, not {raw!r}.") from None
    if not low <= number <= high:
        raise ConfigError(f"{key} in .env must be between {low:g} and {high:g}.")
    return number


def _choice(values: dict[str, str], key: str, default: str, allowed: tuple[str, ...]) -> str:
    value = values.get(key) or default
    if value not in allowed:
        raise ConfigError(f"{key} in .env must be one of: {', '.join(allowed)}.")
    return value


def load_settings(env_file: Path | None = None) -> Settings:
    """Real environment variables win over .env. Read fresh each time so edited keys take effect."""
    values = read_env_file(env_file or Path(os.environ.get("VF_ENV_FILE") or ROOT / ".env"))
    values.update({k: v for k, v in os.environ.items() if v != ""})
    d = Settings(data_dir=ROOT / "data")
    data_dir = Path(values["VF_DATA_DIR"]).expanduser() if values.get("VF_DATA_DIR") else d.data_dir
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    return Settings(
        data_dir=data_dir,
        openrouter_api_key=values.get("OPENROUTER_API_KEY", ""),
        elevenlabs_api_key=values.get("ELEVENLABS_API_KEY", ""),
        openrelay_api_key=values.get("OPENRELAY_API_KEY", ""),
        llm_provider=_choice(values, "VF_LLM_PROVIDER", d.llm_provider, ("openrouter", "claude_code")),
        llm_model=values.get("VF_LLM_MODEL") or d.llm_model,
        claude_code_model=values.get("VF_CLAUDE_CODE_MODEL") or d.claude_code_model,
        video_model_draft=values.get("VF_VIDEO_MODEL_DRAFT") or d.video_model_draft,
        video_model_standard=values.get("VF_VIDEO_MODEL_STANDARD") or d.video_model_standard,
        video_model_premium=values.get("VF_VIDEO_MODEL_PREMIUM") or d.video_model_premium,
        image_model=values.get("VF_IMAGE_MODEL") or d.image_model,
        tts_model=values.get("VF_TTS_MODEL") or d.tts_model,
        music_model=values.get("VF_MUSIC_MODEL") or d.music_model,
        sfx_model=values.get("VF_SFX_MODEL") or d.sfx_model,
        stt_model=values.get("VF_STT_MODEL") or d.stt_model,
        default_voice_id=values.get("VF_DEFAULT_VOICE_ID") or d.default_voice_id,
        max_project_usd=_number(values, "VF_MAX_PROJECT_USD", d.max_project_usd, 0, 100_000),
        max_daily_usd=_number(values, "VF_MAX_DAILY_USD", d.max_daily_usd, 0, 100_000),
        max_script_usd=_number(values, "VF_MAX_SCRIPT_USD", d.max_script_usd, 0, 1000),
        concurrency=int(_number(values, "VF_CONCURRENCY", d.concurrency, 1, 16)),
        videos_at_once=int(_number(values, "VF_VIDEOS_AT_ONCE", d.videos_at_once, 1, 16)),
        footage_dir=Path(values["VF_FOOTAGE_DIR"]).expanduser().absolute() if values.get("VF_FOOTAGE_DIR") else None,
        quality_check=_choice(values, "VF_QUALITY_CHECK", d.quality_check, ("fix", "report", "off")),
        mock=(values.get("VF_MOCK", "0").lower() in ("1", "true", "yes", "on")),
    )
