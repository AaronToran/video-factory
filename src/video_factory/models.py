"""The shared data format. A project is one JSON file made of these."""

from __future__ import annotations

import re
import time
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import MAX_DURATION_SECONDS

Mode = Literal["original", "film_commentary", "fan_crossover"]
Quality = Literal["draft", "standard", "premium"]
Aspect = Literal["9:16", "16:9", "1:1"]
Visual = Literal["ai_video", "still", "motion_graphics", "explainer", "source_clip"]
Visuals = Literal["auto", "explainer", "ai_video", "mixed", "stills", "motion_graphics", "footage"]
Slug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,39}$")]

SIZES: dict[str, tuple[int, int]] = {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080)}
FPS = 30


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Character(Model):
    id: Slug
    name: str = Field(min_length=1, max_length=80)
    look: str = Field(min_length=1, max_length=1500, description="Fixed physical appearance and outfit")
    voice_id: str | None = Field(None, pattern=r"^[A-Za-z0-9]{8,64}$", description="ElevenLabs voice id")
    reference_images: list[str] = Field(
        default_factory=list, max_length=6, description="Absolute image paths"
    )


class Line(Model):
    speaker: str = Field("narrator", description="'narrator' or a character id")
    text: str = Field(min_length=1, max_length=3000)
    direction: str = Field("", max_length=200, description="How to say it, e.g. 'whispered, afraid'")


class VoiceSettings(Model):
    """ElevenLabs delivery settings. Anything left out uses the voice's own default."""

    stability: float | None = Field(None, ge=0, le=1)
    similarity_boost: float | None = Field(None, ge=0, le=1)
    style: float | None = Field(None, ge=0, le=1)
    speed: float | None = Field(None, ge=0.7, le=1.2)


class Shot(Model):
    id: Slug
    visual: Visual
    duration: float = Field(gt=0, le=60, description="Planned seconds; stretched if speech is longer")
    prompt: str = Field("", max_length=4000, description="What is seen (the picture)")
    motion: str = Field("", max_length=1500, description="What moves, and the camera move")
    characters: list[str] = Field(default_factory=list, max_length=6)
    lines: list[Line] = Field(default_factory=list, max_length=12)
    sfx: str = Field("", max_length=400, description="Sound effect to generate, or empty")
    on_screen_text: str = Field("", max_length=200)
    source_start: float | None = Field(None, ge=0, description="source_clip only: start second in the source")
    source: str = Field(
        "", max_length=40, description="source_clip only: id of a file in the footage archive. Empty: the film in source_media"
    )
    transition: Literal["cut", "fade"] = "cut"
    continue_from_previous: bool = Field(
        True,
        description="ai_video only: start from the last picture of the generated shot before it, so that the film flows on. "
        "False starts from a new picture, for a change of place or time",
    )

    @model_validator(mode="after")
    def _check(self) -> Shot:
        if self.visual == "source_clip" and self.source_start is None:
            raise ValueError(f"shot {self.id}: source_clip needs source_start")
        if self.visual != "source_clip" and not self.prompt.strip():
            raise ValueError(f"shot {self.id}: prompt is empty")
        return self


class Script(Model):
    title: str = Field(min_length=1, max_length=100)
    logline: str = Field("", max_length=600)
    style: str = Field("", max_length=1500, description="Look applied to every picture")
    music: str = Field("", max_length=1500, description="Music brief, or empty for none")
    explainer_style: str = Field(
        "", max_length=60, description="Only for a video that explains a topic: the style its explainer shots are drawn in"
    )
    characters: list[Character] = Field(default_factory=list, max_length=12)
    shots: list[Shot] = Field(min_length=1, max_length=400)
    description: str = Field("", max_length=3000, description="Caption for the upload page")
    hashtags: list[str] = Field(default_factory=list, max_length=15)

    @model_validator(mode="after")
    def _check(self) -> Script:
        ids = [s.id for s in self.shots]
        if len(set(ids)) != len(ids):
            raise ValueError("shot ids must be unique")
        cast = [c.id for c in self.characters]
        if len(set(cast)) != len(cast):
            raise ValueError("character ids must be unique")
        known = set(cast)
        for shot in self.shots:
            for cid in shot.characters:
                if cid not in known:
                    raise ValueError(f"shot {shot.id}: unknown character {cid!r}")
            for line in shot.lines:
                if line.speaker != "narrator" and line.speaker not in known:
                    raise ValueError(f"shot {shot.id}: unknown speaker {line.speaker!r}")
        if self.planned_seconds > MAX_DURATION_SECONDS + 0.5:
            raise ValueError(f"script is {self.planned_seconds:.0f}s; the limit is {MAX_DURATION_SECONDS}s")
        return self

    @property
    def planned_seconds(self) -> float:
        return sum(s.duration for s in self.shots)


class Brief(Model):
    """What the caller asked for."""

    idea: str = Field(min_length=3, max_length=8000)
    mode: Mode = "original"
    duration_seconds: float = Field(45, ge=5, le=MAX_DURATION_SECONDS)
    aspect: Aspect = "9:16"
    quality: Quality = "standard"
    style: str = Field("", max_length=1500)
    music: str = Field("", max_length=1500, description="Music brief; 'none' for no music")
    language: str = Field("en", pattern=r"^[a-z]{2}$")
    voice_id: str | None = Field(None, pattern=r"^[A-Za-z0-9]{8,64}$")
    voice_source: Literal["elevenlabs", "caller"] = Field(
        "elevenlabs", description="'caller': the calling AI records the lines itself and sends them in"
    )
    voice_settings: VoiceSettings = Field(default_factory=VoiceSettings)
    visuals: Visuals = Field(
        "auto", description="auto: explainer when the video explains a topic, otherwise mixed"
    )
    captions: bool = True
    speech: bool = Field(True, description="False for a video with no spoken words")
    lipsync: bool = Field(False, description="Try to match mouths to speech on single-speaker shots")
    music_file: str | None = Field(None, description="Absolute path to the user's own music, used instead")
    source_media: str | None = Field(None, description="Absolute path to a film file, for film_commentary")
    footage_from: str = Field("", max_length=300, description="Use only archive files whose folders or name contain these words")
    reference_media: str | None = Field(None, description="Absolute path to a video whose pacing and structure to follow")
    research: Literal["auto", "on", "off"] = "auto"
    characters: list[Character] = Field(default_factory=list, max_length=12)
    rights_note: str = Field("", max_length=500, description="Why the user may use this material")

    @field_validator("source_media", "music_file", "reference_media")
    @classmethod
    def _no_url(cls, value: str | None) -> str | None:
        if value and re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
            raise ValueError("must be a file on this computer, not a link")
        return value

    @model_validator(mode="after")
    def _check(self) -> Brief:
        if self.mode == "film_commentary" and not self.source_media:
            raise ValueError("film_commentary needs source_media, a video file on this computer")
        return self


class Word(Model):
    text: str
    start: float
    end: float


class CostLine(Model):
    item: str
    usd: float
    detail: str = ""


class Estimate(Model):
    lines: list[CostLine]
    total_usd: float
    notes: list[str] = Field(default_factory=list)


class Fact(Model):
    fact: str = Field(min_length=1, max_length=600)
    source: str = Field(max_length=200, description="Name of the page or organisation")
    url: str = Field(max_length=1000)


class Research(Model):
    """What was found on the web before the script was written."""

    states_facts: bool = Field(description="False for a story, joke, fight or mood piece that claims nothing about the real world")
    facts: list[Fact] = Field(default_factory=list, max_length=40)
    beware: list[str] = Field(default_factory=list, max_length=10, description="Common mistakes and points on which sources disagree")


class Beat(Model):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    does: str = Field(max_length=500, description="What this part does for the viewer and how, without naming its subject")


class Recipe(Model):
    """How a video the user likes is built, so that another subject can be told the same way."""

    hook: str = Field(max_length=600)
    beats: list[Beat] = Field(min_length=1, max_length=30)
    look: str = Field(max_length=1200, description="Kind of pictures, framing, colour, movement")
    words: str = Field(max_length=800, description="Who speaks, to whom, tone, sentence length, and how words relate to pictures")
    text_on_screen: str = Field("", max_length=500)
    sound: str = Field("", max_length=500)
    ending: str = Field(max_length=500)


Status = Literal["planning", "awaiting_approval", "rendering", "done", "failed", "cancelled"]


class Project(Model):
    id: str
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    status: Status = "planning"
    brief: Brief
    script: Script | None = None
    estimate: Estimate | None = None
    approved_usd: float | None = None
    # Spending agreed in advance, so the project renders without stopping to ask.
    auto_approve_usd: float | None = None
    video_model: str = ""
    resolution: str = ""
    error: str = ""
    warnings: list[str] = Field(default_factory=list)
    # Shot id -> number of the current take. Bumped to regenerate only that shot.
    takes: dict[str, int] = Field(default_factory=dict)
    # Shot id -> (planned seconds, final seconds) once rendered, so that changing one shot leaves the others alone.
    lengths: dict[str, tuple[float, float]] = Field(default_factory=dict)
    research: Research | None = None
    # What the last look at the finished video found and did.
    quality: list[str] = Field(default_factory=list)
    # Practice projects stay practice, whichever worker picks them up.
    mock: bool = False
    output: str | None = None
    output_seconds: float | None = None
