"""The MCP server: the tools another AI calls."""

from __future__ import annotations

import base64
import binascii
import json
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.utilities.types import Image
from pydantic import Field, ValidationError

from . import __version__, explainer, motion, reference, research
from .archive import SHEET, Archive
from .config import Settings, load_settings
from .errors import FactoryError, InputError
from .media import film, shots
from .models import (
    Aspect,
    Brief,
    Character,
    Estimate,
    Mode,
    Model,
    Project,
    Quality,
    Script,
    Visuals,
    VoiceSettings,
    Word,
)
from .pipeline import RESOLUTION, Studio
from .planner import check
from .providers import speech, video
from .store import Store
from .styles import STYLES
from .worker import approve, auto_render, ensure_worker, start_indexing

INSTRUCTIONS = """Makes finished videos (5 seconds to 15 minutes) from an idea: script, pictures, animation, voices, music,
captions and editing.

Normal flow
1. create_video. It returns at once with a project_id; the script is written in the background.
2. get_video until status is awaiting_approval. It shows the price. Show the user the price and wait for their yes.
3. render_video with the amount the user agreed to. Then call get_video every 30-60 seconds until status is done.
One-shot flow: when the user has already agreed to a spending limit, pass it as auto_approve_usd to create_video.
Never choose a spending limit yourself.

Using your own voice
Pass voice_source="caller" to create_video. Once the script is ready call get_voice_script, record every line, and send
them with submit_voice. Rendering starts after the last line if auto_approve_usd was set.

Explaining a topic
Videos that explain something (how, why, what, the history of) are made of animated explainer scenes by themselves, with no
picture or video cost. For a script of your own, give those shots visual "explainer", and set explainer_style to an id from
check_setup if you have a preference. visuals="ai_video" or "mixed" keeps explainer scenes out.

Using the user's own footage
search_footage looks through the user's indexed archive by folder names, by what is seen and by what is said. With
visuals="footage" the script writer searches it itself and cuts the video from it. In a script of your own, a shot with visual
"source_clip" takes `source` (a clip_id) and `source_start` (seconds). look_at_footage shows you a file before you use it.

Following a video the user likes
Pass reference_media, a video file on this computer. Its pacing and structure are used for the new subject; its content is not.

Facts
Videos that state facts are researched on the web first. get_video lists the sources.

Every finished video is checked before status becomes done: pictures, sound, captions. Serious faults are made again once,
inside the approved amount. `quality` and `warnings` in get_video say what was found; pass what is left on to the user.

After a render, look_at_video shows you frames. Fix one shot with redo_shot, or anything else with change_script; only
the changed pieces are made and paid for again. Finished pieces are never bought twice.
Generated clips flow on: each starts from the last picture of the clip before it, so making one again also makes and charges
the clips after it, up to the next shot with continue_from_previous false. Tell the user the new price first."""

mcp: FastMCP = FastMCP("video-factory", instructions=INSTRUCTIONS, version=__version__)
READ = {"readOnlyHint": True, "openWorldHint": False}
WRITE = {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": True}
ProjectId = Annotated[str, Field(description="The project_id returned by create_video", max_length=80)]


def _open() -> tuple[Settings, Store]:
    settings = load_settings()
    return settings, Store(settings.data_dir)


class _Friendly:
    """Turn our own errors into tool errors the calling AI can read and act on."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: Any, error: BaseException | None, trace: Any) -> None:
        if isinstance(error, ValidationError):
            text = "; ".join(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in error.errors()[:8])
            raise ToolError(f"That request is not valid. {text}") from None
        if isinstance(error, FactoryError):
            raise ToolError(str(error)) from None


class Missing(Model):
    what: str
    why: str
    fix: str


class SetupReport(Model):
    ready: bool
    practice_mode: bool
    missing: list[Missing]
    script_writer: str
    video_models: dict[str, str]
    spending_limits_usd: dict[str, float]
    styles: list[str]
    explainer_styles: dict[str, str]
    videos_folder: str
    footage_archive: str


class VideoStatus(Model):
    project_id: str
    status: str
    title: str = ""
    next_step: str
    stage: str = ""
    progress_percent: int = 0
    planned_seconds: float | None = None
    estimate: Estimate | None = None
    spent_usd: float = 0.0
    video_model: str = ""
    resolution: str = ""
    file: str | None = None
    file_seconds: float | None = None
    quality: list[str] = Field(default_factory=list, description="What the check before handing over found and did")
    sources: list[str] = Field(default_factory=list, description="Web pages the facts come from")
    error: str = ""
    warnings: list[str] = Field(default_factory=list)


class VoiceLineRequest(Model):
    line_id: str
    speaker: str
    speaker_look: str
    text: str
    direction: str
    suggested_seconds: float
    received: bool


class VoiceScript(Model):
    project_id: str
    audio_format: str
    lines: list[VoiceLineRequest]
    still_needed: int


class VoiceTake(Model):
    line_id: str = Field(max_length=60)
    audio_path: str | None = Field(None, description="Absolute path to an audio file on this computer")
    audio_base64: str | None = Field(
        None, description="Or the audio file itself in base64, up to 15 MB", max_length=20_000_000
    )
    start: float | None = Field(
        None, ge=0, description="Use only from this second of the file, e.g. when one file holds many lines"
    )
    end: float | None = Field(None, gt=0, description="Use only up to this second of the file")
    gain_db: float = Field(0, ge=-20, le=20, description="Volume change after levelling")
    words: list[Word] | None = Field(
        None,
        description="Word timings counted from the start of this line's audio, if known. Makes captions exact.",
    )


class VoiceResult(Model):
    accepted: dict[str, float] = Field(description="line_id -> seconds of audio kept")
    rejected: dict[str, str]
    still_needed: list[str]
    rendering: bool
    next_step: str


class VoiceInfo(Model):
    voice_id: str
    name: str
    category: str | None = None
    description: str | None = None
    labels: dict[str, str | None] = Field(default_factory=dict)
    preview_url: str | None = None


class VideoModelInfo(Model):
    id: str
    longest_clip_seconds: int | None
    resolutions: list[str]
    usd_per_second: dict[str, float]
    keeps_first_picture: bool
    makes_sound: bool


def _next_step(p: Project, waiting_voice: int) -> str:
    if p.status in ("planning", "rendering"):
        return "Working. Call get_video again in 30 to 60 seconds."
    if p.status == "awaiting_approval":
        if waiting_voice:
            return f"Call get_voice_script and send the {waiting_voice} missing lines with submit_voice."
        usd = p.estimate.total_usd if p.estimate else 0
        return f"Show the user the script (get_script) and the price of ${usd:.2f}. After they agree, call render_video with the amount they agreed to."
    if p.status == "done":
        return "Finished. Give the user the file path. look_at_video shows you frames of it."
    if p.script is None:
        return "There is no script. If `error` names a cause, fix it; then call change_script with instructions='Try again', or create_video."
    if p.status == "cancelled":
        return "Cancelled. render_video continues from the finished pieces."
    return "Read `error`. Change what it names, then call render_video again; finished pieces are kept."


def _waiting(s: Settings) -> str:
    return f"Waiting to start. Up to {s.videos_at_once} videos are made at the same time (VF_VIDEOS_AT_ONCE in .env)."


def _status(settings: Settings, store: Store, p: Project) -> VideoStatus:
    job = store.latest_job(p.id) or {}
    active = job.get("state") in ("queued", "running")
    waiting = len(Studio(settings, store, p).missing_voice()) if p.script else 0
    return VideoStatus(
        project_id=p.id,
        status=p.status,
        title=p.script.title if p.script else "",
        next_step=_next_step(p, waiting),
        stage=(job.get("stage") or _waiting(settings)) if active else "",
        progress_percent=round(100 * job.get("progress", 0)) if active or p.status == "done" else 0,
        planned_seconds=round(p.script.planned_seconds, 1) if p.script else None,
        estimate=p.estimate if p.status != "done" else None,
        spent_usd=round(store.spent(p.id), 2),
        video_model=p.video_model,
        resolution=p.resolution,
        file=p.output,
        file_seconds=p.output_seconds,
        quality=p.quality if p.status == "done" else [],
        sources=research.sources(p.research),
        error=p.error,
        warnings=p.warnings,
    )


def _idle(store: Store, project_id: str) -> Project:
    p = store.get(project_id)
    if (store.latest_job(project_id) or {}).get("state") in ("queued", "running"):
        raise InputError(
            "This project is being worked on right now. Wait until it finishes, or call cancel_video first."
        )
    return p


def _queue_plan(settings: Settings, store: Store, project_id: str, args: str = "{}") -> None:
    def change(p: Project) -> None:
        p.status, p.error = "planning", ""

    store.enqueue(project_id, "plan", args, change)
    ensure_worker(settings, store)


def _footage_line(s: Settings) -> str:
    state = Archive(s).status()
    if not state["files"]:
        return "Not indexed yet; run index_footage." if s.footage_dir else "Not set up. Optional: set VF_FOOTAGE_DIR in the .env file."
    return f"{state['files']} files, {state['hours']:g} hours, {state['described']} with described pictures. {state['progress']}"


@mcp.tool(annotations=READ)
def check_setup() -> SetupReport:
    """Say whether the factory is ready, what is missing and how to fix it. Call this first if anything fails."""
    with _Friendly():
        s, _ = _open()
        missing: list[Missing] = []

        def need(ok: bool, what: str, why: str, fix: str) -> None:
            if not ok:
                missing.append(Missing(what=what, why=why, fix=fix))

        if not s.mock:
            need(
                bool(s.openrouter_api_key),
                "OPENROUTER_API_KEY",
                "Makes the pictures and most video"
                + (", and writes scripts" if s.llm_provider == "openrouter" else ""),
                "The user adds it to the .env file",
            )
            need(
                bool(s.elevenlabs_api_key),
                "ELEVENLABS_API_KEY",
                "Voices, music and sound effects (voices can come from you instead)",
                "The user adds it to the .env file",
            )
            models = (s.video_model_draft, s.video_model_standard, s.video_model_premium)
            if any(m.startswith("openrelay/") for m in models):
                need(
                    bool(s.openrelay_api_key),
                    "OPENRELAY_API_KEY",
                    "The cheap 'draft' video quality",
                    "The user adds it to the .env file",
                )
        reason = motion.available(s)
        need(reason is None, "Code-drawn scenes", "Free animated diagrams, titles and cartoons", reason or "")
        if reason is None:
            reason = explainer.available(s)
            need(reason is None, "Explainer scenes", "Free animated videos that explain a topic", reason or "")
        blocking = {"OPENROUTER_API_KEY"}
        return SetupReport(
            ready=not any(m.what in blocking for m in missing),
            practice_mode=s.mock,
            missing=missing,
            script_writer=f"{s.llm_provider}: {s.llm_model if s.llm_provider == 'openrouter' else s.claude_code_model}",
            video_models={
                "draft": s.video_model_draft,
                "standard": s.video_model_standard,
                "premium": s.video_model_premium,
            },
            spending_limits_usd={"per_project": s.max_project_usd, "per_day": s.max_daily_usd},
            styles=sorted(STYLES),
            explainer_styles={s.id: f"{s.title}: {', '.join(s.best_for)}" for s in explainer.styles().values()},
            videos_folder=str(s.data_dir / "projects"),
            footage_archive=_footage_line(s),
        )


@mcp.tool(annotations=WRITE)
def create_video(
    idea: Annotated[
        str,
        Field(
            description="What the video is about, in as much detail as the user gave. For film_commentary: the angle to take.",
            min_length=3,
            max_length=8000,
        ),
    ],
    mode: Annotated[
        Mode,
        Field(
            description="original: a new story, short or explainer. film_commentary: voice-over on clips cut from a film file the user has. fan_crossover: 'what if' story with existing characters"
        ),
    ] = "original",
    duration_seconds: Annotated[
        float | None, Field(ge=5, le=900, description="Default 45, or the length of reference_media")
    ] = None,
    aspect: Annotated[
        Aspect | None,
        Field(description="9:16 for phones, 16:9 for TV and YouTube. Default 9:16, or the shape of reference_media"),
    ] = None,
    quality: Annotated[
        Quality,
        Field(
            description="standard: 720p, scaled up. premium: real 1080p at 2.5 times the clip price. "
            "draft: 480p and cheapest, needs an OpenRelay account with Wan 2.2"
        ),
    ] = "standard",
    style: Annotated[
        str, Field(description="A style name from check_setup (styles or explainer_styles), or a description of the look", max_length=1500)
    ] = "",
    music: Annotated[
        str,
        Field(
            description="What the music should be like. Empty: chosen for you. 'none': no music",
            max_length=1500,
        ),
    ] = "",
    music_file: Annotated[str | None, Field(description="Absolute path to the user's own music file")] = None,
    language: Annotated[
        str, Field(description="Two-letter language of the speech", pattern=r"^[a-z]{2}$")
    ] = "en",
    voice_source: Annotated[
        Literal["elevenlabs", "caller"],
        Field(description="'caller': you record the voice yourself with submit_voice"),
    ] = "elevenlabs",
    voice_id: Annotated[
        str | None, Field(description="ElevenLabs voice for the narrator, from list_voices")
    ] = None,
    voice_settings: Annotated[VoiceSettings | None, Field(description="ElevenLabs delivery settings")] = None,
    speech: Annotated[bool, Field(description="False for a video without spoken words")] = True,
    captions: bool = True,
    visuals: Annotated[
        Visuals,
        Field(
            description="auto: when the video explains a topic (how, why, what, history of), animated explainer scenes drawn by code; otherwise mixed. explainer: always explainer scenes, no picture or video cost. ai_video: all moving footage. mixed: cheaper blend. stills: pictures with camera moves. motion_graphics: drawn by code, no picture or video cost. footage: cut from the user's own indexed footage archive, no picture or video cost"
        ),
    ] = "auto",
    lipsync: Annotated[
        bool, Field(description="Experimental: match mouths to speech on shots with one speaking character")
    ] = False,
    characters: Annotated[
        list[Character] | None,
        Field(description="Characters the user already defined, with optional reference pictures"),
    ] = None,
    source_media: Annotated[
        str | None,
        Field(
            description="film_commentary only: absolute path of the film file. A .srt or .vtt with the same name beside it is used too"
        ),
    ] = None,
    reference_media: Annotated[
        str | None,
        Field(
            description="Absolute path of a video the user likes. The new video gets its pacing and structure, with a new subject. A .srt or .vtt beside it is used too"
        ),
    ] = None,
    footage_from: Annotated[
        str,
        Field(description="visuals='footage' only: use only files whose folders or name contain all these words", max_length=300),
    ] = "",
    research_facts: Annotated[
        Literal["auto", "on", "off"],
        Field(description="Look facts up on the web before writing. auto: when the video states facts about the real world"),
    ] = "auto",
    script: Annotated[
        Script | None, Field(description="Your own finished script, to skip the script writer")
    ] = None,
    auto_approve_usd: Annotated[
        float | None,
        Field(
            ge=0,
            description="One-shot mode: the total the USER agreed to spend. Renders without asking if the price fits",
        ),
    ] = None,
    rights_note: Annotated[
        str, Field(description="Optional note on why the user may use this material", max_length=500)
    ] = "",
) -> VideoStatus:
    """Start a new video: writes the script and works out the price. Costs a few cents (up to $3 for a long film)."""
    with _Friendly():
        settings, store = _open()
        if auto_approve_usd is not None and auto_approve_usd > settings.max_project_usd:
            raise InputError(
                f"auto_approve_usd is above VF_MAX_PROJECT_USD (${settings.max_project_usd:.2f}) in the .env file. Only the user may raise that."
            )
        if reference_media:
            liked = film.check_source(Path(reference_media))
            duration_seconds = duration_seconds or min(900.0, max(5.0, round(liked.duration)))
            aspect = aspect or reference.nearest_aspect(liked.width, liked.height)
        brief = Brief(
            idea=idea,
            mode=mode,
            duration_seconds=duration_seconds or 45,
            aspect=aspect or "9:16",
            quality=quality,
            style=style,
            music=music,
            music_file=music_file,
            language=language,
            voice_source=voice_source,
            voice_id=voice_id,
            voice_settings=voice_settings or VoiceSettings(),
            speech=speech,
            captions=captions,
            visuals=visuals,
            lipsync=lipsync,
            characters=characters or [],
            source_media=source_media,
            reference_media=reference_media,
            footage_from=footage_from,
            research=research_facts,
            rights_note=rights_note,
        )
        if brief.source_media:
            film.check_source(Path(brief.source_media))
        _check_files(brief.characters, brief.music_file)
        if script:
            _check_files(script.characters, None)

        project = store.create(brief)

        def setup(p: Project) -> None:
            p.mock = settings.mock
            p.video_model = settings.video_model(quality)
            p.resolution = RESOLUTION[quality]
            p.auto_approve_usd = auto_approve_usd
            if mode == "fan_crossover":
                p.warnings.append(
                    "These characters belong to their owners. Fine to watch privately; posting it can bring a takedown or a channel strike. The video service may also refuse some shots."
                )
            if mode == "film_commentary":
                p.warnings.append(
                    "The film belongs to its owner. Commentary is not automatically fair use, and uploads are scanned for matching footage."
                )

        project = store.update(project.id, setup)
        if script:
            studio = Studio(settings, store, project)
            studio.save_script(check(script, brief, studio.film_length_only(), studio.clip_lengths(script)))
            auto_render(settings, store, project.id)
        else:
            _queue_plan(settings, store, project.id)
        return _status(settings, store, store.get(project.id))


def _check_files(characters: list[Character], music_file: str | None) -> None:
    for path in [r for c in characters for r in c.reference_images] + ([music_file] if music_file else []):
        if not Path(path).is_absolute() or not Path(path).is_file():
            raise InputError(f"The file {path} does not exist. Give an absolute path on this computer.")


@mcp.tool(annotations=READ)
def get_video(project_id: ProjectId) -> VideoStatus:
    """Status, progress, price, and the file path when it is done. `next_step` says what to do now."""
    with _Friendly():
        settings, store = _open()
        project = store.get(project_id)
        ensure_worker(settings, store)
        return _status(settings, store, project)


@mcp.tool(annotations=READ)
def list_videos(limit: Annotated[int, Field(ge=1, le=100)] = 20) -> list[VideoStatus]:
    """The most recent video projects."""
    with _Friendly():
        settings, store = _open()
        return [_status(settings, store, p) for p in store.list(limit)]


@mcp.tool(annotations=READ)
def get_script(project_id: ProjectId) -> Script:
    """The full script: characters, and every shot with its picture, movement, spoken lines and length."""
    with _Friendly():
        _, store = _open()
        script = store.get(project_id).script
        if script is None:
            raise InputError("The script is not written yet. Call get_video to see progress.")
        return script


@mcp.tool(annotations=WRITE)
def change_script(
    project_id: ProjectId,
    instructions: Annotated[
        str | None,
        Field(description="What to change, in plain words. Untouched shots are kept", max_length=6000),
    ] = None,
    script: Annotated[
        Script | None, Field(description="Or a complete replacement script, as returned by get_script")
    ] = None,
) -> VideoStatus:
    """Change the script, either by describing the change or by sending a whole script. Then the price is worked out again."""
    with _Friendly():
        settings, store = _open()
        if (instructions is None) == (script is None):
            raise InputError("Give either instructions or script, not both and not neither.")
        project = _idle(store, project_id)
        if script:
            _check_files(script.characters, None)
            studio = Studio(settings, store, project)
            studio.save_script(check(script, project.brief, studio.film_length_only(), studio.clip_lengths(script)))
        else:
            _queue_plan(
                settings,
                store,
                project_id,
                json.dumps({"instructions": instructions if project.script else None}),
            )
        return _status(settings, store, store.get(project_id))


@mcp.tool(annotations=READ)
def get_voice_script(project_id: ProjectId) -> VoiceScript:
    """Every spoken line to record when voice_source is 'caller', with who says it, how, and about how long it should take."""
    with _Friendly():
        settings, store = _open()
        project = store.get(project_id)
        if project.brief.voice_source != "caller":
            raise InputError(
                "This project uses ElevenLabs voices. Create it with voice_source='caller' to supply your own."
            )
        if project.script is None:
            raise InputError("The script is not written yet. Call get_video to see progress.")
        looks = {c.id: (c.name, c.look) for c in project.script.characters}
        lines = [
            VoiceLineRequest(
                line_id=v.line_id,
                speaker=looks.get(v.line.speaker, (v.line.speaker, ""))[0],
                speaker_look=looks.get(v.line.speaker, ("", ""))[1],
                text=v.line.text,
                direction=v.line.direction,
                suggested_seconds=round(max(0.8, len(v.line.text) / 15), 1),
                received=v.ready,
            )
            for v in Studio(settings, store, project).voice_lines()
        ]
        return VoiceScript(
            project_id=project_id,
            audio_format="WAV, MP3, M4A, OGG or FLAC; any sample rate; one speaker, no music. Silence at the ends is trimmed and volume is levelled. Shots stretch to fit, so natural pace matters more than hitting suggested_seconds.",
            lines=lines,
            still_needed=sum(not x.received for x in lines),
        )


@mcp.tool(annotations=WRITE)
def submit_voice(
    project_id: ProjectId, takes: Annotated[list[VoiceTake], Field(min_length=1, max_length=400)]
) -> VoiceResult:
    """Send your own recordings for one or more lines. Sending a line again replaces it. Captions follow your timing."""
    with _Friendly():
        settings, store = _open()
        project = _idle(store, project_id)
        if project.brief.voice_source != "caller":
            raise InputError(
                "This project uses ElevenLabs voices. Create it with voice_source='caller' to supply your own."
            )
        if project.script is None:
            raise InputError("The script is not written yet. Call get_video to see progress.")
        studio = Studio(settings, store, project)
        accepted: dict[str, float] = {}
        rejected: dict[str, str] = {}
        with tempfile.TemporaryDirectory(prefix="vf-voice-") as folder:
            for i, take in enumerate(takes):
                try:
                    seconds = studio.accept_voice(
                        take.line_id,
                        _audio_file(take, Path(folder) / f"{i}.audio"),
                        start=take.start,
                        end=take.end,
                        gain_db=take.gain_db,
                        words=take.words,
                    )
                    accepted[take.line_id] = round(seconds, 2)
                except FactoryError as e:
                    rejected[take.line_id] = str(e)
        needed = [v.line_id for v in studio.missing_voice()]
        started = False
        if accepted:
            studio.save_script(project.script)  # lengths, and so the price, follow the real recordings
            started = not needed and auto_render(settings, store, project_id)
        return VoiceResult(
            accepted=accepted,
            rejected=rejected,
            still_needed=needed,
            rendering=started,
            next_step=_next_step(store.get(project_id), len(needed)),
        )


def _audio_file(take: VoiceTake, target: Path) -> Path:
    if (take.audio_path is None) == (take.audio_base64 is None):
        raise InputError("Give either audio_path or audio_base64.")
    if take.audio_path is not None:
        path = Path(take.audio_path)
        if not path.is_absolute() or not path.is_file():
            raise InputError(f"The file {path} does not exist. Give an absolute path on this computer.")
        return path
    try:
        target.write_bytes(base64.b64decode((take.audio_base64 or "").split(",", 1)[-1], validate=True))
    except (binascii.Error, ValueError):
        raise InputError("audio_base64 is not valid base64.") from None
    return target


@mcp.tool(annotations=WRITE)
def render_video(
    project_id: ProjectId,
    approve_usd: Annotated[
        float,
        Field(
            ge=0,
            description="The most this render may spend, as agreed by the user. It stops rather than go over",
        ),
    ],
) -> VideoStatus:
    """Make the video. This spends real money, so the user must have agreed to the amount. Also continues a stopped render."""
    with _Friendly():
        settings, store = _open()
        project = _idle(store, project_id)
        if project.script is None:
            raise InputError("There is no script yet. Call get_video to see progress.")
        studio = Studio(settings, store, project)
        if missing := studio.missing_voice():
            raise InputError(
                f"{len(missing)} lines still need your recordings, starting with {missing[0].line_id}. Call get_voice_script."
            )
        estimate = studio.estimate()
        project = store.update(project_id, lambda p: setattr(p, "estimate", estimate))
        if approve_usd + 0.005 < estimate.total_usd:
            raise InputError(
                f"The estimate is ${estimate.total_usd:.2f}, more than the ${approve_usd:.2f} approved. Ask the user to approve more, or make it cheaper with change_script."
            )
        if store.spent(project_id) + estimate.total_usd > settings.max_project_usd:
            raise InputError(
                f"This would pass VF_MAX_PROJECT_USD (${settings.max_project_usd:.2f}) in the .env file. Only the user may raise that."
            )
        approve(
            settings, store, project_id, min(approve_usd, settings.max_project_usd - store.spent(project_id))
        )
        ensure_worker(settings, store)
        return _status(settings, store, store.get(project_id))


@mcp.tool(annotations=WRITE)
def redo_shot(
    project_id: ProjectId,
    shot_id: Annotated[
        str,
        Field(
            description="Shot id such as s003; or 'music'; or 'character:<id>' to redesign a character and every shot with them",
            max_length=60,
        ),
    ],
    prompt: Annotated[
        str | None,
        Field(description="New picture description, or leave out to try the same again", max_length=4000),
    ] = None,
    motion: Annotated[str | None, Field(description="New movement description", max_length=1500)] = None,
) -> VideoStatus:
    """Mark one shot, the music or a character to be made again. Returns the new price; call render_video to do it.

    The clips that carry on from a generated shot are made again with it, and the price includes them."""
    with _Friendly():
        settings, store = _open()
        project = _idle(store, project_id)
        if project.script is None:
            raise InputError("There is no script yet.")
        script = project.script.model_copy(deep=True)
        shot = next((s for s in script.shots if s.id == shot_id), None)
        cast = {f"character:{c.id}" for c in script.characters}
        if shot is None and shot_id != "music" and shot_id not in cast:
            raise InputError(f"There is no shot {shot_id!r}. Call get_script to see the ids.")
        if shot and shot.visual == "source_clip":
            raise InputError(
                f"{shot_id} is a piece of existing footage. Use change_script to choose another moment (source_start) or file (source)."
            )
        if shot:
            shot.prompt = prompt or shot.prompt
            shot.motion = motion or shot.motion
        elif prompt or motion:
            raise InputError(
                "prompt and motion only apply to shots. Use change_script for music and characters."
            )
        project = store.update(project_id, lambda p: p.takes.update({shot_id: p.takes.get(shot_id, 1) + 1}))
        Studio(settings, store, project).save_script(script)
        return _status(settings, store, store.get(project_id))


@mcp.tool(annotations={**WRITE, "openWorldHint": False})
def cancel_video(project_id: ProjectId) -> VideoStatus:
    """Stop work on a project. Finished pieces are kept. Clips already being generated may still be charged."""
    with _Friendly():
        settings, store = _open()
        store.get(project_id)
        queued = (store.latest_job(project_id) or {}).get("state") == "queued"
        if not store.request_cancel(project_id):
            raise InputError("Nothing is running for this project.")
        if queued:
            store.update(project_id, lambda p: setattr(p, "status", "cancelled"))
        return _status(settings, store, store.get(project_id))


@mcp.tool(annotations=READ)
def look_at_video(project_id: ProjectId, frames: Annotated[int, Field(ge=4, le=24)] = 12) -> Image:
    """A contact sheet of the finished video with time labels, so you can judge it and choose shots to redo."""
    with _Friendly():
        _, store = _open()
        project = store.get(project_id)
        if not project.output or not Path(project.output).is_file():
            raise InputError("There is no finished video yet.")
        total = project.output_seconds or 1
        times = [total * (i + 0.5) / frames for i in range(frames)]
        cell = {"9:16": (270, 480), "16:9": (480, 270), "1:1": (360, 360)}[project.brief.aspect]
        with tempfile.TemporaryDirectory(prefix="vf-look-") as folder:
            pictures = shots.sample_frames(Path(project.output), times, Path(folder), lambda: None)
            sheet = Path(folder) / "sheet.jpg"
            shots.contact_sheet(
                [(p, f"{int(t // 60)}:{t % 60:04.1f}") for p, t in zip(pictures, times, strict=True)],
                sheet,
                columns=4,
                cell=cell,
            )
            return Image(data=sheet.read_bytes(), format="jpeg")


class FootageHit(Model):
    clip_id: str
    title: str
    categories: list[str]
    file: str = Field(description="Place in the footage folder")
    file_seconds: float
    start: float
    end: float
    found: Literal["seen", "said", "name"] = Field(description="name: only the folder or file name matched")
    text: str = ""


class FootageResult(Model):
    hits: list[FootageHit]
    note: str = ""


class FootageStatus(Model):
    files: int
    hours: float
    looked_at: int
    with_speech: int
    with_described_pictures: int
    unreadable: int
    indexing_now: bool
    progress: str


def _archive_note(state: dict) -> str:
    if not state["files"]:
        return "The footage is not indexed yet. The user sets VF_FOOTAGE_DIR in .env, then call index_footage."
    if not state["described"]:
        return "Pictures are not described yet, so only names and speech can be found. index_footage with describe_pictures=true adds that."
    return ""


@mcp.tool(annotations=READ)
def search_footage(
    words: Annotated[
        str,
        Field(description="Names of folders or titles, things seen, things said, in any mix: 'beach 1994 children running'", min_length=1, max_length=300),
    ],
    within: Annotated[str, Field(description="Only files whose folders or name contain all these words", max_length=300)] = "",
    limit: Annotated[int, Field(ge=1, le=60)] = 20,
) -> FootageResult:
    """Find moments in the user's own footage archive. Works from the index, also when the drive is not connected."""
    with _Friendly():
        settings, _ = _open()
        archive = Archive(settings)
        kinds = {"picture": "seen", "speech": "said", "file": "name"}
        hits = [
            FootageHit(
                clip_id=m.clip.id,
                title=m.clip.title,
                categories=list(m.clip.categories),
                file=m.clip.path,
                file_seconds=round(m.clip.seconds, 1),
                start=round(m.start, 1),
                end=round(m.stop if m.kind != "file" else m.clip.seconds, 1),
                found=kinds[m.kind],
                text=m.text,
            )
            for m in archive.search(words, limit=limit, within=within)
        ]
        return FootageResult(hits=hits, note=_archive_note(archive.status()))


@mcp.tool(annotations=READ)
def look_at_footage(
    clip_id: Annotated[str, Field(description="From search_footage", max_length=40)],
    start: Annotated[float | None, Field(ge=0, description="Look closely from this second. Needs the drive")] = None,
    end: Annotated[float | None, Field(gt=0, description="Until this second")] = None,
) -> Image:
    """Pictures of one archive file with their times: an overview from the index, or a closer look at one part."""
    with _Friendly():
        settings, _ = _open()
        archive = Archive(settings)
        clip = archive.get(clip_id)
        if start is None and end is None:
            sheets = archive.sheet_paths(clip)
            if not sheets:
                raise InputError("This file has not been looked at yet. Call index_footage.")
            if len(sheets) == 1:
                return Image(data=sheets[0].read_bytes(), format="jpeg")
            start, end = 0.0, clip.seconds
            times = [m.start for m in archive.moments(clip_id, "picture")]
            times = [times[round(i * (len(times) - 1) / (SHEET - 1))] for i in range(SHEET)]
        else:
            start = min(start or 0.0, max(0.0, clip.seconds - 0.5))
            end = min(end or clip.seconds, clip.seconds)
            if end <= start:
                raise InputError("end must be after start.")
            times = [start + (end - start) * (i + 0.5) / 16 for i in range(16)]
        with tempfile.TemporaryDirectory(prefix="vf-look-") as folder:
            frames = shots.sample_frames(archive.file(clip_id), times, Path(folder), lambda: None)
            sheet = Path(folder) / "sheet.jpg"
            cell, columns = ((192, 342), 8) if clip.height > clip.width else ((384, 216), 4)
            shots.contact_sheet([(f, f"{t:.1f}s") for f, t in zip(frames, times, strict=True)], sheet, columns=columns, cell=cell)
            return Image(data=sheet.read_bytes(), format="jpeg")


@mcp.tool(annotations=WRITE)
def index_footage(
    start: Annotated[bool, Field(description="False: only report how far the index is")] = True,
    only: Annotated[str, Field(description="Only files whose folders or name contain all these words", max_length=300)] = "",
    describe_pictures: Annotated[
        bool, Field(description="Also describe the pictures, so they can be searched. Costs about $0.05 to $0.10 a film, or nothing with claude_code")
    ] = False,
    write_down_speech: Annotated[
        bool, Field(description="Also write down speech of files without subtitles, with ElevenLabs: $0.20 per hour of footage")
    ] = False,
    max_usd: Annotated[float, Field(ge=0, description="The most this may spend, as agreed by the user")] = 0,
) -> FootageStatus:
    """Index the user's own footage folder in the background, or report progress. New and changed files only; the footage is never changed."""
    with _Friendly():
        settings, _ = _open()
        archive = Archive(settings)
        if start:
            if settings.footage_dir is None:
                raise InputError("The user must first set VF_FOOTAGE_DIR in the .env file to the folder that holds the footage.")
            if max_usd > settings.max_daily_usd:
                raise InputError(f"max_usd is above VF_MAX_DAILY_USD (${settings.max_daily_usd:.2f}) in the .env file.")
            paid = write_down_speech or (describe_pictures and settings.llm_provider == "openrouter")
            if paid and not max_usd:
                raise InputError("This costs money. Ask the user how much it may spend, and pass that as max_usd.")
            if not archive.status()["running"]:
                start_indexing(settings, only, describe_pictures, write_down_speech, max_usd)
        state = archive.status()
        return FootageStatus(
            files=state["files"],
            hours=state["hours"],
            looked_at=state["looked"],
            with_speech=state["with_speech"],
            with_described_pictures=state["described"],
            unreadable=state["unreadable"],
            indexing_now=state["running"] or start,
            progress=state["progress"] or ("Starting" if start else _archive_note(state)),
        )


@mcp.tool(annotations={**READ, "openWorldHint": True})
def list_voices(
    search: Annotated[str, Field(description="Words such as 'deep british male'", max_length=100)] = "",
) -> list[VoiceInfo]:
    """ElevenLabs voices on the user's account, with ids for voice_id."""
    with _Friendly():
        settings, _ = _open()
        return [
            VoiceInfo(**{**v, "labels": v.get("labels") or {}}) for v in speech.list_voices(settings, search)
        ]


@mcp.tool(annotations={**READ, "openWorldHint": True})
def list_video_models() -> list[VideoModelInfo]:
    """Video models that could be used, with price per second. The user picks the ones in use in the .env file."""
    with _Friendly():
        settings, _ = _open()
        found = []
        for m in video.list_models(settings):
            rates = {}
            for resolution in m.resolutions or []:
                try:
                    rates[resolution] = round(video.price(m, 10, resolution, "16:9", audio=False) / 10, 4)
                except FactoryError:
                    continue
            if rates:
                found.append(
                    VideoModelInfo(
                        id=m.id,
                        longest_clip_seconds=max(m.durations) if m.durations else None,
                        resolutions=list(m.resolutions),
                        usd_per_second=rates,
                        keeps_first_picture="first_frame" in (m.frames or []),
                        makes_sound=bool(m.audio),
                    )
                )
        return sorted(found, key=lambda x: min(x.usd_per_second.values()))
