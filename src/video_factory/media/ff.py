"""Running ffmpeg and ffprobe safely: no shell, local files only, always killed when we stop waiting."""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..errors import ConfigError, MediaError

Tick = Callable[[], None]

TICK_SECONDS = 2.0
LOCAL_ONLY = ("-protocol_whitelist", "file,pipe")
# Containers we open. Playlists (hls, dash, concat), image sequences (image2) and scripts are absent on purpose:
# they can point at other files or at the network.
FORMATS = (
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,flv,asf,ogg,mxf,dv,rm,nut,"
    "wav,w64,mp3,aac,flac,aiff,caf,ac3,eac3"
)
_DRM_TAGS = {"encv", "enca", "drmi", "drms", "drma"}
_PROGRESS_LINE = re.compile(r"^\w+=\s*\S*$")


@dataclass(frozen=True)
class Probe:
    """Width and height are as displayed: after rotation and with square pixels."""

    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    has_video: bool
    video_codec: str = ""
    pix_fmt: str = ""
    video_index: int = -1
    frames: int = 0  # 0 when the file does not say
    b_frames: int = 0
    square_pixels: bool = True
    interlaced: bool = False
    colorspace: str = ""
    transfer: str = ""
    encrypted: bool = False


@lru_cache
def program(name: str) -> str:
    """Desktop apps start MCP servers with a bare PATH, so look in the usual Homebrew places too."""
    found = shutil.which(name) or shutil.which(name, path="/opt/homebrew/bin:/usr/local/bin:/usr/bin")
    if not found:
        raise ConfigError(f"{name} was not found. Install it with: brew install ffmpeg")
    return found


def source(path: Path, *options: str) -> list[str]:
    """Input arguments for a media file. The file: prefix keeps odd names from being read as a URL or option."""
    return ["-format_whitelist", FORMATS, *options, "-i", f"file:{Path(path).absolute()}"]


@contextlib.contextmanager
def atomic(out: Path) -> Iterator[Path]:
    """Yield a temporary name beside `out`; move it into place only if the block succeeds."""
    out = Path(out).absolute()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".tmp-{secrets.token_hex(6)}{out.suffix}")
    try:
        yield tmp
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def run(
    args: Sequence[str | Path],
    *,
    tick: Tick,
    timeout: float = 1800,
    duration: float | None = None,
    on_progress: Callable[[float], None] | None = None,
    cwd: Path | None = None,
) -> str:
    """Run ffmpeg with `args` and return its log. `duration` (output seconds) makes on_progress a 0..1 value."""
    command = [program("ffmpeg"), "-nostdin", "-hide_banner", "-y", "-nostats", "-loglevel", "level+info"]
    command += ["-progress", "pipe:2", "-stats_period", "1"]
    for arg in args:
        if arg == "-i":
            command += LOCAL_ONLY
        command.append(str(arg))

    log: deque[str] = deque(maxlen=200_000)
    position = 0.0

    def drain(stream) -> None:
        nonlocal position
        for line in stream:
            line = line.rstrip()
            if line.startswith("out_time_us="):
                with contextlib.suppress(ValueError):
                    position = int(line[12:]) / 1e6
            elif line and not _PROGRESS_LINE.match(line):
                log.append(line)

    tick()
    process = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", cwd=cwd,
    )  # fmt: skip
    reader = threading.Thread(target=drain, args=(process.stderr,), daemon=True)
    try:
        reader.start()
        started = last_tick = time.monotonic()
        while True:
            try:
                process.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            if now - started > timeout:
                raise MediaError(f"ffmpeg was stopped because it took longer than {timeout:.0f} seconds.")
            if now - last_tick >= TICK_SECONDS:
                last_tick = now
                tick()
                if on_progress and duration:
                    on_progress(min(1.0, max(0.0, position / duration)))
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        reader.join(timeout=5)
        process.stderr.close()
    if process.returncode != 0:
        raise MediaError(f"ffmpeg failed: {_useful(log)}")
    return "\n".join(log)


def _useful(log: Sequence[str]) -> str:
    lines = [line for line in log if "[error]" in line or "[fatal]" in line] or list(log)
    lines = [re.sub(r"\[(error|fatal)\] |\[[^\]]* @ 0x[0-9a-f]+\] ", "", line) for line in lines[-6:]]
    return " | ".join(lines)[-900:] or "no reason given"


def _ratio(text: str | None) -> float:
    top, _, bottom = (text or "").replace(":", "/").partition("/")
    try:
        return float(top) / float(bottom or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe(path: Path) -> Probe:
    """Read a media file's basic facts. Raises MediaError when it is not a plain audio or video file."""
    path = Path(path)
    try:
        with path.open("rb"):
            pass
    except OSError as error:
        raise MediaError(f"Cannot open {path.name}: {error.strerror}.") from None
    command = [program("ffprobe"), "-v", "error", *LOCAL_ONLY, "-show_format", "-show_streams", "-of", "json"]
    try:
        done = subprocess.run(
            [*command, *source(path)], stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False
        )
    except subprocess.TimeoutExpired:
        raise MediaError(f"{path.name} took too long to read; the file may be damaged.") from None
    if done.returncode != 0:
        reason = done.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["unknown format"]
        raise MediaError(
            f"{path.name} is not a video or audio file this program can read ({reason[0][-200:]})."
        )
    data = json.loads(done.stdout)
    streams = data.get("streams", [])
    pictures = [
        s for s in streams
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]  # fmt: skip
    video = pictures[0] if pictures else {}
    seconds = float(video.get("duration") or 0) or float(data.get("format", {}).get("duration") or 0)
    if not seconds:
        seconds = max((float(s.get("duration") or 0) for s in streams), default=0.0)

    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    sar = _ratio(video.get("sample_aspect_ratio")) or 1.0
    width = round(width * sar)
    rotation = next((s["rotation"] for s in video.get("side_data_list", []) if "rotation" in s), 0)
    if round(abs(float(rotation))) % 180 == 90:
        width, height = height, width
    return Probe(
        duration=seconds,
        width=width,
        height=height,
        fps=_ratio(video.get("avg_frame_rate")) or _ratio(video.get("r_frame_rate")),
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        has_video=bool(video),
        video_codec=video.get("codec_name", ""),
        pix_fmt=video.get("pix_fmt", ""),
        video_index=video.get("index", -1),
        frames=int(video.get("nb_frames") or 0),
        b_frames=int(video.get("has_b_frames") or 0),
        square_pixels=abs(sar - 1) < 0.001,
        interlaced=video.get("field_order") in ("tt", "bb", "tb", "bt"),
        colorspace=video.get("color_space", ""),
        transfer=video.get("color_transfer", ""),
        encrypted=any(s.get("codec_tag_string") in _DRM_TAGS for s in streams),
    )


def duration(path: Path) -> float:
    return probe(path).duration
