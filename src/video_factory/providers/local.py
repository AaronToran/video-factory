"""Running programs on this computer (ffmpeg, claude) and writing files safely."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import uuid
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from ..errors import ConfigError, FactoryError

Tick = Callable[[], None]

# An MCP server started by a desktop app gets a very short PATH, so look in the usual places too.
EXTRA_PLACES = ("~/.local/bin", "~/.claude/local", "/opt/homebrew/bin", "/usr/local/bin")


def no_tick() -> None:
    """Used when the caller has nothing to do while waiting."""


def program(name: str, hint: str) -> str:
    places = os.pathsep.join(str(Path(p).expanduser()) for p in EXTRA_PLACES)
    found = shutil.which(name) or shutil.which(name, path=places)
    if not found:
        raise ConfigError(f"The program '{name}' was not found on this computer. {hint}")
    return found


def temp_beside(out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    return out.with_name(f".{uuid.uuid4().hex[:8]}.part-{out.name}")


def write_file(out: Path, data: bytes) -> None:
    part = temp_beside(out)
    try:
        part.write_bytes(data)
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)


def run_program(
    args: list[str],
    *,
    tick: Tick,
    timeout: float,
    stdin: str = "",
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> tuple[int, str, str]:
    """Run without a shell; the whole process group is killed on timeout or when tick() raises."""
    child = subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=cwd,
        start_new_session=True,
    )
    waited = 0
    pending: str | None = stdin
    try:
        while True:
            try:
                stdout, stderr = child.communicate(input=pending, timeout=1)
                return child.returncode, stdout, stderr
            except subprocess.TimeoutExpired:
                pending = None  # communicate() remembers the input it was first given
                waited += 1
                if waited >= timeout:
                    raise FactoryError(f"{Path(args[0]).name} took longer than {timeout:.0f} seconds.") from None
                tick()
    finally:
        if child.poll() is None:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()
