"""The background processes that do the work, so a video keeps going when the calling AI disconnects.

There are two lanes, "plan" and "render", so a new script can be written while long films render. Each lane has
VF_VIDEOS_AT_ONCE slots. A worker process holds one slot and makes one video at a time, so a slow, stuck or crashed
video only takes up its own slot. What they spend goes through one ledger in the store, which keeps the limits.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .config import Settings, load_settings
from .errors import Cancelled, FactoryError
from .pipeline import Studio
from .store import Store

LANES = ("plan", "render")
IDLE_SECONDS = 45
log = logging.getLogger("video_factory.worker")


def ensure_worker(settings: Settings, store: Store) -> None:
    """Start a worker for each waiting job, up to the number of slots. One that finds no free slot leaves at once."""
    store.reap()
    lanes = [lane for lane, n in store.queued_kinds().items() for _ in range(min(n, settings.videos_at_once))]
    for lane in lanes:
        with open(settings.data_dir / f"worker-{lane}.log", "ab") as out:
            subprocess.Popen(
                [sys.executable, "-m", "video_factory.worker", lane],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
                start_new_session=True,
                close_fds=True,
                env={**os.environ, "VF_DATA_DIR": str(settings.data_dir)},
            )


def start_indexing(settings: Settings, only: str, describe: bool, transcribe: bool, usd: float) -> None:
    """Index the footage in a process of its own. It takes a lock, so a second one leaves at once."""
    command = [sys.executable, "-m", "video_factory.cli", "index", f"--only={only}", f"--spend={usd}"]
    command += ["--describe"] * describe + ["--transcribe"] * transcribe
    if sys.platform == "darwin" and (caffeinate := shutil.which("caffeinate")):
        command = [caffeinate, "-i", *command]
    with open(settings.data_dir / "footage-index.log", "wb") as out:
        subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=out,
            start_new_session=True,
            close_fds=True,
            env={**os.environ, "VF_DATA_DIR": str(settings.data_dir)},
        )


def run_job(settings: Settings, store: Store, job: dict) -> None:
    job_id, project_id = job["id"], job["project_id"]
    stop, finished = threading.Event(), threading.Event()

    def heartbeat() -> None:
        while not finished.wait(3):
            try:
                if store.beat(job_id):
                    stop.set()
            except Exception:
                log.exception("heartbeat failed")

    def tick() -> None:
        if stop.is_set():
            raise Cancelled("Cancelled.")

    def fail(state: str, message: str) -> None:
        if not store.owns(job_id):
            return  # handed to another worker, which now decides what the project says
        for secret in settings.secrets():
            message = message.replace(secret, "[key]")

        def change(p):
            p.status, p.error = state, message

        store.update(project_id, change)
        store.finish(job_id, state, message)

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        studio = Studio(settings, store, store.get(project_id), job_id=job_id, tick=tick)
        args = json.loads(job["args"])

        def stage(name: str, progress: float) -> None:
            store.set_stage(job_id, name, progress)

        if job["kind"] == "plan":
            studio.plan(args.get("instructions"), stage)
        else:
            studio.render(stage)
        go_on = store.finish(job_id, "done")
        if job["kind"] == "plan" and go_on:
            auto_render(settings, store, project_id)
    except Cancelled:
        fail("cancelled", "Cancelled. Finished pieces are kept; call render_video to go on.")
    except FactoryError as e:
        log.warning("%s failed: %s", project_id, type(e).__name__)
        fail("failed", str(e))
    except Exception as e:
        log.exception("%s crashed", project_id)
        fail("failed", f"Unexpected problem: {type(e).__name__}: {str(e)[:500]}")
    finally:
        finished.set()


def approve(settings: Settings, store: Store, project_id: str, usd: float) -> None:
    """Allow a render to spend up to `usd` more, and queue it."""
    already = store.spent(project_id)

    def change(p):
        p.approved_usd = already + usd
        p.status = "rendering"
        p.error = ""

    store.enqueue(project_id, "render", change=change)


def auto_render(settings: Settings, store: Store, project_id: str) -> bool:
    """Start rendering without asking, if the caller agreed a limit in advance and it is enough."""
    p = store.get(project_id)
    if p.auto_approve_usd is None or p.estimate is None or p.status != "awaiting_approval":
        return False
    if Studio(settings, store, p).missing_voice():
        return False
    left = min(p.auto_approve_usd, settings.max_project_usd) - store.spent(project_id)
    if p.estimate.total_usd > left:
        store.update(
            project_id,
            lambda q: q.warnings.append(
                f"Not started: the estimate of ${p.estimate.total_usd:.2f} is above the ${max(left, 0):.2f} left of the limit agreed in advance."
            ),
        )
        return False
    approve(settings, store, project_id, left)
    ensure_worker(settings, store)
    return True


@contextmanager
def free_slot(data_dir: Path, lane: str, slots: int) -> Iterator[bool]:
    """Hold one of the lane's slots. Gives False when all are taken. The system frees the slot of a process that dies."""
    for n in range(1, slots + 1):
        with open(data_dir / f"worker-{lane}-{n}.lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            yield True
            return
    yield False


def work(store: Store, lane: str) -> None:
    """Do the lane's jobs one after another, until there has been nothing to do for a while."""
    idle_since = time.monotonic()
    while time.monotonic() - idle_since < IDLE_SECONDS:
        store.reap()
        job = store.claim(lane)
        if job is None:
            time.sleep(1)
            continue
        run_job(load_settings(), store, job)
        idle_since = time.monotonic()


def main() -> None:
    lane = sys.argv[1] if len(sys.argv) > 1 else ""
    if lane not in LANES:
        sys.exit("usage: python -m video_factory.worker plan|render")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(process)d] %(levelname)s %(message)s", stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = load_settings()
    store = Store(settings.data_dir)
    if sys.platform == "darwin" and (caffeinate := shutil.which("caffeinate")):
        subprocess.Popen(
            [caffeinate, "-i", "-w", str(os.getpid())],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    while True:
        with free_slot(settings.data_dir, lane, settings.videos_at_once) as mine:
            if not mine:
                return  # each worker that holds a slot looks for waiting jobs again after giving it up
            work(store, lane)
        # A job may have arrived after the last look, when its own worker found this slot still taken.
        if not store.queued_kinds().get(lane):
            return


if __name__ == "__main__":
    main()
