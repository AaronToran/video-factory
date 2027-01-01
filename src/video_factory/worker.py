"""The background process that does the work, so a video keeps going when the calling AI disconnects.

There are two lanes, "plan" and "render", so a new script can be written while a long film renders.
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

from .config import Settings, load_settings
from .errors import Cancelled, FactoryError
from .pipeline import Studio
from .store import Store

LANES = ("plan", "render")
IDLE_SECONDS = 45
log = logging.getLogger("video_factory.worker")


def ensure_worker(settings: Settings, store: Store) -> None:
    """Start a worker for each lane that has work waiting. Extra workers leave by themselves."""
    store.reap()
    for lane in store.queued_kinds():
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


def main() -> None:
    lane = sys.argv[1] if len(sys.argv) > 1 else ""
    if lane not in LANES:
        sys.exit("usage: python -m video_factory.worker plan|render")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = load_settings()
    store = Store(settings.data_dir)
    with open(settings.data_dir / f"worker-{lane}.lock", "w") as lock:
        # The current worker may be about to leave, so wait a little longer than it idles before giving up.
        deadline = time.monotonic() + IDLE_SECONDS + 15
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    return
                time.sleep(2)
        if sys.platform == "darwin" and (caffeinate := shutil.which("caffeinate")):
            subprocess.Popen(
                [caffeinate, "-i", "-w", str(os.getpid())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        idle_since = time.monotonic()
        while time.monotonic() - idle_since < IDLE_SECONDS:
            store.reap()
            job = store.claim(lane)
            if job is None:
                time.sleep(1)
                continue
            run_job(load_settings(), store, job)
            idle_since = time.monotonic()


if __name__ == "__main__":
    main()
