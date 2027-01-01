"""Several videos at the same time, with real worker processes. The work itself is replaced, so these are quick."""

import os
import subprocess
import sys
import time

import pytest

from video_factory import worker
from video_factory.config import load_settings
from video_factory.errors import ConfigError
from video_factory.models import Brief
from video_factory.store import Store

# A worker whose jobs note that they started, then wait for as long as a file called hold-<project> exists.
WORKER = """
import sys, time
from video_factory import worker
def job(settings, store, job):
    name = job["project_id"]
    (settings.data_dir / f"started-{name}").touch()
    while (settings.data_dir / f"hold-{name}").exists():
        store.beat(job["id"])
        time.sleep(0.05)
    store.finish(job["id"], "done")
worker.run_job = job
worker.IDLE_SECONDS = 1
worker.main()
"""
BUYER = """
import sys
from pathlib import Path
from video_factory.errors import BudgetError
from video_factory.store import Store
db, bought = Store(Path(sys.argv[1])), 0
for _ in range(20):
    try:
        db.settle(db.reserve(sys.argv[2], "clip", 1, project_cap=1000, daily_cap=25))
        bought += 1
    except BudgetError:
        pass
print(bought)
"""


@pytest.fixture
def factory(monkeypatch):
    """(data folder, store, a function that starts a worker). Workers are stopped at the end."""
    monkeypatch.setenv("VF_VIDEOS_AT_ONCE", "2")
    data = load_settings().data_dir
    store, running = Store(data), []

    def start():
        running.append(subprocess.Popen([sys.executable, "-c", WORKER, "render"], env=dict(os.environ)))
        return running[-1]

    yield data, store, start
    for process in running:
        process.kill()
        process.wait()


def project(store):
    return store.create(Brief(idea="A storm", duration_seconds=6)).id


def until(check, seconds=20):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "it did not happen in time"
        time.sleep(0.05)


def state(store, project_id):
    return store.latest_job(project_id)["state"]


def test_a_stuck_video_does_not_hold_up_the_others(factory):
    data, store, start = factory
    stuck, *others = [project(store) for _ in range(4)]
    (data / f"hold-{stuck}").touch()
    for name in (stuck, *others):
        store.enqueue(name, "render")
    start(), start()
    until(lambda: all(state(store, name) == "done" for name in others))
    assert state(store, stuck) == "running"
    (data / f"hold-{stuck}").unlink()
    until(lambda: state(store, stuck) == "done")


def test_no_more_than_the_limit_at_once(factory):
    data, store, start = factory
    names = [project(store) for _ in range(3)]
    for name in names:
        (data / f"hold-{name}").touch()
        store.enqueue(name, "render")
    start(), start()
    until(lambda: [state(store, n) for n in names] == ["running", "running", "queued"])
    assert start().wait(20) == 0  # no free slot, so it leaves at once
    assert state(store, names[2]) == "queued"
    (data / f"hold-{names[0]}").unlink()
    until(lambda: state(store, names[2]) == "running")
    assert state(store, names[1]) == "running"


def test_a_killed_worker_gives_its_slot_back(factory):
    data, store, start = factory
    names = [project(store) for _ in range(3)]
    for name in names[:2]:
        (data / f"hold-{name}").touch()
        store.enqueue(name, "render")
    first, _ = start(), start()
    until(lambda: all(state(store, n) == "running" for n in names[:2]))
    first.kill()
    first.wait()
    store.enqueue(names[2], "render")
    start()
    until(lambda: state(store, names[2]) == "done")


def test_a_job_that_arrives_while_a_worker_leaves_is_done(factory, monkeypatch):
    data, store, _ = factory
    name, looks = project(store), []

    def work(db, lane):
        looks.append(lane)
        if len(looks) == 1:
            store.enqueue(name, "render")  # after this worker's last look, before it gives its slot up
        else:
            db.finish(db.claim(lane)["id"], "done")

    monkeypatch.setattr(worker, "work", work)
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["worker", "render"])
    worker.main()
    assert len(looks) == 2 and state(store, name) == "done"


def test_one_worker_is_started_for_each_waiting_job_up_to_the_limit(factory, monkeypatch):
    _, store, _ = factory
    started = []
    monkeypatch.setattr(worker.subprocess, "Popen", lambda command, **k: started.append(command[-1]))
    store.enqueue(project(store), "plan")
    for _ in range(3):
        store.enqueue(project(store), "render")
    worker.ensure_worker(load_settings(), store)
    assert sorted(started) == ["plan", "render", "render"]


def test_the_daily_limit_holds_for_videos_that_buy_at_the_same_time(factory):
    data, store, _ = factory
    buyers = [
        subprocess.Popen([sys.executable, "-c", BUYER, str(data), project(store)], stdout=subprocess.PIPE, text=True)
        for _ in range(4)
    ]
    assert sum(int(b.communicate(timeout=60)[0]) for b in buyers) == 25


def test_the_number_of_videos_is_checked(monkeypatch):
    assert load_settings().videos_at_once == 3
    monkeypatch.setenv("VF_VIDEOS_AT_ONCE", "0")
    with pytest.raises(ConfigError, match="VF_VIDEOS_AT_ONCE"):
        load_settings()
