import os

import pytest
from pydantic import ValidationError

from video_factory import planner, store
from video_factory.config import Settings, load_settings
from video_factory.errors import BudgetError, ConfigError, InputError
from video_factory.models import Brief, Character, Line, Script, Shot, Word
from video_factory.pipeline import RESOLUTION
from video_factory.store import Store


def brief(**kw):
    return Brief(**{"idea": "a fox and the moon", **kw})


def shot(i, **kw):
    return Shot(**{"id": f"s{i:03d}", "visual": "ai_video", "duration": 5, "prompt": "a fox", **kw})


# --- settings
def test_env_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# note\nOPENROUTER_API_KEY='sk-abc'\nVF_MAX_PROJECT_USD=7 # cap\nexport VF_CONCURRENCY=2\n")
    s = load_settings(env)
    assert (s.openrouter_api_key, s.max_project_usd, s.concurrency) == ("sk-abc", 7, 2)
    assert "sk-abc" not in repr(s)


def test_bad_env_value(tmp_path):
    env = tmp_path / ".env"
    env.write_text("VF_MAX_DAILY_USD=lots\n")
    with pytest.raises(ConfigError, match="VF_MAX_DAILY_USD"):
        load_settings(env)


# --- data format
def test_limits():
    with pytest.raises(ValidationError):
        brief(duration_seconds=901)
    with pytest.raises(ValidationError, match="not a link"):
        brief(mode="film_commentary", source_media="https://example.com/film.mp4")
    with pytest.raises(ValidationError, match="limit"):
        Script(title="x", shots=[shot(i, duration=60) for i in range(16)])
    with pytest.raises(ValidationError, match="unknown speaker"):
        Script(title="x", shots=[shot(1, lines=[Line(speaker="ghost", text="boo")])])


# --- planner
def test_lengths_reach_target_and_keep_room_for_speech():
    shots = [shot(i, duration=2, lines=[Line(text="x" * 60)] if i == 1 else []) for i in range(1, 11)]
    planner.fit_lengths(shots, 45, 10)
    assert sum(s.duration for s in shots) == pytest.approx(45, abs=0.3)
    assert shots[0].duration >= planner.speech_seconds(shots[0].lines)


def test_finish_drops_invented_paths_and_voices():
    script = Script(title="t", characters=[Character(id="fox", name="Fox", look="red", voice_id="Invented123", reference_images=["/etc/passwd"])], shots=[shot(1)])
    done = planner.finish(script, brief(visuals="stills", duration_seconds=5), 10, None, {})
    assert done.characters[0].reference_images == [] and done.characters[0].voice_id is None
    assert done.shots[0].visual == "still"


def test_long_script_is_written_scene_by_scene():
    calls = []

    def ask(system, user, model, images):
        calls.append(model.__name__)
        if model is planner.Outline:
            return planner.Outline(title="t", scenes=[planner.Scene(summary="a", seconds=75) for _ in range(12)])
        return planner.SceneShots(shots=[shot(i, duration=7) for i in range(1, 12)])

    done = planner.write_script(brief(duration_seconds=900), max_ai=10, film=None, voices={}, ask=ask, tick=lambda: None)
    assert calls.count("SceneShots") == 12
    assert len({s.id for s in done.shots}) == 132
    assert done.planned_seconds == pytest.approx(900, abs=1)


def test_source_clip_snaps_to_cut_and_stays_inside_film():
    film = planner.Film(100, [(0, 10.2), (10.2, 100)], [Word(text="hi", start=1, end=2)], [])
    b = brief(mode="film_commentary", source_media="/x.mp4")
    script = Script(title="t", shots=[
        shot(1, visual="source_clip", source_start=10.6), shot(2, visual="source_clip", source_start=99, duration=8)])
    done = planner.check(script, b, film)
    assert [s.source_start for s in done.shots] == [10.2, 92]


def test_revision_keeps_untouched_shots():
    script = Script(title="t", shots=[shot(1), shot(2), shot(3)])

    def ask(system, user, model, images):
        return model(delete=["s002"], shots=[shot(9, prompt="new")], order=["s001", "s009", "s003"])

    done = planner.revise_script(script, "swap", brief(), max_ai=10, film=None, voices={}, ask=ask)
    assert [s.id for s in done.shots] == ["s001", "s009", "s003"]
    assert done.shots[0] == script.shots[0]


# --- queue and money
def test_one_job_per_project_and_cancel(tmp_path):
    db = Store(tmp_path)
    p = db.create(brief())
    db.enqueue(p.id, "render")
    with pytest.raises(InputError, match="already"):
        db.enqueue(p.id, "render")
    assert db.claim("plan") is None
    job = db.claim("render")
    assert db.beat(job["id"]) is False
    assert db.request_cancel(p.id)
    assert db.beat(job["id"]) is True


def test_dead_worker_is_replaced_and_old_one_stops(tmp_path, monkeypatch):
    db = Store(tmp_path)
    p = db.create(brief())
    db.enqueue(p.id, "render")
    job = db.claim("render")
    monkeypatch.setattr(store, "STALE_SECONDS", -1)
    assert db.reap() == 0  # this process is alive
    monkeypatch.setattr(store, "_alive", lambda pid: False)
    assert db.reap() == 1
    real = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: real + 1)
    assert db.claim("render")["id"] == job["id"]
    monkeypatch.setattr(os, "getpid", lambda: real)
    assert db.beat(job["id"]) is True


def test_budget(tmp_path):
    db = Store(tmp_path)
    p = db.create(brief())
    first = db.reserve(p.id, "clip", 6, project_cap=10, daily_cap=100)
    with pytest.raises(BudgetError, match="approved"):
        db.reserve(p.id, "clip", 5, project_cap=10, daily_cap=100)
    db.settle(first, 2.5)
    assert db.spent(p.id) == 2.5
    second = db.reserve(p.id, "clip", 5, project_cap=10, daily_cap=100)
    db.release(second)
    assert db.spent(p.id) == 2.5
    with pytest.raises(BudgetError, match="VF_MAX_DAILY_USD"):
        db.reserve(p.id, "clip", 5, project_cap=100, daily_cap=5)


@pytest.mark.parametrize("bad", ["../x", "a/b", "", "A b"])
def test_project_id_cannot_leave_the_folder(tmp_path, bad):
    with pytest.raises(InputError):
        Store(tmp_path).project_dir(bad)


def test_finished_videos_are_made_at_1080p_by_default(tmp_path):
    settings, quality = Settings(data_dir=tmp_path), Brief(idea="a storm").quality
    assert (settings.video_model(quality), RESOLUTION[quality]) == ("alibaba/happywan", "1080p")
