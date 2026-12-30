"""Nothing is bought twice, and money set aside never leaks. The services are replaced by small stand-ins."""

import json

import pytest

from video_factory.config import load_settings
from video_factory.errors import BudgetError, Cancelled, ProviderError
from video_factory.models import Brief, Character, Line, Script, Shot
from video_factory.pipeline import Studio
from video_factory.providers import images, llm, mock, video
from video_factory.store import Store


@pytest.fixture
def studio(monkeypatch):
    for key in ("OPENROUTER_API_KEY", "ELEVENLABS_API_KEY", "OPENRELAY_API_KEY"):
        monkeypatch.setenv(key, "fake-" + key.lower())
    models = {m.id: m for m in mock.video_models()}
    monkeypatch.setattr(video, "get_model", lambda s, name: models[name])
    monkeypatch.setattr(images, "generate_image", lambda s, label, out, **k: mock.image(label, out, "16:9"))
    settings = load_settings()
    store = Store(settings.data_dir)
    project = store.create(Brief(idea="test", duration_seconds=20, aspect="16:9"))

    def setup(p):
        p.video_model, p.resolution, p.approved_usd = "alibaba/wan-3.0", "720p", 10.0
        p.script = Script(
            title="T",
            characters=[Character(id="hero", name="Hero", look="Red coat")],
            shots=[Shot(id=f"s{i}", visual="ai_video", duration=5, prompt=f"shot {i}", lines=[Line(speaker="narrator", text="word " * 8)]) for i in range(4)],
        )  # fmt: skip

    store.update(project.id, setup)
    return lambda: Studio(settings, store, store.get(project.id))


class Service:
    """Orders with the same key are one order."""

    def __init__(self, monkeypatch, on_send=None, on_wait=None):
        self.orders, self.on_send, self.on_wait = {}, on_send, on_wait
        monkeypatch.setattr(video, "submit", self.submit)
        monkeypatch.setattr(video, "wait", self.wait)

    def submit(self, s, request, key, tick):
        job = self.orders.setdefault(key, video.RemoteJob("openrouter", f"job-{key}", request.model))
        if self.on_send:
            self.on_send()
        return job

    def wait(self, s, job, out, tick):
        if self.on_wait:
            self.on_wait()
        mock.video(out, label="x", seconds=5, resolution="480p", aspect="16:9", audio=False, tick=tick)
        return 0.5


def shoot(st):
    seconds = st.shot_seconds()
    raw = st.raw_paths(seconds)
    shot = st.script.shots[0]
    for c in shot.characters:
        st.make_sheet(c)
    st.make_shot(shot, seconds[shot.id], None, None, raw[shot.id], st._clips[shot.id])
    return raw[shot.id]


def once(error):
    left = [error]

    def go():
        if left:
            raise left.pop()

    return go


@pytest.mark.parametrize(
    "error", [Cancelled("stop"), KeyboardInterrupt(), ProviderError("broke", retryable=True)]
)
def test_order_interrupted_while_sending_is_not_bought_twice(studio, monkeypatch, error):
    service = Service(monkeypatch, on_send=once(error))
    with pytest.raises(type(error)):
        shoot(studio())
    assert shoot(studio()).is_file()
    assert len(service.orders) == 1
    st = studio()
    assert st.store.spent(st.p.id) == pytest.approx(0.5 + 0.06, abs=0.05)


@pytest.mark.parametrize("status", [401, 403, None])
def test_trouble_while_collecting_keeps_the_order(studio, monkeypatch, status):
    service = Service(monkeypatch, on_wait=once(ProviderError("no", status=status)))
    with pytest.raises(ProviderError):
        shoot(studio())
    assert studio().store.spent(studio().p.id) > 0.3
    shoot(studio())
    assert len(service.orders) == 1


@pytest.mark.parametrize("status,unsent", [(402, False), (None, True)])
def test_no_credit_or_no_connection_does_not_become_a_still(studio, monkeypatch, status, unsent):
    Service(monkeypatch, on_send=once(ProviderError("no", status=status, unsent=unsent)))
    st = studio()
    with pytest.raises(ProviderError):
        shoot(st)
    assert not list(st.assets.glob("shot-*"))
    assert st.store.spent(st.p.id) < 0.2
    assert shoot(studio()).is_file()


def test_a_failed_clip_becomes_a_still_with_a_warning(studio, monkeypatch):
    Service(monkeypatch, on_wait=once(video.ClipFailed("it broke")))
    st = studio()
    assert shoot(st).is_file()
    assert "moving still" in st.store.get(st.p.id).warnings[0]


def test_changing_one_line_leaves_the_other_footage_alone(studio):
    st = studio()
    st.plan_lengths = st.shot_seconds()
    before = st.raw_paths(st.plan_lengths)
    lengths = {s.id: (s.duration, st.plan_lengths[s.id]) for s in st.script.shots}
    st.store.update(st.p.id, lambda p: setattr(p, "lengths", lengths))

    def longer(p):
        p.script.shots[1].lines[0].text = "word " * 30

    st.store.update(st.p.id, longer)
    st = studio()
    after = st.raw_paths(st.shot_seconds())
    assert [k for k in before if before[k] != after[k]] == ["s1"]


def test_clip_is_reused_when_only_the_trim_changes(studio):
    st = studio()
    one, two = st.script.shots[0], st.script.shots[0]
    assert st.clip_paths(one, 4.6, "", []) == st.clip_paths(two, 4.9, "", [])
    assert st.clip_plan(one, 70)[1] == [30, 30, 10]


def test_estimate_covers_what_drawing_a_scene_sets_aside(studio, monkeypatch):
    def scene(p):
        p.script.shots = [p.script.shots[0].model_copy(update={"visual": "motion_graphics", "lines": []})]

    st = studio()
    st.store.update(st.p.id, scene)
    st = studio()
    price = next(x.usd for x in st.estimate().lines if x.item == "Code-drawn scenes")
    st.store.update(st.p.id, lambda p: setattr(p, "approved_usd", price))
    st = studio()
    monkeypatch.setattr(llm, "complete_json", lambda *a, **k: "ok")
    from video_factory.pipeline import SCENE_USD

    assert st.ask("", "", Script, [], item="drawing s0", usd=SCENE_USD) == "ok"


def test_script_work_has_one_allowance_per_project(studio, monkeypatch):
    st = studio()
    st.store.update(st.p.id, lambda p: setattr(p, "approved_usd", None))
    st = studio()

    def write(*a, on_cost, **k):
        on_cost(0.9)
        return "ok"

    monkeypatch.setattr(llm, "complete_json", write)
    with pytest.raises(BudgetError):
        for _ in range(10):
            st.ask("", "", Script, [], cap=st._planning_cap())
    assert 2.5 < st.store.spent(st.p.id) < 3.3


def test_a_paid_answer_counts_even_if_the_call_then_fails(studio, monkeypatch):
    def write(*a, on_cost, **k):
        on_cost(0.9)
        raise ProviderError("refused", status=400)

    monkeypatch.setattr(llm, "complete_json", write)
    st = studio()
    with pytest.raises(ProviderError, match="refused"):
        st.ask("", "", Script, [])
    assert st.store.spent(st.p.id) == pytest.approx(0.9)


def test_late_cancel_stops_the_automatic_render(studio):
    st = studio()
    job = st.store.enqueue(st.p.id, "plan")
    st.store.claim("plan")
    assert st.store.request_cancel(st.p.id)
    assert st.store.finish(job, "done") is False


def test_practice_project_stays_practice(studio):
    st = studio()
    st.store.update(st.p.id, lambda p: setattr(p, "mock", True))
    assert studio().s.mock is True
    assert json.loads(studio().p.model_dump_json())["mock"] is True
