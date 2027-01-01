"""Nothing is bought twice, and money set aside never leaks. The services are replaced by small stand-ins."""

import json

import pytest

from video_factory.config import load_settings
from video_factory.errors import BudgetError, Cancelled, MediaError, ProviderError
from video_factory.media import shots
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


@pytest.mark.parametrize("flows, changed", [(False, ["s1"]), (True, ["s1", "s2", "s3"])])
def test_changing_one_line_touches_only_the_clips_that_carry_on(studio, flows, changed):
    st = studio()
    st.store.update(st.p.id, lambda p: [setattr(s, "continue_from_previous", flows) for s in p.script.shots])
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
    assert [k for k in before if before[k] != after[k]] == changed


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


# --- explainer scenes
class Artist:
    """Stands in for the scene writer and the renderer. Each answer is the remarks of one try, or an error."""

    def __init__(self, monkeypatch, *answers):
        from video_factory import explainer
        from video_factory.pipeline import ExplainerScene

        self.answers, self.asked, self.drawn = list(answers), [], 0

        def write(s, system, user, model, **k):
            k["on_cost"](0.1)
            self.asked.append(user)
            return ExplainerScene(script=f"// try {len(self.asked)}") if model is ExplainerScene else model(html="bad")

        def render(script, out, **k):
            answer = self.answers[self.drawn]
            self.drawn += 1
            if isinstance(answer, Exception):
                raise answer
            out.write_text(script)
            return answer

        monkeypatch.setattr(llm, "complete_json", write)
        monkeypatch.setattr(explainer, "check_script", lambda script: [])
        monkeypatch.setattr(explainer, "render", render)


@pytest.fixture
def explained(studio):
    def change(p):
        p.script.shots = [p.script.shots[0].model_copy(update={"visual": "explainer", "motion": "it turns"})]
        p.script.explainer_style = "exploded-3d"

    st = studio()
    st.store.update(st.p.id, change)
    return studio


def draw(st):
    seconds = st.shot_seconds()
    shot, out = st.script.shots[0], next(iter(st.raw_paths(seconds).values()))
    st.make_shot(shot, seconds[shot.id], None, None, out, [])
    return out


def test_explainer_scene_is_redrawn_with_its_faults(explained, monkeypatch):
    artist = Artist(monkeypatch, MediaError("x is not defined"), ["two words overlap"], [])
    assert draw(explained()).read_text() == "// try 3"
    assert "x is not defined" in artist.asked[1] and "// try 1" in artist.asked[1] and "two words overlap" in artist.asked[2]
    assert "word word" in artist.asked[0], "the scene writer hears the narration"
    draw(explained())
    assert len(artist.asked) == 3, "a finished scene is not made again"


def test_explainer_scene_with_a_small_fault_beats_none(explained, monkeypatch):
    Artist(monkeypatch, ["a"], ["b"], MediaError("broken"))
    st = explained()
    out = draw(st)
    assert out.read_text() == "// try 2" and not list(out.parent.glob("tmp-*"))


def test_no_money_for_another_try_keeps_the_scene(explained, monkeypatch):
    from video_factory.pipeline import EXPLAINER_USD

    artist = Artist(monkeypatch, ["a"], [])
    st = explained()
    st.store.update(st.p.id, lambda p: setattr(p, "approved_usd", EXPLAINER_USD))
    assert draw(explained()).read_text() == "// try 1" and len(artist.asked) == 1


def test_explainer_scene_that_never_works_becomes_a_simpler_one(explained, monkeypatch):
    Artist(monkeypatch, *[MediaError("broken")] * 3)
    st = explained()
    drawn = []
    monkeypatch.setattr(Studio, "make_motion", lambda self, shot, seconds, out: drawn.append(shot.id))
    draw(st)
    assert drawn == ["s0"] and "simpler drawing" in " ".join(st.store.get(st.p.id).warnings)


def test_estimate_has_explainer_scenes_and_no_video(explained):
    from video_factory.pipeline import EXPLAINER_USD

    lines = {x.item: x.usd for x in explained().estimate().lines}
    assert lines["Explainer scenes"] == EXPLAINER_USD and "Video" not in lines and "Pictures" not in lines


def chain_of(studio, *shots):
    st = studio()
    st.store.update(st.p.id, lambda p: setattr(p.script, "shots", list(shots)))
    return [[s.id for s in group] for group in studio()._chain()]


def a_shot(name, visual="ai_video", **more):
    return Shot(id=name, visual=visual, duration=4, prompt=name, **more)


def test_every_clip_carries_on_from_the_generated_one_before(studio):
    assert chain_of(studio, a_shot("a"), a_shot("b"), a_shot("c")) == [["a", "b", "c"]]
    # Code-drawn scenes in between do not break the flow; a still hands over its last picture.
    drawn = a_shot("m", "motion_graphics"), a_shot("e", "explainer")
    assert chain_of(studio, a_shot("a"), *drawn, a_shot("b")) == [["a", "b"], ["m"], ["e"]]
    assert chain_of(studio, a_shot("a"), a_shot("p", "still"), a_shot("b")) == [["a"], ["p", "b"]]
    # A new scene, and real footage, start from a new picture.
    assert chain_of(studio, a_shot("a"), a_shot("b", continue_from_previous=False), a_shot("c")) == [["a"], ["b", "c"]]
    assert chain_of(studio, a_shot("a"), a_shot("f", "source_clip", source_start=1), a_shot("b")) == [["a"], ["f"], ["b"]]


@pytest.mark.parametrize("model, sheets", [("alibaba/wan-3.0", 0), ("meta/muse-video-2", 1)])
def test_next_clip_gets_the_last_picture_and_no_new_one(studio, monkeypatch, model, sheets):
    known = video.VideoModel("meta/muse-video-2", (4, 5), ("720p",), ("16:9",), (), ("text", "image"), True, {"video_output_seconds_720p": "0.08"})
    usual = video.get_model
    monkeypatch.setattr(video, "get_model", lambda s, name: known if name == known.id else usual(s, name))
    service, sent, starts = Service(monkeypatch), [], []
    monkeypatch.setattr(video, "submit", lambda s, r, key, tick: (sent.append(r), service.submit(s, r, key, tick))[1])
    real = shots.last_frame
    monkeypatch.setattr(shots, "last_frame", lambda clip, out, **k: (starts.append((clip, out)), real(clip, out, **k))[1])
    st = studio()
    st.store.update(st.p.id, lambda p: (setattr(p, "video_model", model), [s.characters.append("hero") for s in p.script.shots]))
    st = studio()
    st.make_sheet("hero")
    seconds = st.shot_seconds()
    raw = st.raw_paths(seconds)
    first, second = st.script.shots[:2]
    st.make_shot(first, seconds["s0"], None, None, raw["s0"], st._clips["s0"])
    st.make_shot(second, seconds["s1"], None, raw["s0"], raw["s1"], st._clips["s1"])
    assert starts == [(raw["s0"], sent[1].first_frame)]
    assert not st.picture_path(second).is_file()
    assert "without a cut" in sent[1].prompt and "without a cut" not in sent[0].prompt
    assert [len(r.references) for r in sent] == [0, sheets]


def test_a_failed_clip_in_a_chain_holds_the_last_picture(studio, monkeypatch):
    service = Service(monkeypatch)
    st = studio()
    seconds = st.shot_seconds()
    raw = st.raw_paths(seconds)
    first, second = st.script.shots[:2]
    st.make_shot(first, seconds["s0"], None, None, raw["s0"], st._clips["s0"])
    service.on_wait = once(video.ClipFailed("it broke"))
    st.make_shot(second, seconds["s1"], None, raw["s0"], raw["s1"], st._clips["s1"])
    assert raw["s1"].is_file() and "moving still" in st.store.get(st.p.id).warnings[0]


def test_estimate_has_one_picture_for_each_flowing_scene(studio):
    lines = {x.item: x.detail for x in studio().estimate().lines}
    assert lines["Pictures"] == "1 pictures" and lines["Video"].startswith("4 clips")
