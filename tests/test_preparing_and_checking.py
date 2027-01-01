"""Research, a reference video, and the check before handing over."""

import json
from dataclasses import replace

import httpx
import pytest

from test_archive import colours
from test_media_shots import make
from test_money import studio  # noqa: F401 - a fixture
from test_providers_llm import OK, claude, reply, server  # noqa: F401 - a fixture
from test_server import call
from video_factory import reference, research, review, worker
from video_factory import server as tools
from video_factory.errors import ProviderError
from video_factory.media import film
from video_factory.models import Beat, Brief, Fact, Line, Recipe, Research, Script, Shot, Word
from video_factory.pipeline import Finished, Studio
from video_factory.planner import Extras
from video_factory.providers import llm
from video_factory.providers.speech import estimate_words

FOUND = Research(
    states_facts=True,
    facts=[
        Fact(fact="Light needs 499 seconds from the Sun", source="NASA", url="https://example.org/sun"),
        Fact(fact="The Sun is a star", source="NASA", url="https://example.org/sun"),
        Fact(fact="x", source="bad", url="javascript:alert(1)"),
    ],
    beware=["It is not 8 minutes exactly"],
)


# --- research
def test_when_research_is_wanted():
    assert research.wanted(Brief(idea="why rain falls"))
    assert not research.wanted(Brief(idea="why rain falls", research="off"))
    assert not research.wanted(Brief(idea="goku meets someone", mode="fan_crossover"))
    assert research.wanted(Brief(idea="goku meets someone", mode="fan_crossover", research="on"))


def test_research_reaches_the_writer_and_the_source_list():
    text = research.instructions(FOUND)
    assert "499 seconds" in text and "not 8 minutes" in text and "example.org" not in text
    assert research.sources(FOUND) == ["NASA: https://example.org/sun"]
    assert research.instructions(Research(states_facts=False)) == "" and research.sources(None) == []


def test_research_is_bought_once_and_may_fail(studio, monkeypatch):  # noqa: F811
    asked = []

    def answer(s, system, user, model, *, web=False, on_cost=None, **k):
        asked.append(web)
        if len(asked) == 1:
            raise ProviderError("search is down", status=503)
        on_cost(0.07)
        return FOUND

    monkeypatch.setattr(llm, "complete_json", answer)
    st = studio()
    assert st.look_up() is None and "search is down" in st.p.warnings[0]
    assert st.look_up() == FOUND
    assert studio().look_up() == FOUND and asked == [True, True]
    assert studio().store.spent(st.p.id, "web research") == pytest.approx(0.07)
    assert "https://example.org/sun" in studio().description()


def test_web_search_at_openrouter(server, monkeypatch, tmp_path):  # noqa: F811
    _, calls, _ = server(httpx.Response(400, json={"error": {"message": "no schema with tools"}}), reply('{"states_facts": false}'))
    from video_factory.config import Settings

    llm.complete_json(Settings(data_dir=tmp_path, openrouter_api_key="k"), "s", "u", Research, tick=lambda: None, web=True)
    assert calls[0]["tools"][0]["type"] == "openrouter:web_search" and calls[1]["tools"], "kept when the schema is refused"


def test_web_search_with_claude(monkeypatch, tmp_path):
    seen, ask = claude(monkeypatch, tmp_path, OK | {"structured_output": {"name": "fox", "count": 1}})
    ask()
    assert "--allowedTools" not in seen["args"]
    real = llm.complete_json
    monkeypatch.setattr(llm, "complete_json", lambda *a, **k: real(*a, **k, web=True))
    ask()
    args = seen["args"]
    assert args[args.index("--tools") + 1] == args[args.index("--allowedTools") + 1] == "WebSearch"


# --- a video to take after
RECIPE = Recipe(hook="a question", beats=[Beat(start=0, end=3, does="asks"), Beat(start=3, end=9, does="answers")], look="flat", words="calm", ending="calls back")


def test_pace_is_measured_and_stretched(tmp_path):
    source = colours(tmp_path / "liked.mp4", "red", "blue", "green")
    pace, scenes = reference.measure(source, estimate_words("one two three four five six seven eight nine ten", 6), lambda: None)
    assert pace.lengths == pytest.approx((3, 3, 3), abs=0.1) and pace.aspect == "16:9" and pace.words_per_minute
    assert len(reference.draw(source, scenes, tmp_path, "r", lambda: None)) == 1
    text = reference.instructions(pace, RECIPE, 18)
    assert "about 6 shots" in text and "6 to 18 s: answers" in text


def test_quiet_cuts_are_found_but_movement_is_not(tmp_path):
    dark = colours(tmp_path / "dark.mp4", "0x101830", "0x18244a", "0x0c1020")
    assert film.cuts_between(dark, 0, 9, lambda: None) == pytest.approx([3, 6], abs=0.05)
    assert film.cuts_between(dark, 2, 5, lambda: None) == pytest.approx([3], abs=0.05)
    moving = make(tmp_path / "moving.mp4", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=4", "-pix_fmt", "yuv420p")
    assert film.cuts_between(moving, 0, 4, lambda: None) == []


def test_new_video_has_the_length_and_shape_of_the_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("VF_MOCK", "1")

    def work_now(settings, store):
        for lane in worker.LANES:
            while job := store.claim(lane):
                worker.run_job(settings, store, job)

    monkeypatch.setattr(tools, "ensure_worker", work_now)
    monkeypatch.setattr(worker, "ensure_worker", work_now)
    source = colours(tmp_path / "liked.mp4", "red", "blue", "green")
    seen = []
    real = Studio.prepare
    monkeypatch.setattr(Studio, "prepare", lambda *a: (seen.append(real(*a)), seen[-1])[1])
    s = call("create_video", idea="A storm", reference_media=str(source))
    assert s["status"] == "awaiting_approval" and s["planned_seconds"] > 5
    assert "about 3 shots" in seen[0].text and isinstance(seen[0], Extras)
    from video_factory.store import Store

    brief = Store(tools.load_settings().data_dir).get(s["project_id"]).brief
    assert (brief.duration_seconds, brief.aspect) == (9, "16:9")


# --- the check
def words_at(text, start, seconds):
    return [Word(text=w.text, start=w.start + start, end=w.end + start) for w in estimate_words(text, seconds)]


SAY = ["The harbour sleeps under a silver moon tonight.", "Nobody saw the boat leave before the sun came up."]


def spoken_script():
    return Script(title="T", shots=[Shot(id=f"s{i}", visual="still", duration=4, prompt="p", lines=[Line(text=t)]) for i, t in enumerate(SAY)])


def test_speech_is_compared_with_the_script():
    spans = [review.Span("s0", 0, 4), review.Span("s1", 4, 4)]
    good = words_at(SAY[0].upper(), 0, 3.5) + words_at(SAY[1].replace("before", "'fore"), 4, 3.5)
    assert review.check_speech(spoken_script(), good, spans) == []
    wrong = words_at(SAY[0], 0, 3.5) + words_at("Buy two and get a third one free, only here", 4, 3.5)
    found = review.check_speech(spoken_script(), wrong, spans)
    assert len(found) == 1 and "s1 (4s)" in found[0]
    assert len(review.check_speech(spoken_script(), [], spans)) == 2


def test_captions_that_nobody_can_read():
    assert review.check_captions(words_at(SAY[1], 0, 4), 5) == []
    assert "too fast" in review.check_captions(words_at(SAY[1], 0, 1), 5)[0]
    assert "after the video" in review.check_captions(words_at(SAY[1], 0, 4), 2)[0]


def fault(shot, severity="serious", fix="Show a boat."):
    return review.Fault(shot_id=shot, severity=severity, problem="blank", fix=fix)


def test_only_some_shots_are_made_again():
    script = Script(
        title="T",
        shots=[
            Shot(id="a", visual="ai_video", duration=4, prompt="p"),
            Shot(id="b", visual="ai_video", duration=4, prompt="p", continue_from_previous=True),
            Shot(id="c", visual="source_clip", duration=4, source_start=1),
            *[Shot(id=f"d{i}", visual="still", duration=4, prompt="p") for i in range(5)],
        ],
    )
    faults = [fault(i) for i in ("a", "b", "b", "c")] + [fault("d0", "minor"), fault("d1", fix="")] + [fault(f"d{i}") for i in (2, 3, 4)]
    assert [f.shot_id for f in review.repairable(script, faults)] == ["a", "b", "d2", "d3", "d4"]


@pytest.fixture
def checked(studio, monkeypatch, tmp_path):  # noqa: F811
    """A project whose cutting and checks are stand-ins. `answers` are the faults that each look finds."""

    def run(*answers, second=None, quality_check="fix"):
        cuts, left = [], list(answers)
        st = studio()
        st.s = replace(st.s, quality_check=quality_check)

        def cut(self, stage):
            cuts.append([s.prompt for s in self.script.shots])
            if len(cuts) == 2 and second:
                raise second
            out = self.dir / "output"
            out.mkdir(exist_ok=True)
            return Finished(out / "v.mp4", 20, 20, [], [], True)

        monkeypatch.setattr(Studio, "cut", cut)
        monkeypatch.setattr(Studio, "inspect", lambda self, done, only=None: ([], left.pop(0), ["Checked: all."]))
        st.render(lambda *a: None)
        return studio().p, cuts

    return run


def test_serious_fault_is_made_again_once(checked):
    p, cuts = checked([fault("s1"), fault("s0", "minor")], [])
    assert len(cuts) == 2 and cuts[1][1].endswith("Important: Show a boat.") and cuts[1][0] == cuts[0][0]
    assert p.status == "done" and p.takes == {"s1": 2} and p.warnings == []
    assert p.quality[1].startswith("Made again: s1") and "Small remark on s0" in p.quality[-1]


def test_fault_that_stays_is_reported(checked):
    p, cuts = checked([fault("s1")], [fault("s1")])
    assert len(cuts) == 2 and p.status == "done" and p.warnings == ["Check this: Shot s1: blank"]


def test_first_version_is_handed_over_if_the_repair_fails(checked):
    p, _ = checked([fault("s1")], second=ProviderError("down"))
    assert p.status == "done" and p.takes == {} and "Important" not in p.script.shots[1].prompt
    assert "first version is kept" in p.warnings[0]


def test_repair_stays_inside_the_approved_amount(checked, studio):  # noqa: F811
    studio().store.update(studio().p.id, lambda p: setattr(p, "approved_usd", 0.01))
    p, cuts = checked([fault("s1")])
    assert len(cuts) == 1 and p.takes == {} and "costs about" in p.warnings[0]


def test_clips_that_follow_a_repair_are_looked_at_again(checked):
    p, _ = checked([fault("s1"), fault("s2", "minor"), fault("s0", "minor")], [fault("s3", "minor")])
    remarks = [q[:18] for q in p.quality if q.startswith("Small")]
    assert remarks == ["Small remark on s0", "Small remark on s3"]


def test_the_later_fault_is_chosen_when_money_is_short(studio):  # noqa: F811
    st = studio()
    whole, last = [], []
    for name, into in (("s0", whole), ("s3", last)):
        before = st.p
        lengths = st.shot_seconds()
        for path in st.raw_paths(lengths).values():
            path.touch()
        for clips in st._clips.values():
            for clip in clips:
                clip.touch()
        st.repair([fault(name)])
        into.append(st.estimate().total_usd)
        st._put_back(before)
    assert whole[0] > 3 * last[0]
    st.p = st.store.update(st.p.id, lambda p: setattr(p, "approved_usd", last[0] + 0.01))
    assert [f.shot_id for f in st.affordable([fault("s0"), fault("s3")])] == ["s3"]
    assert "s0 should be made again" in st.p.warnings[0]


def test_report_only(checked):
    p, cuts = checked([fault("s1")], quality_check="report")
    assert len(cuts) == 1 and p.warnings == ["Check this: Shot s1: blank"]


def test_a_check_that_fails_does_not_fail_the_video(studio, monkeypatch, tmp_path):  # noqa: F811
    source = colours(tmp_path / "v.mp4", "red", "blue")
    monkeypatch.setattr(llm, "complete_json", lambda *a, **k: (_ for _ in ()).throw(ProviderError("busy", status=503)))
    monkeypatch.setattr("video_factory.pipeline.speech.transcribe", lambda *a: [])
    st = studio()
    st.size = (320, 180)
    spans = [review.Span("s0", 0, 3), review.Span("s1", 3, 3)]
    problems, faults, notes = st.inspect(Finished(source, 6, 6, spans, [], True))
    assert faults == [] and "not checked automatically: busy" in st.p.warnings[0]
    assert sum("hard to understand" in p for p in problems) == 2 and "spoken words" in notes[0]
    assert json.dumps(notes)
