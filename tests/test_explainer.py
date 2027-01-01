import re
import subprocess

import pytest
from PIL import Image

from video_factory import explainer, motion, planner
from video_factory.errors import MediaError
from video_factory.models import Brief, Line, Script, Shot

MISSING = explainer.available()
needs_renderer = pytest.mark.skipif(MISSING is not None, reason=str(MISSING))

GOOD = """import { ExplainerStage } from "/core/runtime/stage.js";
import { THREE, createPhysicalWorld, PhysicalMaterials } from "/core/runtime/physical-world.js";
const stage = new ExplainerStage({ id: "box", title: "Box", duration: 99, fps: 30, bg: "#fff" });
const world = createPhysicalWorld("gallery-daylight");
const box = new THREE.Mesh(new THREE.BoxGeometry(3, 3, 3), PhysicalMaterials.stone("#d9482b"));
box.position.y = 1.5;
world.scene.add(box);
stage.start((t, st) => {
  box.rotation.y = t;
  world.camera.lookAt(0, 1.5, 0);
  world.renderToStage(st);
  st.drawText("A box", st.safe.x + 20, st.safe.y + 80, { size: 64, color: "#111" });
});
"""


def brief(**kw):
    return Brief(**{"idea": "How does a compass find north?", **kw})


def script(*visuals, **kw):
    shots = [Shot(id=f"s{i}", visual=v, duration=10, prompt="a needle turns") for i, v in enumerate(visuals, 1)]
    return Script(title="The compass", shots=shots, **kw)


def still(path, second, out):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(second), "-i", str(path), "-frames:v", "1", str(out)], check=True)
    return Image.open(out).convert("RGB")


# --- when it is used
def test_who_decides():
    assert planner.explains(brief()) is None
    assert planner.explains(brief(visuals="explainer")) is True
    assert planner.explains(brief(style="kurzgesagt-cosmos")) is True
    for visuals in ("mixed", "ai_video", "stills", "motion_graphics"):
        assert planner.explains(brief(visuals=visuals)) is False
    assert planner.explains(brief(mode="fan_crossover")) is False
    assert planner.explains(brief(mode="film_commentary", source_media="/a.mp4", visuals="explainer")) is False


def test_writer_is_told_to_decide_only_when_it_is_open():
    asked = planner._rules(brief(), 10, {})
    assert "First decide what this is" in asked and "- lesics-engineering-3d:" in asked
    assert "Do not use `explainer` shots" in planner._rules(brief(visuals="mixed"), 10, {})
    assert "Do not use `explainer` shots" in planner._rules(brief(), 10, {}, "")
    chosen = planner._rules(brief(), 10, {}, "blackhole-glsl")
    assert "The explainer_style is blackhole-glsl." in chosen and "- lesics-engineering-3d:" not in chosen


def test_topic_script_becomes_explainer_throughout():
    done = planner.finish(script("explainer", "still", explainer_style="exploded-3d"), brief(duration_seconds=20), 10, None, {})
    assert [s.visual for s in done.shots] == ["explainer", "explainer"] and done.explainer_style == "exploded-3d"


def test_story_script_keeps_its_pictures():
    done = planner.finish(script("ai_video", "still"), brief(duration_seconds=20), 10, None, {})
    assert [s.visual for s in done.shots] == ["ai_video", "still"] and done.explainer_style == ""


def test_explainer_is_kept_out_when_other_visuals_were_asked_for():
    done = planner.finish(script("explainer", explainer_style="exploded-3d"), brief(visuals="ai_video"), 10, None, {})
    assert done.shots[0].visual == "motion_graphics" and done.explainer_style == ""


def test_callers_own_script_gets_a_style_that_exists():
    done = planner.check(script("explainer", "still", explainer_style="no-such-style"), brief(), None)
    assert done.explainer_style in explainer.styles() and [s.visual for s in done.shots] == ["explainer", "still"]


def test_long_topic_keeps_one_style():
    asked = []

    def ask(system, user, model, images):
        asked.append(user)
        if model is planner.Outline:
            return model(title="t", explainer_style="nasa-cosmos-sim", scenes=[{"summary": "a", "seconds": 75}] * 4)
        line = Line(text="x" * 300)
        return model(shots=[Shot(id="x", visual="explainer", duration=20, prompt="p", lines=[line]) for _ in range(4)])

    done = planner.write_script(brief(duration_seconds=300), max_ai=10, film=None, voices={}, ask=ask, tick=lambda: None)
    assert done.explainer_style == "nasa-cosmos-sim" and {s.visual for s in done.shots} == {"explainer"}
    assert "First decide" in asked[0]
    assert all("The explainer_style is nasa-cosmos-sim." in u and "First decide" not in u for u in asked[1:])


# --- styles
def test_every_style_is_complete():
    assert len(explainer.styles()) == 55
    for name in explainer.styles():
        sample = explainer.sample(name)
        assert explainer.check_script(sample) == [], name
        assert sample in explainer.guide(name)
    assert "ExplainerStage" in (explainer.ENGINE_DIR / "runtime" / "stage.js").read_text()
    assert "MIT License" in (explainer.ENGINE_DIR / "LICENSE").read_text()


@pytest.mark.parametrize(
    "topic, fits",
    [
        ("How light bends", {explainer.DEFAULT_STYLE}),
        ("How neural networks and language models learn", {"llm-transformer-3d"}),
        ("How an electric motor works", {"lesics-engineering-3d"}),
        ("zzz qqq", {explainer.DEFAULT_STYLE}),
    ],
)
def test_style_for_a_topic(topic, fits):
    assert explainer.choose("", topic) in fits


# --- checking a scene
@pytest.mark.parametrize(
    "change, says",
    [
        (lambda s: s.replace("rotation.y = t", "rotation.y = Math.random()"), "Math.random"),
        (lambda s: 'import x from "https://cdn.example.com/x.js";\n' + s, "does not exist"),
        (lambda s: 'import x from "/core/runtime/glb-loader.js";\n' + s, "does not exist"),
        (lambda s: s + 'const m = await import("./x.js");', "import()"),
        (lambda s: s + 'fetch("/x");', "network"),
        (lambda s: s.replace("stage.start(", "go("), "stage.start"),
        (lambda s: "```js\n" + s, "code fence"),
        (lambda s: " ", "empty"),
    ],
)
def test_refused(change, says):
    assert any(says in p for p in explainer.check_script(change(GOOD)))


def test_good_script_passes():
    assert explainer.check_script(GOOD) == []


# --- rendering
@needs_renderer
@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080), (1080, 1080)])
def test_scene_fills_every_frame_shape(tmp_path, size):
    out = tmp_path / "a.mp4"
    assert explainer.render(GOOD, out, size=size, seconds=1) == []
    first, last = still(out, 0, tmp_path / "1.png"), still(out, 0.9, tmp_path / "2.png")
    assert first.size == size and first.tobytes() != last.tobytes()
    r, g, b = first.getpixel((size[0] // 2, size[1] // 2))
    assert r > g + 40 and r > b + 40, "the red box is in the middle"
    assert min(first.getpixel((5, 5))) > 180 and min(first.getpixel((size[0] - 5, 5))) > 180, "no empty bars"


@needs_renderer
def test_layout_mistakes_are_reported_and_the_video_kept(tmp_path):
    extra = """
  st.drawText("Under the captions", 300, st.H * 0.86, { size: 50, color: "#111" });
  st.drawText("First words", 300, 300, { size: 50, color: "#111" });
  st.drawText("Other words", 310, 305, { size: 50, color: "#111" });
  st.drawText("A long line that leaves the frame", st.W - 200, 500, { size: 60, color: "#111" });
});
"""
    out = tmp_path / "a.mp4"
    remarks = " ".join(explainer.render(re.sub(r"\}\);\s*$", extra, GOOD), out, size=(1920, 1080), seconds=0.5))
    assert out.is_file()
    for words in ("where the captions go", "on top of each other", "run off the frame"):
        assert words in remarks


@needs_renderer
@pytest.mark.parametrize(
    "broken, says",
    [
        (GOOD.replace("box.rotation.y = t;", "nothing.here = t;"), "nothing is not defined"),
        (GOOD.replace("const world =", "const world ="[:-2] + " = ="), "could not|failed"),
    ],
)
def test_broken_scene_is_explained(tmp_path, broken, says):
    with pytest.raises(MediaError, match=says):
        explainer.render(broken, tmp_path / "a.mp4", size=(1920, 1080), seconds=0.5)
    assert not (tmp_path / "a.mp4").exists()


@needs_renderer
def test_scene_cannot_reach_the_network_or_files(tmp_path, monkeypatch):
    """The checks on the text are switched off here: the browser's own limits must hold alone."""
    monkeypatch.setattr(explainer, "check_script", lambda s: [])
    probe = """
const tries = await Promise.allSettled([
  fetch("https://example.com/"), fetch("http://127.0.0.1:9/"), fetch("file:///etc/hosts"), import("https://example.com/x.js"),
]);
if (tries.some((x) => x.status === "fulfilled")) throw new Error("GOT OUT");
if (!tries.every((x) => x.status === "rejected")) throw new Error("GOT OUT");
console.error("VF-LAYOUT all four refused");
"""
    try:
        said = " ".join(explainer.render(GOOD + probe, tmp_path / "a.mp4", size=(1920, 1080), seconds=0.5))
    except MediaError as e:  # the refusals themselves are logged as page errors
        said = str(e)
    assert "GOT OUT" not in said
    assert re.search("refused|Security Policy|ERR_|Failed", said), said


def test_motion_scenes_still_refuse_imports():
    html = motion.EXAMPLE_HTML.replace("const DURATION = 4;", 'import x from "three"; const DURATION = 4;')
    assert motion.check_html(html.replace("import x", "\nimport x"))
