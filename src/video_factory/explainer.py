"""Scenes for videos that explain a topic, made with the explainer-video engine (third_party/explainer-video, MIT).

A language model writes one JavaScript module per scene, in one of the engine's styles. The module is rendered by
motion.py, with the same protection as every other scene: no network, no access to the user's files or settings.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import motion
from .config import ROOT, Settings
from .errors import ConfigError, InputError, MediaError
from .models import FPS, SIZES

ENGINE_DIR = ROOT / "third_party" / "explainer-video"
THREE_DIR = motion.MOTION_DIR / "node_modules" / "three"
THREE_VERSION = "0.170.0"
ENGINE = "explainer-video 204b6be, adapter 1"  # part of the name of finished scenes: change it to have them redrawn
DEFAULT_STYLE = "clean-vector-explainer"
MAX_SCRIPT_BYTES = 200_000
_ADDONS = (
    "examples/jsm/geometries/RoundedBoxGeometry.js",
    "examples/jsm/environments/RoomEnvironment.js",
    "examples/jsm/objects/MarchingCubes.js",
    "examples/jsm/utils/BufferGeometryUtils.js",
)
_COMMON = frozenset(
    "the a an and or of to in on for with from is are was were be how why what when where who that this these those it its "
    "your you we they i as at by into about explain explains explained explaining explainer video short make made does do "
    "can work works working one two each over between through out up not".split()
)


@dataclass(frozen=True)
class Style:
    id: str
    title: str
    best_for: tuple[str, ...]
    palette: tuple[str, ...]

    @property
    def folder(self) -> Path:
        return ENGINE_DIR / "styles" / self.id


@lru_cache(maxsize=1)
def styles() -> dict[str, Style]:
    found = {}
    for path in sorted((ENGINE_DIR / "styles").glob("*/style.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        found[path.parent.name] = Style(
            path.parent.name, data["titleEn"], tuple(data["bestForEn"]), tuple(data.get("palette", ()))
        )
    return found


def catalogue() -> str:
    """One line per style, for the script writer to choose from."""
    return "\n".join(f"- {s.id}: {s.title}. For {'; '.join(s.best_for)}" for s in styles().values())


def _stems(text: str) -> set[str]:
    words = re.findall(r"[a-z]{3,}", text.lower())
    return {re.sub(r"(?:ies|es|s|ing|ed|al|ic|ical)$", "", w) for w in words if w not in _COMMON}


def choose(wanted: str, text: str) -> str:
    """The wanted style if it exists, else the one whose subjects share most words with the text."""
    wanted = wanted.strip().lower()
    if wanted in styles():
        return wanted
    topic = _stems(text)
    subjects = _subjects()
    spread = Counter(word for words in subjects.values() for word in words)
    # One shared word is often chance ("bend" in "bend light" and in "bending beams"), so ask for two.
    scores = {k: sum(1 / spread[w] for w in topic & words) for k, words in subjects.items() if len(topic & words) > 1}
    return max(scores, key=lambda k: scores[k], default=DEFAULT_STYLE)


@lru_cache(maxsize=1)
def _subjects() -> dict[str, set[str]]:
    found = {}
    for s in styles().values():
        data = json.loads((s.folder / "style.json").read_text(encoding="utf-8"))
        found[s.id] = _stems(" ".join([s.title, *s.best_for, data.get("taglineEn", ""), data.get("demoTitleEn", "")]))
    return found


def available(settings: Settings | None = None) -> str | None:
    """None when explainer scenes can be rendered, else the reason with the command that fixes it."""
    if reason := motion.available(settings):
        return reason
    try:
        installed = json.loads((THREE_DIR / "package.json").read_text(encoding="utf-8")).get("version")
    except (OSError, ValueError):
        installed = None
    if installed != THREE_VERSION:
        return f"three.js {THREE_VERSION} is not installed. Run: {motion.INSTALL_COMMAND}"
    if DEFAULT_STYLE not in styles():
        return f"{ENGINE_DIR} is incomplete. Restore it from the project's source."
    return None


# --- what the scene writer is told --------------------------------------------------------------------------------


def _exports(source: str) -> list[str]:
    """The exported functions of a runtime file, each with its parameters, on one line."""
    found = []
    for match in re.finditer(r"^export function (\w+)\(", source, re.MULTILINE):
        depth, end = 1, match.end()
        while depth and end < len(source):
            depth += {"(": 1, ")": -1}.get(source[end], 0)
            end += 1
        arguments = re.sub(r"//[^\n]*", "", source[match.end() : end - 1])
        found.append(f"{match[1]}({re.sub(r'\s+', ' ', arguments).strip()})")
    return found


@lru_cache(maxsize=1)
def _reference() -> str:
    notes = {
        "stage": "",
        "motion": "Also: TAU; Easing.{linear, easeInCubic, easeOutCubic, easeInOutCubic, easeOutQuart, ...}",
        "cinema": "",
        "cinema-fx": "",
        "primitives": "",
        "sketch-fx": "",
        "physical-world": "Also: THREE, PhysicalMaterials.{paper, stone, brushedMetal, glass, matteCeramic}. Presets: gallery-daylight, "
        "stratosphere-noon, desert-monument, sunlit-concrete, sunset-ocean, noir-maquette. createPhysicalWorld returns {scene, camera, "
        "sun, renderer, renderToStage(st), projectWorldToStage(st, vec3)}",
        "three-helpers": "createThreeStage returns {scene, camera, renderer, lights, render(), project(vec3)}; it draws behind the canvas",
        "shaders": "createShaderBackdrop draws behind the canvas",
    }
    parts = []
    for name, note in notes.items():
        functions = _exports((ENGINE_DIR / "runtime" / f"{name}.js").read_text(encoding="utf-8"))
        functions = [f for f in functions if not f.startswith(("drawCorporate", "drawBoringCorporate", "parseAspect", "drawPhysicalCaption", "drawStyledCaptions"))]
        if functions or note:
            parts.append(f'"/core/runtime/{name}.js"\n  ' + "\n  ".join([*functions, *([note] if note else [])]))
    return "\n".join(parts)


_RULES = """You are the animator of an explainer film. You write ONE scene of it as a JavaScript module for the explainer-video
engine. The module is rendered frame by frame at 30 fps, seeked in any order, to silent video. Voice, captions, music and
sound effects are added later by others.

CONTRACT
- `import { ExplainerStage } from "/core/runtime/stage.js";` Then create ONE stage: `const stage = new ExplainerStage({ id, title,
  duration, fps: 30, bg })`, build your objects once, and finish with `stage.start((t, st) => { ... })`.
- The callback draws the whole picture for the time t in seconds, from t alone. Never keep state between frames.
- Draw with `st.ctx` (2D canvas, cleared before each frame). `st.W`, `st.H` are the frame's size. Lay everything out for the exact
  frame size you are given. For 3D use Three.js, and draw its canvas into `st.ctx` (renderToStage does this) or behind it.
- Allowed imports: "three", "/core/runtime/<file>.js" as listed below, and "/node_modules/three/" +
  "examples/jsm/geometries/RoundedBoxGeometry.js", "examples/jsm/environments/RoomEnvironment.js",
  "examples/jsm/objects/MarchingCubes.js" or "examples/jsm/utils/BufferGeometryUtils.js". Nothing else exists.
- Forbidden: Math.random, Date, performance.now, timers, requestAnimationFrame, fetch, import(), eval, URLs, image, model or font
  files, and waiting for anything to load. For randomness use createRng(seed) or noise2D.
- All words go through st.drawText(text, x, y, {size, weight, family, color, align, baseline, alpha, maxWidth, letterSpacing}),
  st.drawParagraph(text, x, y, maxWidth, lineHeight, options) or st.drawChip(label, x, y, options): these are checked for
  overlaps and edges. Text drawn as decoration on an object, such as a dial's digits, gets {decorative: true}.
- st.safe {x, y, w, h, left, right, top, bottom} is where words may go. Captions are added below st.safe.bottom:
  the picture should continue there, but put no words or key objects there, and never draw the narration or a caption yourself.
  drawChapterRail, a progress bar, a title card, a logo or a channel name are not wanted either.

DIRECTION
- Explain by showing. Turn the idea into a physical thing or place that does something, and let the viewer see cause and effect.
  With the words hidden, the scene must still make sense. No slides, bullet lists or rows of boxes.
- Be right: proportions, directions, order of steps, numbers and names must be true. Where the picture is schematic, keep it plainly so.
- Follow the narration. Each thing appears or changes exactly when its word is spoken, using the times given. A new beat every
  3 to 5 seconds: a move, a cut, a reveal or a change of scale. Use clear acts inside the scene when it is long.
- The first frame is already a full, good-looking picture. Something moves in every frame. Land a beat, then hold it for a second.
- Few words: one short phrase or number at a time plus the labels the explanation needs. At least 34px on a 1080px wide frame
  and 30px on a 1920px wide one. Strong contrast with what is behind them. Leader lines touch what they name.
- Camera moves have a reason: to reveal, to compare or to go closer.
- The neighbouring scenes are drawn separately in this same style: keep to its colours, type and light.
- Draw original designs. Do not copy any channel's name, logo or mascot, even if the style notes mention a channel.
- Keep it renderable: one WebGL renderer, under 300 draw calls, under 3,000 particles, no loop over every pixel of a frame.
- 150 to 600 lines. Finish it: a smaller scene that works beats a cut-off one.

RUNTIME FUNCTIONS
"""


@lru_cache(maxsize=8)
def guide(style: str) -> str:
    """Instructions for the scene writer: the rules, the functions, and the chosen style with its sample as the example."""
    folder = styles()[style].folder
    notes = (folder / "STYLE.md").read_text(encoding="utf-8")
    return (
        f"{_RULES}{_reference()}\n\nSTYLE: {styles()[style].title}\nThe notes describe the style through one sample film about "
        "another subject. Take its look, materials, light, type and way of moving. Take neither its subject nor its timing.\n"
        f"<style_notes>\n{notes}\n</style_notes>\n\nTHE SAMPLE'S CODE, which sets the level of finish to reach. It has its own captions, "
        f"chapters and sounds: leave those out.\n<sample>\n{sample(style)}\n</sample>\n\n"
        "Answer with the JavaScript module in `script`: plain code, no HTML and no code fence.\n"
    )


def sample(style: str) -> str:
    html = (styles()[style].folder / "demo" / "index.html").read_text(encoding="utf-8")
    found = re.search(r'<script type="module">(.*?)</script>', html, re.DOTALL)
    if not found:
        raise ConfigError(f"The sample of the style {style} is damaged. Restore {ENGINE_DIR}.")
    return found[1].strip()


# --- checking and rendering ------------------------------------------------------------------------------------------


def check_script(script: str) -> list[str]:
    """Problems in plain English that a language model can act on."""
    if not script.strip():
        return ["The script is empty."]
    if len(script.encode("utf-8", "replace")) > MAX_SCRIPT_BYTES:
        return [f"The script is over {MAX_SCRIPT_BYTES // 1000} KB. Generate shapes in loops."]
    if script.lstrip().startswith(("```", "<")):
        return ["Answer with plain JavaScript only: no code fence and no HTML."]
    code = re.sub(r"/\*.*?\*/|^\s*//[^\n]*", " ", script, flags=re.DOTALL | re.MULTILINE)
    problems = []
    runtime = {f"/core/runtime/{p.name}" for p in (ENGINE_DIR / "runtime").glob("*.js")}
    addons = {f"/node_modules/three/{name}" for name in (*_ADDONS, "build/three.module.js")}
    for name in re.findall(r"^\s*(?:import|export)\b[^;'\"]*['\"]([^'\"]+)['\"]", code, re.MULTILINE):
        if name != "three" and name not in runtime | addons:
            problems.append(f'The import "{name}" does not exist. Use only the allowed imports.')
    for pattern, message in motion.SCRIPT_RULES:
        if re.search(pattern, code, re.MULTILINE):
            problems.append(f"{message}.")
    if re.search(r"\bimport\s*\(|\bimportScripts\b|\bWorker\s*\(", code):
        problems.append("import() and workers are not available.")
    for link in re.findall(r"\b(?:https?|wss?|file)://[^\s\"'`<>)]+", code, re.IGNORECASE):
        if not re.match(r"https?://www\.w3\.org/", link, re.IGNORECASE):
            problems.append(f"{link[:80]} is an outside address; nothing can be loaded.")
    if "ExplainerStage" not in code or not re.search(r"\.start\s*\(", code):
        problems.append("The script must create one ExplainerStage and call stage.start((t, st) => { ... }).")
    return list(dict.fromkeys(problems))


def _safe(size: tuple[int, int], captions: bool) -> dict[str, int]:
    """Where a scene may put words. The captions are drawn at 68% (phone), 86% (wide) or 82% (square) of the height."""
    width, height = size
    if height > width:
        return {"safeX": 80, "safeTop": 200, "safeBottom": 730 if captions else 420}
    if width > height:
        return {"safeX": 96, "safeTop": 72, "safeBottom": 230 if captions else 92}
    return {"safeX": 64, "safeTop": 72, "safeBottom": 280 if captions else 72}


def safe_box(size: tuple[int, int], captions: bool) -> str:
    s = _safe(size, captions)
    return f"x {s['safeX']} to {size[0] - s['safeX']}, y {s['safeTop']} to {size[1] - s['safeBottom']}"


def _page(size: tuple[int, int], seconds: float, captions: bool) -> str:
    width, height = size
    settings = {"width": width, "height": height, "seconds": seconds, "captions": captions, "safe": _safe(size, captions)}
    imports = {"three": "./lib/three/build/three.module.js", "/node_modules/three/": "./lib/three/", "/core/runtime/": "./lib/runtime/"}
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<style>#root {{ position: relative; width: {width}px; height: {height}px; overflow: hidden; }}</style>
<script>window.VF = {json.dumps(settings)};</script>
<script type="importmap">{json.dumps({"imports": imports})}</script>
</head><body>
<div id="root" data-composition-id="main" data-start="0" data-duration="{seconds:.6f}" data-width="{width}" data-height="{height}"></div>
<script type="module" src="./lib/before.js"></script>
<script type="module" src="./lib/scene.js"></script>
<script type="module" src="./lib/after.js"></script>
</body></html>"""


def render(
    script: str,
    out: Path,
    *,
    size: tuple[int, int],
    seconds: float,
    captions: bool = True,
    tick: Callable[[], None] = lambda: None,
) -> list[str]:
    """Render a scene to a silent MP4 of exactly round(seconds * 30) frames.

    Returns what is wrong with its layout: the video exists and is usable, but words overlap or leave their area.
    Raises MediaError when the scene does not work; that message can be given back to the model that wrote it.
    """
    if reason := available():
        raise ConfigError(reason)
    if tuple(size) not in SIZES.values():
        raise InputError(f"Animated scenes cannot be {size[0]}x{size[1]}.")
    if not 0.1 <= seconds <= motion.MAX_SECONDS:
        raise InputError(f"An animated scene must last between 0.1 and {motion.MAX_SECONDS:g} seconds.")
    if problems := check_script(script):
        raise MediaError("The scene cannot be rendered: " + " ".join(problems))
    files: dict[str, str | Path] = {
        "lib/before.js": motion.MOTION_DIR / "explainer-before.js",
        "lib/scene.js": script,
        "lib/after.js": motion.MOTION_DIR / "explainer-after.js",
        "lib/three/build/three.module.js": THREE_DIR / "build" / "three.module.js",
    }
    files |= {f"lib/three/{name}": THREE_DIR / name for name in _ADDONS}
    files |= {f"lib/runtime/{p.name}": p for p in (ENGINE_DIR / "runtime").glob("*.js")}
    frames = round(seconds * FPS)
    return motion.render_page(_page(size, frames / FPS, captions), Path(out), tuple(size), frames, tick, files)
