"""Code-drawn scenes: HTML written by a language model -> a silent 30 fps MP4, through HyperFrames.

The HTML is untrusted. What keeps it away from the network and from the user's files:
1. check_html refuses anything that points outside the page (gives useful messages, is not the real barrier).
2. A Content-Security-Policy, placed first in <head>.
3. Chrome runs in its own sandbox, resolves no host name, and can only reach the render's own page server:
   HyperFrames' restricted mode sends all other traffic to a proxy inside the render process.
4. motion/guard.cjs, loaded into every Node process, refuses outgoing connections (that proxy's included).
5. HyperFrames is told to leave out files from outside the project folder, and the child processes get a
   minimal environment with a throw-away HOME, so no key or setting of the user is visible to them.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path

from .config import ROOT, Settings
from .errors import ConfigError, InputError, MediaError
from .models import FPS, SIZES

MOTION_DIR = ROOT / "motion"
PACKAGE_DIR = MOTION_DIR / "node_modules" / "hyperframes"
HYPERFRAMES_VERSION = "0.10.82"
MIN_NODE = (22, 19)
MAX_HTML_BYTES = 400_000
MAX_SECONDS = 180.0
INSTALL_COMMAND = f"npm ci --ignore-scripts --prefix {shlex.quote(str(MOTION_DIR))}"

# One render at a time: each already uses several Chrome processes.
_render_slot = threading.Lock()

_CSP = (
    "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; frame-src 'none'; "
    "object-src 'none'; worker-src 'none'; base-uri 'none'; form-action 'none'"
)

EXAMPLE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * { margin: 0; box-sizing: border-box; }
  body { background: #0b1026; }
  #root { position: relative; width: 1080px; height: 1920px; overflow: hidden; color: #fff6e5;
    font-family: "Archivo Black", sans-serif; background: linear-gradient(#0b1026, #3a1d5c 55%, #f2643d); }
  canvas, svg { position: absolute; inset: 0; }
  .word { position: absolute; left: 90px; font-size: 160px; line-height: 1; opacity: 0;
    animation: rise 0.7s cubic-bezier(.16,1,.3,1) both; }
  @keyframes rise { from { opacity: 0; transform: translateY(140px) rotate(4deg); } to { opacity: 1; transform: none; } }
</style>
</head>
<body>
<div id="root" data-composition-id="main" data-start="0" data-duration="4" data-width="1080" data-height="1920">
  <canvas id="sky" width="1080" height="1920"></canvas>
  <svg viewBox="0 0 1080 1920">
    <g id="sun"><circle cx="540" cy="1250" r="420" fill="#ff9f5a" opacity=".18"/>
      <circle cx="540" cy="1250" r="330" fill="#ff9f5a" opacity=".3"/><circle cx="540" cy="1250" r="250" fill="#ffd166"/></g>
    <path id="far" fill="#5b2a6e" d="M-200 1920V1420L120 1180 380 1400 640 1130 900 1390 1300 1200V1920Z"/>
    <path id="near" fill="#1a0f2e" d="M-200 1920V1640L200 1430 520 1660 860 1450 1300 1690V1920Z"/>
  </svg>
  <div class="word" style="top:330px; animation-delay:.2s">CHASE</div>
  <div class="word" style="top:500px; animation-delay:.45s; color:#ffd166">THE SUN</div>
</div>
<script>
  const DURATION = 4;
  let seed = 7;
  const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const stars = Array.from({ length: 140 }, () => [rand() * 1080, rand() * 1100, 1 + rand() * 3, rand() * 6.28]);
  const ctx = document.getElementById("sky").getContext("2d");
  const set = (id, x, y) => document.getElementById(id).setAttribute("transform", `translate(${x} ${y})`);
  function renderAt(t) {
    const p = t / DURATION;
    ctx.clearRect(0, 0, 1080, 1920);
    ctx.fillStyle = "#fff6e5";
    for (const [x, y, r, phase] of stars) {
      ctx.globalAlpha = 0.35 + 0.6 * Math.abs(Math.sin(t * 1.5 + phase));
      ctx.beginPath(); ctx.arc((x + t * r * 6) % 1080, y, r, 0, 6.283); ctx.fill();
    }
    set("sun", 0, 260 - 420 * (1 - (1 - p) ** 2));
    set("far", -60 * p, 0);
    set("near", -190 * p, 0);
  }
  window.addEventListener("hf-seek", (e) => renderAt(e.detail.time));
  renderAt(0);
</script>
</body>
</html>
"""

MOTION_GUIDE = (
    """You write one animated scene as a single self-contained HTML document. It is rendered frame by frame at 30 fps
to silent video. The page is never "played": each frame is seeked, in any order, possibly in several browsers.

FORMAT
- Start with <!doctype html><html><head>. All CSS and JS inline.
- Exactly one root: <div id="root" data-composition-id="main" data-start="0" data-duration="SECONDS" data-width="W"
  data-height="H">, W and H exactly as requested, styled to that size in px with position:relative; overflow:hidden.
- Animate in either or both of these ways:
  1. CSS @keyframes with animation-fill-mode both, a finite iteration count and delays counted from scene start.
  2. function renderAt(t): draws the state at t seconds into canvas, SVG or element styles. Call it from
     window.addEventListener("hf-seek", (e) => renderAt(e.detail.time)) and once as renderAt(0).
     The picture must depend on t alone, never on the previous frame or on accumulated state.
- Do not let CSS and renderAt change the same property of the same element.
- Forbidden: every URL and file (images, fonts, scripts, links, iframes, video, audio), GSAP or other libraries, fetch,
  Math.random, Date, performance.now, setTimeout, setInterval, requestAnimationFrame, CSS transitions, infinite
  animations, SVG <animate>, eval. For randomness use a small seeded generator, as in the example.
- Fonts by name: Archivo Black, League Gothic, Oswald, Montserrat, Outfit, Poppins, Inter, Playfair Display,
  EB Garamond, Space Mono, JetBrains Mono. End each stack with sans-serif, serif or monospace.
- Under 300 KB. Prefer 80 to 250 lines.

DESIGN
- Decide on ONE strong image that tells this shot's idea and give it most of the frame. Not a slide, not cards or bullets.
- Build depth: background, middle and foreground that move at different speeds; overlap, scale contrast, light, shadow,
  haze. Let shapes run off the edges. Never leave a flat empty background.
- Something must move in every frame, from the first to the last: a slow camera drift under everything, then
  staggered main moves with strong easing (fast start, soft landing). No dead hold at the end. Frame 0 already looks good.
- Draw subjects with layered inline SVG paths, canvas or CSS 3D (perspective, preserve-3d). Give figures clear
  silhouettes and moving parts. No emoji.
- Use 3 to 5 colours with one accent. Match the style given for the video.
- Text only if asked for: at most 7 words at a time, at least 90px on a 1080px wide frame, high contrast, on screen
  1.5 s or longer. Keep it inside the frame: check width as characters x 0.65 x font-size.
- Phone safe area at 1080x1920: keep text and faces between x 80 and 940, y 220 and 1450 (captions and buttons cover the
  rest). At 1920x1080 keep 100px side margins and leave the bottom 200px free.
- Keep it light: under 2,000 particles, few large blur filters, no per-pixel loops over the whole frame.

COMPLETE EXAMPLE (4 s, 1080x1920). Copy its structure, not its subject.
"""
    + EXAMPLE_HTML
    + "\nAnswer with the HTML document only, no explanation and no code fence.\n"
)


# --- checking ---------------------------------------------------------------------------------------------------

_BANNED_TAGS = {
    "iframe": "embedded pages", "frame": "embedded pages", "object": "embedded files", "embed": "embedded files",
    "link": "linked files; put the CSS in <style>", "base": "<base>", "video": "video", "audio": "audio",
    "source": "media files", "track": "media files", "form": "forms", "applet": "embedded files",
    "animate": "SVG <animate>; use CSS @keyframes or renderAt(t)",
    "animatetransform": "SVG <animateTransform>; use CSS @keyframes or renderAt(t)",
    "animatemotion": "SVG <animateMotion>; use CSS @keyframes or renderAt(t)",
}  # fmt: skip
_URL_ATTRS = {"src", "href", "xlink:href", "srcset", "poster", "data", "action", "formaction", "background", "ping"}
SCRIPT_RULES: tuple[tuple[str, str], ...] = (
    (r"\bMath\s*\.\s*random\b", "Math.random gives a different picture on each render; use a seeded generator"),
    (r"\bDate\s*\.\s*now\b|\bnew\s+Date\b|\bperformance\s*\.\s*now\b", "the clock (Date, performance.now) is not video time; use only the scene time t"),
    (r"\bset(?:Timeout|Interval)\s*\(", "setTimeout/setInterval do not follow video time; compute the state from the scene time t"),
    (r"\brequestAnimationFrame\b", "requestAnimationFrame does not follow video time; draw only from the scene time t"),
    (r"\bgetRandomValues\b|\brandomUUID\b", "crypto random numbers are not repeatable; use a seeded generator"),
    (r"\bfetch\s*\(|\bXMLHttpRequest\b|\bWebSocket\b|\bEventSource\b|\bsendBeacon\b|\bRTCPeerConnection\b|\bWebTransport\b", "network calls are not available; everything must be inside the document"),
    (r"\beval\s*\(|\bnew\s+Function\b", "eval and new Function are blocked"),
)  # fmt: skip
_INLINE_RULES: tuple[tuple[str, str], ...] = (
    (r"\bimport\s*\(|\bimportScripts\b|^\s*import\s+[\w{*\"']|\bWorker\s*\(", "imports and workers are not available; write all code inline"),
    (r"\bgsap\b|\bTHREE\s*\.|\banime\s*\(", "GSAP, Three.js and other libraries are not available; use CSS @keyframes or renderAt(t)"),
)  # fmt: skip


class _Scan(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[str] = []
        self.roots: list[tuple[dict[str, str], str, tuple[int, int]]] = []
        self.head: tuple[int, int] | None = None
        self.early_tag = ""
        self.css: list[str] = []
        self.js: list[str] = []
        self.problems: list[str] = []
        self._inside = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {k: v or "" for k, v in attrs}
        raw = self.get_starttag_text() or ""
        if tag == "head" and self.head is None:
            line, column = self.getpos()
            self.head = (line, column + len(raw)) if "\n" not in raw else (line, -1)
        elif self.head is None and tag != "html" and not self.early_tag:
            self.early_tag = tag
        self.tags.append(tag)
        self._inside = tag if tag in ("style", "script") else self._inside
        if tag in _BANNED_TAGS:
            self.problems.append(f"<{tag}> is not allowed: no {_BANNED_TAGS[tag]}.")
        if tag == "meta" and "http-equiv" in values:
            self.problems.append("<meta http-equiv> is not allowed; remove it.")
        if tag == "script" and ("src" in values or values.get("type", "").lower() in ("module", "importmap")):
            self.problems.append("<script> must be plain inline code, without src or type=module.")
        if "data-composition-id" in values:
            self.roots.append((values, raw, self.getpos()))
        for name, value in values.items():
            if name == "data-composition-src":
                self.problems.append("data-composition-src is not allowed; put everything in this one document.")
            elif name in _URL_ATTRS and tag != "script" and not _inline_ref(value):
                self.problems.append(f'<{tag} {name}="{value[:80]}"> points outside the document; draw it inline.')
            elif name == "style":
                self.css.append(value)
            elif name.startswith("on"):
                self.js.append(value)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag in ("style", "script"):
            self._inside = ""

    def handle_endtag(self, tag: str) -> None:
        if tag == self._inside:
            self._inside = ""

    def handle_data(self, data: str) -> None:
        if self._inside == "style":
            self.css.append(data)
        elif self._inside == "script":
            self.js.append(data)


def _inline_ref(value: str) -> bool:
    value = value.strip().lower()
    return value == "" or value.startswith(("#", "data:image/", "data:font/"))


def _scan(html: str) -> _Scan:
    scan = _Scan()
    scan.feed(html)
    scan.close()
    return scan


def _number(value: str | None) -> float | None:
    try:
        number = float(value or "")
    except ValueError:
        return None
    return number if 0 < number < 100_000 else None


def check_html(html: str) -> list[str]:
    """Problems in plain English that a language model can act on. An empty list means the scene may be rendered."""
    if not html.strip():
        return ["The document is empty."]
    size = len(html.encode("utf-8", "replace"))
    if size > MAX_HTML_BYTES:
        return [f"The document is {size // 1000} KB; the limit is {MAX_HTML_BYTES // 1000} KB. Generate shapes in code."]
    if html.lstrip().startswith("```"):
        return ["Remove the code fence; answer with the HTML document only."]
    scan = _scan(html)
    problems = list(scan.problems)

    if not re.match(r"\s*<!doctype html", html, re.IGNORECASE):
        problems.append("The document must start with <!doctype html>.")
    if scan.head is None or scan.early_tag or scan.tags.count("head") != 1 or "html" not in scan.tags:
        problems.append("The document must start with <!doctype html><html><head>, with exactly one <head>.")
    if "body" not in scan.tags or not re.search(r"</html\s*>\s*$", html, re.IGNORECASE):
        problems.append("The document is incomplete: it needs <body> and must end with </html>.")

    if len(scan.roots) != 1:
        problems.append(
            f"There must be exactly one root element with data-composition-id, found {len(scan.roots)}. Use "
            '<div id="root" data-composition-id="main" data-start="0" data-duration="4" data-width="1080" data-height="1920">.'
        )
    else:
        root = scan.roots[0][0]
        found = (_number(root.get("data-width")), _number(root.get("data-height")))
        if found not in SIZES.values():
            allowed = ", ".join(f"{w}x{h}" for w, h in SIZES.values())
            problems.append(f"The root's data-width and data-height must be one of {allowed}, in plain numbers.")
        if _number(root.get("data-duration")) is None:
            problems.append('The root needs data-duration in seconds, for example data-duration="4".')

    css = re.sub(r"/\*.*?\*/", " ", "\n".join(scan.css), flags=re.DOTALL)
    js = re.sub(r"/\*.*?\*/|^\s*//[^\n]*", " ", "\n".join(scan.js), flags=re.DOTALL | re.MULTILINE)
    if re.search(r"@import\b", css, re.IGNORECASE):
        problems.append("CSS @import is not allowed; use one of the named fonts.")
    for ref in re.findall(r"url\(\s*[\"']?([^\"')]*)", css, re.IGNORECASE):
        if not _inline_ref(ref):
            problems.append(f"CSS url({ref[:80]}) points outside the document; draw it inline or use a gradient.")
    if re.search(r"animation[\w-]*\s*:[^;}]*\binfinite\b", css, re.IGNORECASE):
        problems.append("Infinite CSS animations are not allowed; give a finite iteration count that covers the scene.")
    if re.search(r"(?<![\w-])transition(?:-\w+)*\s*:(?!\s*none)", css, re.IGNORECASE):
        problems.append("CSS transitions do not follow video time; use @keyframes or renderAt(t).")
    for pattern, message in (*SCRIPT_RULES, *_INLINE_RULES):
        if re.search(pattern, js, re.MULTILINE):
            problems.append(f"In the script: {message}.")
    links = re.findall(r"\b(?:https?|wss?|file)://[^\s\"'`<>)]+", css + "\n" + js, re.IGNORECASE)
    for link in links:
        if not re.match(r"https?://www\.w3\.org/", link, re.IGNORECASE):
            problems.append(f"{link[:80]} is an outside address; nothing can be loaded.")
    if "@keyframes" not in css and "hf-seek" not in js and ".animate(" not in js:
        problems.append("Nothing moves: animate with CSS @keyframes, or draw in renderAt(t) called from the hf-seek event.")
    return list(dict.fromkeys(problems))


# --- installation -----------------------------------------------------------------------------------------------


def _find_chrome() -> Path | None:
    """The small headless Chrome kept by Playwright or HyperFrames if present, else an installed browser."""
    home = Path.home()
    shells: list[Path] = []
    for cache in (home / "Library/Caches/ms-playwright", home / ".cache/ms-playwright", home / ".cache/hyperframes"):
        for name in ("chrome-headless-shell", "headless_shell"):
            shells += [p for p in cache.glob(f"**/{name}") if p.is_file() and os.access(p, os.X_OK)]
    if shells:
        return max(shells, key=lambda p: [int(n) for n in re.findall(r"\d+", str(p.relative_to(home)))])
    for app in ("Google Chrome", "Chromium", "Google Chrome Canary", "Microsoft Edge", "Brave Browser"):
        path = Path(f"/Applications/{app}.app/Contents/MacOS/{app}")
        if path.is_file():
            return path
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if found := shutil.which(name):
            return Path(found)
    return None


def available(settings: Settings | None = None) -> str | None:
    """None when scenes can be rendered, else the reason with the command that fixes it."""
    node = shutil.which("node")
    if not node:
        return "Node.js is not installed. Run: brew install node"
    try:
        text = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=15).stdout
        version = tuple(int(n) for n in re.findall(r"\d+", text)[:2])
    except (OSError, subprocess.SubprocessError):
        version = ()
    if version < MIN_NODE:
        shown = ".".join(map(str, version)) or "unknown"
        return f"Node.js {MIN_NODE[0]}.{MIN_NODE[1]} or newer is needed, found {shown}. Run: brew upgrade node"
    try:
        installed = json.loads((PACKAGE_DIR / "package.json").read_text(encoding="utf-8")).get("version")
    except (OSError, ValueError):
        return f"The motion graphics packages are not installed. Run: {INSTALL_COMMAND}"
    if installed != HYPERFRAMES_VERSION:
        return f"HyperFrames {HYPERFRAMES_VERSION} is needed, found {installed}. Run: {INSTALL_COMMAND}"
    if not (MOTION_DIR / "guard.cjs").is_file():
        return f"{MOTION_DIR / 'guard.cjs'} is missing. Restore it from the project's source."
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return "ffmpeg is not installed. Run: brew install ffmpeg"
    if _find_chrome() is None:
        return "No Chrome was found. Run: npx playwright install chromium-headless-shell"
    return None


# --- rendering --------------------------------------------------------------------------------------------------


def _offset(html: str, position: tuple[int, int]) -> int:
    lines = html.split("\n")
    return sum(len(line) + 1 for line in lines[: position[0] - 1]) + position[1]


def _prepare(html: str, size: tuple[int, int], frames: int) -> str:
    """Set the exact length on the root element and put the security policy first in <head>."""
    scan = _scan(html)
    values, raw, position = scan.roots[0]
    declared = (_number(values.get("data-width")), _number(values.get("data-height")))
    if declared != size:
        raise MediaError(
            f"The scene is drawn for {declared[0]:g}x{declared[1]:g} but {size[0]}x{size[1]} is needed. "
            f'Set data-width="{size[0]}" data-height="{size[1]}" on the root and lay it out for that size.'
        )
    tag = re.sub(r"\sdata-(?:duration|start)\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)", "", raw)
    tag = re.sub(r"(/?>)$", rf' data-start="0" data-duration="{frames / FPS:.6f}"\1', tag)
    start = _offset(html, position)
    html = html[:start] + tag + html[start + len(raw) :]
    head = re.search(r"<head(?:\s[^>]*)?>", html, re.IGNORECASE)
    if not head:
        raise MediaError("The scene has no <head>.")
    policy = f'<meta http-equiv="Content-Security-Policy" content="{_CSP}">'
    return html[: head.end()] + policy + html[head.end() :]


def _environment(work: Path, tools: list[str]) -> dict[str, str]:
    folders = list(dict.fromkeys([str(Path(tool).parent) for tool in tools] + ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]))
    return {
        "PATH": ":".join(folders),
        "HOME": str(work / "home"),
        "TMPDIR": str(work / "tmp"),
        "LANG": "en_US.UTF-8",
        "NODE_OPTIONS": f"--require={json.dumps(str(MOTION_DIR / 'guard.cjs'))}",
        "VF_GUARD_PORTS": str(work / "ports"),
        "PRODUCER_RESTRICT_PAGE_NETWORK": "true",
        "HYPERFRAMES_BROWSER_PATH": str(work / "chrome-headless-shell"),
        "HYPERFRAMES_RENDER_LOCK": "off",
        "HYPERFRAMES_NO_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
        "HYPERFRAMES_NO_UPDATE_CHECK": "1",
        "HYPERFRAMES_NO_AUTO_INSTALL": "1",
        "HYPERFRAMES_SKIP_SKILLS": "1",
        "HYPERFRAMES_NO_WARM_CHECK": "1",
    }


def _kill_tree(process: subprocess.Popen[bytes], work: Path) -> None:
    """Chrome runs in its own process group, so also stop everything started below the process or in its folder."""
    for _ in range(5):
        listing = subprocess.run(
            ["/bin/ps", "-axww", "-o", "pid=,ppid=,command="], capture_output=True, text=True, errors="replace"
        ).stdout
        rows = [(int(p[0]), int(p[1]), p[2]) for p in (r.split(None, 2) for r in listing.splitlines()) if len(p) == 3]
        targets = {pid for pid, _, command in rows if str(work) in command}
        if process.poll() is None:
            targets.add(process.pid)
        grew = True
        while grew:
            more = {pid for pid, parent, _ in rows if parent in targets} - targets
            targets |= more
            grew = bool(more)
        targets.discard(os.getpid())
        for pid in targets:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        if process.poll() is None:
            process.wait()
        if not targets:
            return
        time.sleep(0.05)


def _run(args: list[str], work: Path, env: dict[str, str], tick: Callable[[], None], timeout: float) -> tuple[int, str]:
    log = work / "log.txt"
    deadline = time.monotonic() + timeout
    with log.open("wb") as sink:
        process = subprocess.Popen(
            args, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=sink, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            last_tick = 0.0
            while process.poll() is None:
                if time.monotonic() - last_tick >= 1:
                    tick()
                    last_tick = time.monotonic()
                if time.monotonic() > deadline:
                    raise MediaError(
                        f"The animated scene took longer than {timeout:.0f}s to render and was stopped. Make it "
                        "simpler: fewer particles, fewer blur filters, no endless loops."
                    )
                try:
                    process.wait(0.1)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            _kill_tree(process, work)
    return process.returncode, log.read_text(encoding="utf-8", errors="replace")


def _failure(log: str, work: Path) -> str:
    """The useful part of the log, without folders and progress lines."""
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", log).replace(str(work), "")
    block = text.rsplit("Render failed", 1)[-1] if "Render failed" in text else text
    skip = ("@hf-", "Try --docker", "█", "[INFO]", "◆")
    lines = [line.strip() for line in block.splitlines() if line.strip() and not line.strip().startswith(skip)]
    return " ".join(lines[-25:])[:900] or "no details were given"


def _page_errors(log: str) -> list[str]:
    found = re.findall(r"\[Browser:(?:PAGEERROR|ERROR)\]\s*([^\n]+)", log)
    return list(dict.fromkeys(line.strip()[:300] for line in found))


def _verify(path: Path, size: tuple[int, int], frames: int) -> None:
    result = subprocess.run(
        [shutil.which("ffprobe") or "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=width,height,nb_read_packets,r_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    try:
        stream = json.loads(result.stdout)["streams"][0]
        got = (stream["width"], stream["height"], int(stream["nb_read_packets"]), stream["r_frame_rate"])
    except (ValueError, KeyError, IndexError):
        raise MediaError("The animated scene was rendered to an unreadable video file.") from None
    if got != (*size, frames, f"{FPS}/1"):
        raise MediaError(
            f"The animated scene came out as {got[0]}x{got[1]}, {got[2]} frames at {got[3]} fps; "
            f"{size[0]}x{size[1]}, {frames} frames at {FPS} fps were needed."
        )


def render(
    html: str, out: Path, *, size: tuple[int, int], seconds: float, tick: Callable[[], None] = lambda: None
) -> None:
    """Render a scene to a silent MP4 of exactly round(seconds * 30) frames.

    The root's data-duration is replaced by `seconds`. Raises ConfigError when something is not installed and
    MediaError when the scene is wrong; that message can be given back to the model that wrote the scene.
    """
    if reason := available():
        raise ConfigError(reason)
    if tuple(size) not in SIZES.values():
        raise InputError(f"Animated scenes cannot be {size[0]}x{size[1]}.")
    if not 0.1 <= seconds <= MAX_SECONDS:
        raise InputError(f"An animated scene must last between 0.1 and {MAX_SECONDS:g} seconds.")
    if problems := check_html(html):
        raise MediaError("The animated scene cannot be rendered: " + " ".join(problems))
    render_page(html, Path(out), tuple(size), round(seconds * FPS), tick, {})


def render_page(
    html: str,
    out: Path,
    size: tuple[int, int],
    frames: int,
    tick: Callable[[], None],
    files: dict[str, str | Path],
) -> list[str]:
    """Render a page, with the files it loads (given as text or as a file to copy). Returns its layout remarks."""
    node, ffmpeg, ffprobe, chrome = shutil.which("node"), shutil.which("ffmpeg"), shutil.which("ffprobe"), _find_chrome()
    if not (node and ffmpeg and ffprobe and chrome):
        raise ConfigError(available() or "A program needed for animated scenes is missing.")
    while not _render_slot.acquire(timeout=1):
        tick()
    work = Path(tempfile.mkdtemp(prefix="vf-motion-")).resolve()
    partial = out.with_name(f".{out.name}.{work.name}.part")
    try:
        for name in ("project", "home", "tmp", "ports"):
            (work / name).mkdir()
        (work / "project" / "index.html").write_text(_prepare(html, size, frames), encoding="utf-8")
        for name, content in files.items():
            target = work / "project" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, Path):
                shutil.copyfile(content, target)
            else:
                target.write_text(content, encoding="utf-8")
        launcher = work / "chrome-headless-shell"
        launcher.write_text(
            f'#!/bin/sh\nexec {shlex.quote(str(chrome))} "$@" '
            '"--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE localhost , EXCLUDE 127.0.0.1"\n',
            encoding="utf-8",
        )
        launcher.chmod(0o700)
        args = [
            node, str(PACKAGE_DIR / "bin" / "hyperframes.mjs"), "render", "project", "--output", "out.mp4",
            "--fps", str(FPS), "--format", "mp4", "--sdr", "--refuse-outside-files", "--player-ready-timeout", "15000",
            "--workers", str(max(1, min(3, (os.cpu_count() or 1) // 3))),
        ]  # fmt: skip
        if sys.platform == "darwin":
            args.append("--browser-gpu")
        code, log = _run(args, work, _environment(work, [node, ffmpeg, ffprobe]), tick, 120 + 30 * frames / FPS)
        found = _page_errors(log)
        remarks = [line.removeprefix("VF-LAYOUT ") for line in found if line.startswith("VF-LAYOUT ")]
        errors = [line.removeprefix("VF-SCENE ") for line in found if not line.startswith("VF-LAYOUT ")]
        if code != 0 or not (work / "out.mp4").is_file():
            detail = f" Script errors: {' | '.join(errors[:5])}" if errors else ""
            raise MediaError(f"The animated scene could not be rendered: {_failure(log, work)}{detail}")
        if errors:
            raise MediaError("The scene's script failed, so the picture is wrong: " + " | ".join(errors[:5]))
        _verify(work / "out.mp4", size, frames)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "out.mp4", partial)
        os.replace(partial, out)
        return remarks
    finally:
        partial.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)
        _render_slot.release()
