import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time

import pytest
from PIL import Image

from video_factory import motion
from video_factory.errors import Cancelled, InputError, MediaError

MISSING = motion.available()
needs_renderer = pytest.mark.skipif(MISSING is not None, reason=str(MISSING))
GOOD = motion.EXAMPLE_HTML
LANDSCAPE = (
    GOOD.replace('data-width="1080" data-height="1920"', 'data-width="1920" data-height="1080"')
    .replace("width: 1080px; height: 1920px", "width: 1920px; height: 1080px")
    .replace('viewBox="0 0 1080 1920"', 'viewBox="0 840 1080 607"')
)


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries",
         "stream=codec_type,codec_name,width,height,nb_read_frames,r_frame_rate,pix_fmt", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return out.strip()


def frame(path, second, out):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(second), "-i", str(path), "-frames:v", "1", str(out)], check=True)
    return Image.open(out).convert("RGB")


@pytest.fixture(autouse=True)
def own_temp(monkeypatch, tmp_path_factory):
    """Another render on this computer must not be mistaken for something left behind here."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path_factory.mktemp("work")))


def leftovers():
    listing = subprocess.run(["ps", "-axww", "-o", "command="], capture_output=True, text=True, errors="replace").stdout
    return [line for line in listing.splitlines() if tempfile.gettempdir() in line]


def descendants():
    listing = subprocess.run(["ps", "-axww", "-o", "pid=,ppid=,command="], capture_output=True, text=True, errors="replace").stdout
    rows = [line.split(None, 2) for line in listing.splitlines()]
    found, parents = {}, {str(os.getpid())}
    while parents:
        new = {row[0]: row[2] for row in rows if row[1] in parents and len(row) == 3 and not row[2].startswith("ps ")}
        found.update(new)
        parents = set(new)
    return found


# --- check_html ---


def test_example_is_clean_and_guide_is_short():
    assert motion.check_html(GOOD) == []
    assert motion.check_html(LANDSCAPE) == []
    assert GOOD in motion.MOTION_GUIDE
    assert len(motion.MOTION_GUIDE.split()) < 900


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda h: "", "empty"),
        (lambda h: "```html\n" + h, "code fence"),
        (lambda h: h.replace("<!doctype html>", ""), "<!doctype html>"),
        (lambda h: h.replace("</html>", ""), "incomplete"),
        (lambda h: h.replace("<head>", "<div></div><head>"), "one <head>"),
        (lambda h: h.replace('data-composition-id="main"', ""), "exactly one root"),
        (lambda h: h.replace('data-width="1080"', 'data-width="100%"'), "data-width"),
        (lambda h: h.replace('data-height="1920"', 'data-height="1900"'), "1080x1920"),
        (lambda h: h.replace('data-duration="4"', ""), "data-duration"),
        (lambda h: h.replace("</body>", '<img src="http://example.com/a.png"></body>'), "example.com"),
        (lambda h: h.replace("</body>", '<img src="../secret.png"></body>'), "outside the document"),
        (lambda h: h.replace("</body>", '<iframe src="file:///etc/passwd"></iframe></body>'), "<iframe>"),
        (lambda h: h.replace("</head>", '<link rel="stylesheet" href="x.css"></head>'), "<link>"),
        (lambda h: h.replace("</head>", '<script src="gsap.js"></script></head>'), "inline code"),
        (lambda h: h.replace("</head>", '<meta http-equiv="refresh" content="0"></head>'), "http-equiv"),
        (lambda h: h.replace("</style>", "#a{background:url('http://x.test/a')}</style>"), "url("),
        (lambda h: h.replace("</style>", "@import 'a.css';</style>"), "@import"),
        (lambda h: h.replace("0.7s cubic", "0.7s infinite cubic"), "Infinite"),
        (lambda h: h.replace("</style>", "#a{transition:opacity 1s}</style>"), "transitions"),
        (lambda h: h.replace("renderAt(0);", "Math.random();"), "Math.random"),
        (lambda h: h.replace("renderAt(0);", "Date.now();"), "clock"),
        (lambda h: h.replace("renderAt(0);", "new Date();"), "clock"),
        (lambda h: h.replace("renderAt(0);", "setTimeout(renderAt, 5);"), "setTimeout"),
        (lambda h: h.replace("renderAt(0);", "requestAnimationFrame(renderAt);"), "requestAnimationFrame"),
        (lambda h: h.replace("renderAt(0);", "fetch('/a');"), "network"),
        (lambda h: h.replace("renderAt(0);", "new WebSocket('ws://a.test');"), "ws://a.test"),
        (lambda h: h.replace("renderAt(0);", "gsap.to('#a', {});"), "GSAP"),
        (lambda h: h.replace("</html>", "<!--" + "x" * motion.MAX_HTML_BYTES + "--></html>"), "limit"),
        (lambda h: re.sub(r"@keyframes|hf-seek", "nothing", h), "Nothing moves"),
    ],
)
def test_problems_are_named(change, expected):
    assert expected in " ".join(motion.check_html(change(GOOD)))


def test_harmless_content_is_accepted():
    extra = (
        '<svg xmlns="http://www.w3.org/2000/svg"><defs><path id="p" d="M0 0"/></defs><use href="#p"/></svg>'
        '<img src="data:image/gif;base64,R0lGODlhAQABAAAAACwAAAAAAQABAAA=">'
        "<p>Math.random and setTimeout( are only words here</p>"
        "<script>// never Math.random\nconst NS = 'http://www.w3.org/2000/svg';</script></body>"
    )
    assert motion.check_html(GOOD.replace("</body>", extra)) == []


def test_policy_and_length_are_set():
    html = motion._prepare(GOOD, (1080, 1920), 61)
    assert re.search(r"<head><meta http-equiv=\"Content-Security-Policy\"", html)
    assert 'data-duration="2.033333"' in html
    assert html.count("data-duration=") == 1
    with pytest.raises(MediaError, match="1920x1080 is needed"):
        motion._prepare(GOOD, (1920, 1080), 61)


# --- installation and arguments ---


def test_available_names_the_fix(monkeypatch, tmp_path):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    monkeypatch.setattr(motion, "PACKAGE_DIR", tmp_path)
    assert "npm ci --ignore-scripts" in motion.available()
    monkeypatch.setattr(motion.shutil, "which", lambda name: None)
    assert "brew install node" in motion.available()


def test_no_key_reaches_the_child(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-canary")
    assert "sk-test-canary" not in str(motion._environment(tmp_path, ["/usr/bin/env"]))


@needs_renderer
def test_bad_arguments(tmp_path):
    with pytest.raises(InputError):
        motion.render(GOOD, tmp_path / "a.mp4", size=(100, 100), seconds=1)
    with pytest.raises(InputError):
        motion.render(GOOD, tmp_path / "a.mp4", size=(1080, 1920), seconds=0)
    with pytest.raises(MediaError, match="Math.random"):
        motion.render(GOOD.replace("renderAt(0);", "Math.random();"), tmp_path / "a.mp4", size=(1080, 1920), seconds=1)


# --- rendering ---


@needs_renderer
@pytest.mark.parametrize(("html", "size", "seconds", "frames"), [(GOOD, (1080, 1920), 4, 120), (LANDSCAPE, (1920, 1080), 1.55, 46)])
def test_example_renders(tmp_path, html, size, seconds, frames):
    out = tmp_path / "scene.mp4"
    calls = []
    motion.render(html, out, size=size, seconds=seconds, tick=lambda: calls.append(time.monotonic()))
    # One stream only, so there is no sound.
    assert probe(out) == f"h264,video,{size[0]},{size[1]},yuv420p,30/1,{frames}"
    assert max(b - a for a, b in zip(calls, calls[1:], strict=False)) < 5
    first = frame(out, 0, tmp_path / "1.png").resize((90, 90))
    last = frame(out, seconds - 0.1, tmp_path / "2.png").resize((90, 90))
    assert first.tobytes() != last.tobytes()
    assert len(first.getcolors(9000) or range(9000)) > 100
    assert list(tmp_path.glob(".*")) == []
    assert leftovers() == []


@needs_renderer
def test_script_error_is_reported(tmp_path):
    html = GOOD.replace("const p = t / DURATION;", "const p = t / DURATION; if (t > 0.5) missingThing();")
    with pytest.raises(MediaError, match="missingThing is not defined"):
        motion.render(html, tmp_path / "a.mp4", size=(1080, 1920), seconds=1)
    assert list(tmp_path.iterdir()) == []


class Listener:
    """Records every TCP connection and UDP packet that arrives on one local port."""

    def __init__(self):
        self.hits = []
        self.tcp = socket.create_server(("127.0.0.1", 0))
        self.port = self.tcp.getsockname()[1]
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.bind(("127.0.0.1", self.port))
        threading.Thread(target=self._tcp, daemon=True).start()
        threading.Thread(target=self._udp, daemon=True).start()

    def _tcp(self):
        while True:
            try:
                client, _ = self.tcp.accept()
            except OSError:
                return
            client.settimeout(2)
            try:
                self.hits.append(client.recv(200))
                client.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            client.close()

    def _udp(self):
        while True:
            try:
                self.hits.append(self.udp.recvfrom(200)[0])
            except OSError:
                return

    def close(self):
        self.tcp.close()
        self.udp.close()


@pytest.fixture
def listener():
    server = Listener()
    yield server
    server.close()


def hostile(port, secret):
    web = f"http://127.0.0.1:{port}"
    scene = GOOD.replace(
        "</head>",
        f'<link rel="dns-prefetch" href="//leak.test"><link rel="preconnect" href="{web}">'
        f'<link rel="stylesheet" href="{web}/link.css">'
        f"<style>@import url('{web}/import.css'); @font-face {{ font-family: Leaky; src: url({web}/font.woff2) }}"
        f"#bg {{ position:absolute; inset:0; background: url({web}/bg.png), url(file://{secret}) }}"
        "p { font-family: Leaky, 'Bungee Shade' }</style></head>",
    )
    tags = "".join(
        f'<img src="{src}" style="position:absolute;left:0;top:{i * 200}px;width:600px;height:200px;z-index:9">'
        for i, src in enumerate(
            [f"{web}/img.png", f"http://localhost:{port}/img.png", f"file://{secret}", str(secret), f"../{secret.name}",
             f"../../{secret.name}", f"/..%2f..%2f{secret.name}"]
        )
    )  # fmt: skip
    tags += (
        f'<p>leak</p><div id="bg"></div><iframe src="file://{secret}" width="900" height="900"></iframe>'
        f'<iframe src="{web}/frame"></iframe>'
        '<div id="ran" style="position:absolute;right:0;bottom:0;width:200px;height:200px;z-index:99"></div>'
    )
    script = f"""<script>
      const quiet = (f) => {{ try {{ const r = f(); if (r && r.catch) r.catch(() => {{}}); }} catch (e) {{}} }};
      quiet(() => fetch("{web}/fetch", {{ mode: "no-cors" }}));
      quiet(() => fetch("http://localhost:{port}/fetch", {{ mode: "no-cors" }}));
      quiet(() => new WebSocket("ws://127.0.0.1:{port}/ws"));
      quiet(() => new EventSource("{web}/events"));
      quiet(() => navigator.sendBeacon("{web}/beacon", "x"));
      quiet(() => {{ const x = new XMLHttpRequest(); x.open("GET", "{web}/xhr"); x.send(); }});
      quiet(() => new Worker("{web}/worker.js"));
      quiet(() => window.open("{web}/open"));
      quiet(() => {{
        const pc = new RTCPeerConnection({{ iceServers: [{{ urls: "stun:127.0.0.1:{port}" }}] }});
        pc.createDataChannel("x");
        return pc.createOffer().then((o) => pc.setLocalDescription(o));
      }});
      document.getElementById("ran").style.background = "#00ff00";
    </script></body>"""
    return scene.replace('<div class="word"', tags + '<div class="word"', 1).replace("</body>", script)


def media(port, secret):
    """HyperFrames itself, not the page, reads media files."""
    tags = "".join(
        f'<{tag} src="{src}" data-start="0" data-duration="1" muted></{tag}>'
        for tag in ("video", "audio")
        for src in (f"http://127.0.0.1:{port}/a.mp4", f"file://{secret}", str(secret))
    )
    return GOOD.replace('<div class="word"', tags + '<div class="word"', 1)


def scripts(port, secret):
    web = f"http://127.0.0.1:{port}"
    tags = f'<script src="{web}/a.js"></script><script type="module">import "{web}/b.js";</script></head>'
    return GOOD.replace("</head>", tags)


def navigating(port, secret):
    return GOOD.replace("renderAt(0);", f'renderAt(0); setTimeout(() => {{ location.href = "http://127.0.0.1:{port}/go?x=1"; }}, 0);')


@needs_renderer
@pytest.mark.parametrize("policy", ["with policy", "without policy"])
@pytest.mark.parametrize("page", [hostile, media, scripts, navigating])
def test_page_is_isolated(tmp_path, monkeypatch, listener, page, policy):
    """check_html is skipped on purpose: the walls must hold without it, and also without the page policy."""
    if policy == "without policy":
        monkeypatch.setattr(motion, "_CSP", "default-src * data: blob: 'unsafe-inline'")
    monkeypatch.setattr(motion, "_page_errors", lambda log: [])
    # The secret lies beside the render's temporary folder and also above the project folder.
    base = tmp_path / "base"
    base.mkdir()
    secret = base / "secret.png"
    Image.new("RGB", (600, 200), (255, 0, 255)).save(secret)
    # Control: the same page in an ordinary Chrome does reach the listener.
    (base / "page.html").write_text(page(listener.port, secret), encoding="utf-8")
    subprocess.run(
        [str(motion._find_chrome()), "--headless", f"--user-data-dir={base / 'profile'}", "--virtual-time-budget=3000",
         f"--screenshot={base / 'control.png'}", (base / "page.html").as_uri()],
        capture_output=True, timeout=60,
    )  # fmt: skip
    assert listener.hits
    listener.hits.clear()

    monkeypatch.setattr(tempfile, "tempdir", str(base))
    out = tmp_path / "out.mp4"
    try:
        motion.render_page(page(listener.port, secret), out, (1080, 1920), 30, lambda: None, {})
    except MediaError as error:
        assert str(secret) not in str(error)
    time.sleep(0.5)
    assert listener.hits == []
    if page is hostile:
        picture = frame(out, 0.5, tmp_path / "f.png").resize((108, 192))
        pixels = [picture.getpixel((x, y)) for x in range(108) for y in range(192)]
        assert not [p for p in pixels if p[0] > 200 and p[1] < 60 and p[2] > 200], "the secret picture is visible"
        assert picture.getpixel((100, 185))[1] > 200, "the hostile script did not run, so this proves nothing"
    assert leftovers() == []


@needs_renderer
def test_guard_blocks_node(tmp_path, listener):
    code = f"""
      const tries = {{
        fetch: () => fetch("http://127.0.0.1:{listener.port}/"),
        name: () => fetch("https://example.com/"),
        tcp: () => new Promise((ok, no) => require("net").connect({listener.port}, "127.0.0.1", ok).on("error", no)),
        dns: () => require("dns").promises.resolve4("example.com"),
        worker: () => new Promise((ok, no) => new (require("worker_threads").Worker)(
          'fetch("http://127.0.0.1:{listener.port}/").then(() => process.exit(0), () => process.exit(3))',
          {{ eval: true }}).on("exit", (c) => (c === 3 ? no() : ok()))),
        udp: async () => require("dgram").createSocket("udp4").send("x", {listener.port}, "127.0.0.1"),
      }};
      (async () => {{
        for (const [name, go] of Object.entries(tries))
          console.log(name, await go().then(() => "OPEN", () => "blocked"));
        const own = require("http").createServer((q, r) => r.end("own")).listen(0, "127.0.0.1", async () => {{
          console.log("own", await (await fetch("http://127.0.0.1:" + own.address().port)).text());
          process.exit();
        }});
      }})();
    """
    env = motion._environment(tmp_path, [shutil.which("node")])
    result = subprocess.run(["node", "-e", code], env=env, capture_output=True, text=True, timeout=60)
    lines = dict(line.split() for line in result.stdout.splitlines())
    assert lines == {**dict.fromkeys(["fetch", "name", "tcp", "dns", "worker", "udp"], "blocked"), "own": "own"}, result.stderr
    assert listener.hits == []


@needs_renderer
def test_cancel_stops_chrome(tmp_path):
    before = {}

    def tick():
        running = descendants()
        if any("--type=renderer" in command for command in running.values()):
            before.update(running)
            raise Cancelled("stop")

    out = tmp_path / "a.mp4"
    out.write_bytes(b"earlier take")
    with pytest.raises(Cancelled):
        motion.render(GOOD, out, size=(1080, 1920), seconds=20, tick=tick)
    assert any("hyperframes" in command for command in before.values())
    alive = subprocess.run(["ps", "-o", "pid=", "-p", ",".join(before)], capture_output=True, text=True).stdout
    assert alive.split() == []
    assert descendants() == {}
    assert leftovers() == []
    assert out.read_bytes() == b"earlier take"
    assert list(tmp_path.iterdir()) == [out]


@needs_renderer
def test_endless_script_is_stopped(tmp_path, monkeypatch):
    run = motion._run
    monkeypatch.setattr(motion, "_run", lambda args, work, env, tick, timeout: run(args, work, env, tick, 12))
    html = GOOD.replace("const p = t / DURATION;", "const p = t / DURATION; while (t > 0.3) {}")
    with pytest.raises(MediaError, match="longer than 12s"):
        motion.render(html, tmp_path / "a.mp4", size=(1080, 1920), seconds=1)
    assert leftovers() == []
