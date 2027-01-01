// Runs after the scene. Looks for layout mistakes, then hands the scene to the renderer.
const { seconds, width, height, safe, captions } = window.VF;
const stage = window.STAGE;

function layoutFaults() {
  const faults = new Map();
  const note = (key, text) => faults.has(key) || faults.set(key, text);
  const overlap = (a, b) => {
    const w = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
    const h = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
    const area = (r) => Math.max(1, (r.x1 - r.x0) * (r.y1 - r.y0));
    return w <= 0 || h <= 0 ? 0 : (w * h) / Math.min(area(a), area(b));
  };
  const samples = Math.min(24, Math.max(8, Math.ceil(seconds * 1.5)));
  for (let i = 0; i < samples; i++) {
    const t = ((i + 0.5) / samples) * seconds;
    const texts = window.__EXPLAINER_READCHECK__(t).texts.filter((b) => b.alpha >= 0.5);
    const at = `at ${t.toFixed(1)} s`;
    const name = (b) => JSON.stringify(b.text.slice(0, 40));
    texts.forEach((a, n) => {
      const where = `its box is x ${a.x0} to ${a.x1}, y ${a.y0} to ${a.y1}`;
      if (a.x0 < 14 || a.y0 < 14 || a.x1 > width - 14 || a.y1 > height - 14) {
        note(`edge ${a.text}`, `${at} the words ${name(a)} run off the frame (${where})`);
      } else if (captions && a.y1 > height - safe.safeBottom + 12) {
        note(`caption ${a.text}`, `${at} the words ${name(a)} sit where the captions go (${where}); keep text above y ${height - safe.safeBottom}`);
      }
      for (const b of texts.slice(n + 1)) {
        if (a.role === "stamp" || b.role === "stamp" || overlap(a, b) <= 0.32) continue;
        if (a.text === b.text && Math.abs(a.x0 - b.x0) < 12 && Math.abs(a.y0 - b.y0) < 12) continue; // a drawn shadow
        note(`over ${a.text}|${b.text}`, `${at} the words ${name(a)} and ${name(b)} are on top of each other`);
      }
    });
  }
  return [...faults.values()].slice(0, 8);
}

let drawn = 0;
if (!stage || !window.READY) {
  console.error("VF-SCENE the scene never called stage.start((t, st) => { ... })");
} else {
  stage.meta.duration = window.DUR = seconds;
  const root = document.getElementById("root");
  root.appendChild(stage.wrapper);
  document.body.style.display = "block";
  for (const fault of layoutFaults()) console.error(`VF-LAYOUT ${fault}`);
  window.addEventListener("hf-seek", (e) => stage.seekTo((drawn = e.detail.time)));
  stage.seekTo(0);
}

// The renderer waits until this exists, so that no frame is taken before the scene is loaded.
const clock = {
  duration: () => seconds,
  totalDuration: () => seconds,
  time: () => drawn,
  totalTime: () => drawn,
  seek: () => clock,
  pause: () => clock,
  play: () => clock,
  paused: () => true,
  getChildren: () => [],
};
window.__timelines = window.__timelines || {};
window.__timelines.main = clock;
