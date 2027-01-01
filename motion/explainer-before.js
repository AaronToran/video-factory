// Runs before a scene made for explainer-video. Sets the frame, and keeps the scene's text clear of the captions.
import { ASPECT_PRESETS, ExplainerStage } from "/core/runtime/stage.js";

const { width, height, safe } = window.VF;
const portrait = height > width;
history.replaceState(null, "", `?capture=1&nocap=1&aspect=${portrait ? "9:16" : "16:9"}`);
Object.assign(ASPECT_PRESETS[portrait ? "9:16" : "16:9"], { width, height, ...safe });

// Some of the runtime's 3D helpers read these names; without them they always draw 1920x1080.
Object.defineProperty(ExplainerStage.prototype, "width", { get() { return this.W; } });
Object.defineProperty(ExplainerStage.prototype, "height", { get() { return this.H; } });
