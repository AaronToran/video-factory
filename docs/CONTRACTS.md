# Module contracts

Code is synchronous. Long loops take `tick: Callable[[], None]`, call it at least every 5 seconds, and let
`Cancelled` raised by it propagate (after killing any child process). All paths are `pathlib.Path`.
Errors raised to callers are from `errors.py`, in plain English, and never contain a key.
Write outputs to a temporary name in the same folder, then `os.replace`, so a half file is never mistaken for a finished one.
No module other than `config.py` reads the environment. Python 3.12+, line length 110, `uv run ruff check`.

## providers/ (agent A)
`http.py`   `Http(settings)`: httpx wrapper. JSON/multipart/stream-to-file. Retries 429/5xx/network with backoff + jitter,
            honours Retry-After, NEVER blindly retries a billable POST after an ambiguous failure unless idempotent
            (`idempotency_key` sent as `Idempotency-Key`). Scrubs `settings.secrets()` from every error. Content refusals -> ModerationError.
`llm.py`    `complete_json(settings, system, user, model_cls, *, images=(), tick, on_cost=None) -> model_cls`
            openrouter chat completions, or `claude -p` with no tools. One repair round on invalid output.
`images.py` `generate_image(settings, prompt, out, *, aspect, references: list[Path], tick) -> float`  (USD cost)
`video.py`  `VideoModel` (dataclass: id, durations, resolutions, aspects, frames, inputs, audio, skus), `list_models(settings)`,
            `get_model(settings, id)`, `price(model, seconds, resolution, aspect, *, audio, image_refs=0) -> float`,
            `pick_duration(model, wanted) -> int` (smallest supported >= wanted, else the longest),
            `submit(settings, VideoRequest, idempotency_key) -> RemoteJob`, `wait(settings, RemoteJob, out, tick) -> float | None` (actual USD).
            `RemoteJob` is JSON round-trippable, so a restarted worker re-joins the job.
`speech.py` `speak(settings, text, voice_id, out, *, direction, voice_settings: VoiceSettings, previous, following, language, tick) -> list[Word]`, `list_voices(settings, search)`,
            `transcribe(settings, audio, tick) -> list[Word]`
`sound.py`  `music(settings, prompt, seconds, out, tick)`, `sound_effect(settings, prompt, seconds, out, tick)`
`prices.py` constants + `tts_cost(chars)`, `music_cost(seconds)`, `sfx_cost(seconds)`, `stt_cost(seconds)`, `image_cost(settings)`
With `settings.mock` every function produces a real local file (ffmpeg lavfi / Pillow) and costs 0; no network at all.

## media/ (agent B)
`ff.py`       `run(args, *, tick, timeout, duration=None)`, `probe(path) -> Probe(duration,width,height,fps,has_audio,has_video)`, `duration(path)`
`shots.py`    `normalise(src, out, *, size, seconds, tick, start=0, keep_audio, fit)`: exact frames at 30 fps, stereo 48 kHz, h264.
              Too-short sources are slowed slightly (<=15%) then hold the last frame.
              `still(image, out, *, size, seconds, move, tick)`: smooth pan/zoom without jitter.
              `last_frame(video, out)`; `contact_sheet(...)`
`film.py`     `check_source(path) -> Probe`, `find_scenes(path, tick) -> list[Scene(start,end)]`, `frame_at(path, seconds, out)`,
              `extract_audio(path, out, tick)`, `read_subtitles(path) -> list[Word]` (sidecar .srt/.vtt)
`captions.py` `write_ass(words, out, *, size, titles, style)`: 1-3 word karaoke groups, safe margins for phone apps, font chosen from installed ones.
`edit.py`     `assemble(shots: list[EditShot], out, *, size, music, ass, tick, on_progress) -> float`
              EditShot(video, seconds, voice: Path|None, sfx: Path|None, keep_audio: bool, fade: bool). Music ducks under voice,
              loudness -14 LUFS, true peak <= -1.5 dB. Must work for 400 shots / 15 minutes on 16 GB RAM (segments, not one giant filter graph)
              and keep picture and sound in sync to within 50 ms at the end.
`check.py`    `inspect(path, expected_seconds, size, expect_audio) -> list[str]` problems: black, frozen, silent, wrong size/length.

## motion/ (agent C)
`motion.py`   `available(settings) -> str | None` (reason it cannot run), `MOTION_GUIDE: str` (prompt text telling an LLM how to write a scene),
              `check_html(html) -> list[str]`, `render(html, out, *, size, seconds, tick)`; code-drawn scene -> mp4 at 30 fps through HyperFrames.
              Rendered page has no network and no local file access outside its own temporary folder.

## pipeline (lead)
`planner.py`, `pipeline.py`, `worker.py`, `server.py`, `cli.py`
