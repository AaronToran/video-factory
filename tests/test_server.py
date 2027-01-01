"""The whole factory through its MCP tools, with practice providers and the work done in this process."""

import asyncio
import base64
import json
import os
import subprocess
import threading
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from video_factory import server, worker
from video_factory.config import load_settings
from video_factory.errors import ProviderError
from video_factory.pipeline import Studio
from video_factory.providers import images, speech
from video_factory.store import Store


@pytest.fixture(autouse=True)
def practice(monkeypatch):
    monkeypatch.setenv("VF_MOCK", "1")

    def work_now(settings, store):
        for lane in worker.LANES:
            while job := store.claim(lane):
                worker.run_job(settings, store, job)

    monkeypatch.setattr(server, "ensure_worker", work_now)
    monkeypatch.setattr(worker, "ensure_worker", work_now)


def call(name, **args):
    async def go():
        async with Client(server.mcp) as client:
            result = await client.call_tool(name, args)
            return result.structured_content or result

    return asyncio.run(go())


def make(**args):
    given = {"idea": "A 6 second storm", "duration_seconds": 6, **args}
    return call("create_video", **given)


def tone(path, seconds=1.0, hz=220):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine={hz}:d={seconds}", str(path)], check=True
    )
    return path


def loudness(path, start, seconds):
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(seconds), "-i", str(path), "-ac", "1", "-f", "wav", "-"],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    data = memoryview(out[44 + len(out) % 2 :]).cast("h")
    return max(map(abs, data[::7])) if len(data) else 0


def test_one_shot_makes_a_checked_file():
    s = make(auto_approve_usd=0)
    assert (s["status"], s["error"], s["warnings"]) == ("done", "", [])
    assert Path(s["file"]).stat().st_size > 10_000
    assert s["file_seconds"] == pytest.approx(s["planned_seconds"], abs=6)
    sheet = call("look_at_video", project_id=s["project_id"], frames=4)
    assert sheet.content[0].mime_type == "image/jpeg"


def test_waits_for_approval_and_reuses_finished_pieces(monkeypatch):
    s = make()
    assert s["status"] == "awaiting_approval" and s["file"] is None
    pid = s["project_id"]
    assert call("render_video", project_id=pid, approve_usd=0)["status"] == "done"

    made = []
    real = images.generate_image
    monkeypatch.setattr(images, "generate_image", lambda *a, **k: (made.append(a[1]), real(*a, **k)))
    s = call("redo_shot", project_id=pid, shot_id="shot-1", prompt="A red boat")
    assert s["status"] == "awaiting_approval"
    s = call("render_video", project_id=pid, approve_usd=0)
    assert s["status"] == "done"
    assert len(made) == 1 and "A red boat" in made[0]


def test_callers_voice(tmp_path):
    s = make(voice_source="caller", auto_approve_usd=0)
    pid = s["project_id"]
    assert s["status"] == "awaiting_approval" and "get_voice_script" in s["next_step"]
    with pytest.raises(ToolError, match="need your recordings"):
        call("render_video", project_id=pid, approve_usd=0)
    script = call("get_voice_script", project_id=pid)
    ids = [x["line_id"] for x in script["lines"]]
    assert script["still_needed"] == len(ids) >= 2

    recording = tone(tmp_path / "me.wav", 2)
    first = {
        "line_id": ids[0],
        "audio_path": str(recording),
        "words": [{"text": "Hi", "start": 0.1, "end": 0.5}],
    }
    r = call("submit_voice", project_id=pid, takes=[first, {"line_id": "nope", "audio_path": str(recording)}])
    assert ids[0] in r["accepted"] and "nope" in r["rejected"] and r["still_needed"] == ids[1:]
    data = base64.b64encode(recording.read_bytes()).decode()
    r = call("submit_voice", project_id=pid, takes=[{"line_id": i, "audio_base64": data} for i in ids[1:]])
    assert r["still_needed"] == [] and r["rendering"]
    done = call("get_video", project_id=pid)
    assert done["status"] == "done"
    assert done["spent_usd"] == 0


def test_a_line_sent_again_is_heard(tmp_path):
    s = make(voice_source="caller", idea="A 6 second storm")
    pid = s["project_id"]
    script = call("get_script", project_id=pid)
    script["shots"] = [{**script["shots"][0], "visual": "still", "duration": 6}]
    script["shots"][0]["lines"] = [
        {"speaker": "narrator", "text": "One."},
        {"speaker": "narrator", "text": "Two."},
    ]
    call("change_script", project_id=pid, script=script)
    ids = [x["line_id"] for x in call("get_voice_script", project_id=pid)["lines"]]
    path = str(tone(tmp_path / "a.wav", 1))
    call("submit_voice", project_id=pid, takes=[{"line_id": i, "audio_path": path} for i in ids])
    before = Studio(*server._open(), Store(load_settings().data_dir).get(pid))
    files_before = before._shot_voices(before.voice_lines(), {"shot-1": 0.0})[0]
    os.utime(path)
    call(
        "submit_voice",
        project_id=pid,
        takes=[{"line_id": ids[1], "audio_path": str(tone(tmp_path / "b.wav", 2.5))}],
    )
    after = Studio(*server._open(), Store(load_settings().data_dir).get(pid))
    files_after = after._shot_voices(after.voice_lines(), {"shot-1": 0.0})[0]
    assert files_before != files_after


def test_film_commentary_uses_clips_from_the_film(tmp_path):
    film = tmp_path / "film.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=24:d=20", "-f", "lavfi", "-i", "sine=300:d=20",
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(film)], check=True,
    )  # fmt: skip
    film.with_suffix(".srt").write_text("1\n00:00:01,000 --> 00:00:03,000\nHello there.\n")
    script = {
        "title": "Film", "logline": "x", "style": "", "music": "Calm", "characters": [], "description": "d", "hashtags": [],
        "shots": [
            {"id": "a", "visual": "source_clip", "duration": 3, "source_start": 2, "prompt": "", "lines": [{"speaker": "narrator", "text": "Look here."}]},
            {"id": "b", "visual": "source_clip", "duration": 3, "source_start": 12, "prompt": "", "lines": []},
        ],
    }  # fmt: skip
    s = make(mode="film_commentary", source_media=str(film), script=script, auto_approve_usd=0, aspect="16:9")
    assert s["status"] == "done", s["error"]
    assert loudness(s["file"], 3.5, 1) > 500
    assert "rights belong" in (Path(s["file"]).parent / "description.txt").read_text()


def test_refuses_bad_requests(tmp_path):
    with pytest.raises(ToolError):
        make(duration_seconds=901)
    with pytest.raises(ToolError, match="does not exist"):
        make(music_file="/nope.mp3")
    with pytest.raises(ToolError, match="VF_MAX_PROJECT_USD"):
        make(auto_approve_usd=5000)
    with pytest.raises(ToolError):
        make(mode="film_commentary")
    with pytest.raises(ToolError):
        call("get_video", project_id="../../etc")


def test_limit_agreed_in_advance_is_respected(monkeypatch):
    s = make()
    pid = s["project_id"]
    monkeypatch.setattr(Studio, "estimate", lambda self: s_est(self))
    from video_factory.models import CostLine, Estimate

    def s_est(_):
        return Estimate(lines=[CostLine(item="x", usd=9, detail="")], total_usd=9, notes=[])

    settings, store = server._open()
    store.update(pid, lambda p: setattr(p, "auto_approve_usd", 5.0))
    Studio(settings, store, store.get(pid)).save_script(store.get(pid).script)
    assert worker.auto_render(settings, store, pid) is False
    assert "above the $5.00" in call("get_video", project_id=pid)["warnings"][-1]
    with pytest.raises(ToolError, match="estimate is \\$9.00"):
        call("render_video", project_id=pid, approve_usd=5)


def test_one_failed_piece_keeps_the_rest_and_can_be_continued(monkeypatch):
    real = speech.speak
    calls = []

    def flaky(s, text, *a, **k):
        calls.append(text)
        if len(calls) == 1:
            raise ProviderError("busy", status=400)
        return real(s, text, *a, **k)

    monkeypatch.setattr(speech, "speak", flaky)
    s = make()
    script = call("get_script", project_id=s["project_id"])
    for n, shot in enumerate(script["shots"]):
        shot["lines"][0]["text"] = f"Line number {n}."
    call("change_script", project_id=s["project_id"], script=script)
    failed = call("render_video", project_id=s["project_id"], approve_usd=0)
    assert failed["status"] == "failed" and "busy" in failed["error"]
    n = len(calls)
    assert call("render_video", project_id=s["project_id"], approve_usd=0)["status"] == "done"
    assert len(calls) == n + 1


def test_cancel_and_continue(monkeypatch):
    s = make()
    pid = s["project_id"]
    real = Studio.make_shot

    def cancel_during(self, *a):
        self.store.request_cancel(pid)
        threading.Event().wait(3.5)
        self.tick()
        return real(self, *a)

    monkeypatch.setattr(Studio, "make_shot", cancel_during)
    assert call("render_video", project_id=pid, approve_usd=0)["status"] == "cancelled"
    monkeypatch.setattr(Studio, "make_shot", real)
    assert call("render_video", project_id=pid, approve_usd=0)["status"] == "done"


def test_setup_report_never_shows_keys(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-verysecretvalue123")
    assert "verysecret" not in json.dumps(call("check_setup"))


def test_exact_word_times_survive_leading_silence(tmp_path):
    s = make(voice_source="caller")
    line = call("get_voice_script", project_id=s["project_id"])["lines"][0]["line_id"]
    voice = tone(tmp_path / "v.wav", 1.5)
    late = tmp_path / "late.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(voice), "-af", "adelay=2000:all=1", str(late)], check=True
    )
    words = [{"text": "Hi", "start": 2.0, "end": 2.6}, {"text": "you", "start": 2.8, "end": 3.4}]
    r = call(
        "submit_voice",
        project_id=s["project_id"],
        takes=[{"line_id": line, "audio_path": str(late), "words": words}],
    )
    assert r["rejected"] == {}
    settings, store = server._open()
    kept = next(
        v for v in Studio(settings, store, store.get(s["project_id"])).voice_lines() if v.line_id == line
    )
    data = json.loads(kept.words_path.read_text())
    assert data["words"][0]["start"] == pytest.approx(0.08, abs=0.01)
    assert data["seconds"] == pytest.approx(1.58, abs=0.1)


def test_list_voices():
    assert call("list_voices")["result"][0]["voice_id"]


def test_subtitles_added_later_are_used(tmp_path):
    film = tmp_path / "film.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=6", str(film)], check=True
    )
    s = make(mode="film_commentary", source_media=str(film), idea="x 6 seconds")
    settings, store = server._open()
    studio = Studio(settings, store, store.get(s["project_id"]))
    assert studio.load_film().words == []
    film.with_suffix(".srt").write_text("1\n00:00:01,000 --> 00:00:03,000\nHello there.\n")
    assert [w.text for w in studio.load_film().words] == ["Hello", "there."]
