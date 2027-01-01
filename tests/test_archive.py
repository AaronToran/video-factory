"""The index of the user's own footage, and videos cut from it. The sample archive is folder/folder/title/file."""

import os
import shutil
from pathlib import Path

import pytest
from fastmcp.exceptions import ToolError

from test_media_shots import make
from test_server import call, practice  # noqa: F401 - a fixture
from video_factory import archive as module
from video_factory.archive import Archive, name_parts, place
from video_factory.config import load_settings
from video_factory.errors import BudgetError, InputError
from video_factory.media import film
from video_factory.store import Store

SRT = "1\n00:00:00,500 --> 00:00:02,500\nThe lighthouse keeper lights the lamp.\n\n2\n00:00:04,000 --> 00:00:05,500\nA storm is coming.\n"


def colours(out: Path, *names: str) -> Path:
    """A film of 3 second scenes, each in one colour."""
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = [x for n in names for x in ("-f", "lavfi", "-i", f"color={n}:s=320x180:r=30:d=3")]
    joined = "".join(f"[{i}:v]" for i in range(len(names)))
    sound = ("-f", "lavfi", "-i", f"sine=f=440:d={3 * len(names)}")
    graph = f"{joined}concat=n={len(names)}[v]"
    return make(out, *inputs, *sound, "-filter_complex", graph, "-map", "[v]", "-map", f"{len(names)}:a", "-pix_fmt", "yuv420p")


@pytest.fixture(scope="module")
def films(tmp_path_factory):
    root = tmp_path_factory.mktemp("films")
    colours(root / "Drama/Coast/Lighthouse Nights/lighthouse.mp4", "red", "blue", "green")
    (root / "Drama/Coast/Lighthouse Nights/lighthouse.srt").write_text(SRT)
    colours(root / "Family/1994/Beach_Holiday/tape 3.mov", "yellow", "white")
    colours(root / "loose.mp4", "gray", "orange")
    (root / "Family/1994/Broken/bad.mp4").parent.mkdir()
    (root / "Family/1994/Broken/bad.mp4").write_bytes(os.urandom(5000))
    (root / "Family/@eaDir/x").mkdir(parents=True)
    shutil.copy(root / "loose.mp4", root / "Family/@eaDir/x/thumb.mp4")
    (root / "Family/._tape.mov").write_bytes(b"junk")
    return root


@pytest.fixture
def nas(films, tmp_path, monkeypatch):
    shutil.copytree(films, tmp_path / "nas")
    monkeypatch.setenv("VF_FOOTAGE_DIR", str(tmp_path / "nas"))
    return tmp_path / "nas"


def index(**kw):
    made = Archive(load_settings())
    made.update(**kw)
    return made


def paths(hits):
    return [h.clip.path for h in hits]


def test_title_is_the_folder_that_holds_the_file():
    assert name_parts("Films/Noir/Night Train/movie.mkv") == ("Night Train", ("Films", "Noir"))
    assert name_parts("a/b/c/d/e/f.mp4") == ("e", ("a", "b", "c", "d"))
    assert name_parts("Title/f.mp4") == ("Title", ())
    assert name_parts("f.mp4") == ("f", ())


def test_index_and_search(nas):
    before = sorted((str(p), p.stat().st_mtime_ns) for p in nas.rglob("*"))
    made = index()
    state = made.status()
    assert (state["files"], state["looked"], state["with_speech"], state["unreadable"]) == (4, 3, 1, 1)
    assert not state["running"] and state["progress"] == "Up to date"
    first = made.search("keeper lamp")[0]
    assert (first.kind, first.start, first.clip.title, first.clip.categories) == ("speech", 0.5, "Lighthouse Nights", ("Drama", "Coast"))
    assert paths(made.search("holiday 1994")) == ["Family/1994/Beach_Holiday/tape 3.mov"], "folder names, without unreadable files"
    assert made.search("coast storm")[0].text.startswith("A storm"), "folder names and speech work together"
    assert paths(made.search("nights holiday", within="family"))[0].startswith("Family/")
    assert made.search("zebra") == [] and made.search("the \"of* (") == []
    assert made.search("olida")[0].kind == "file", "part of a name"
    clip = first.clip
    assert clip.seconds == pytest.approx(9, abs=0.1) and len(made.sheet_paths(clip)) == 1
    assert sorted((str(p), p.stat().st_mtime_ns) for p in nas.rglob("*")) == before, "the footage is only read"


def test_only_new_and_changed_files_are_opened(nas, monkeypatch):
    opened = []
    real = film.check_source
    monkeypatch.setattr(film, "check_source", lambda p: (opened.append(p.name), real(p))[1])
    made = index()
    assert len(opened) == 4
    index()
    assert len(opened) == 4
    colours(nas / "loose.mp4", "black", "white", "black")
    (nas / "Family/1994/Beach_Holiday/tape 3.srt").write_text(SRT)
    index()
    assert sorted(opened[4:]) == ["loose.mp4", "tape 3.mov"]
    assert made.search("loose")[0].clip.seconds == pytest.approx(9, abs=0.1)
    assert made.search("lamp", within="beach"), "subtitles that were added later are read"


def test_a_moved_file_keeps_its_id_and_what_is_known(nas):
    made = index()
    old = made.search("keeper")[0].clip
    (nas / "Classics").mkdir()
    shutil.move(nas / "Drama/Coast/Lighthouse Nights", nas / "Classics/Lighthouse Nights")
    index()
    new = made.search("keeper classics")[0]
    assert new.clip.id == old.id and new.clip.path == "Classics/Lighthouse Nights/lighthouse.mp4" and new.text
    shutil.rmtree(nas / "Classics")
    index()
    assert made.search("keeper") == [] and made.status()["files"] == 3


def test_a_drive_that_is_away_loses_nothing(nas, tmp_path):
    made = index()
    clip = made.search("keeper")[0].clip
    nas.rename(tmp_path / "away")
    with pytest.raises(InputError, match="cannot be reached"):
        index()
    nas.mkdir()  # an unplugged drive can leave an empty folder behind
    with pytest.raises(InputError, match="empty now"):
        index()
    assert made.search("keeper")[0].clip == clip, "searching needs no drive"
    with pytest.raises(InputError, match="no longer"):
        made.file(clip.id)


def test_a_drive_lost_halfway_is_not_taken_for_damaged_files(nas, tmp_path, monkeypatch):
    def lost(path):
        nas.rename(tmp_path / "away")
        raise InputError("cannot be played")

    monkeypatch.setattr(film, "check_source", lost)
    with pytest.raises(InputError, match="cannot be reached"):
        index()
    assert Archive(load_settings()).status()["unreadable"] == 0


def test_only_indexed_files_can_be_opened(nas):
    made = index()
    for bad in ("../../etc/passwd", "Drama/Coast", "' OR 1=1 --", ""):
        with pytest.raises(InputError, match="no file"):
            made.file(bad)


def describer(monkeypatch, cost):
    asked = []

    def answer(s, system, user, model, *, images, on_cost, **k):
        asked.append(user)
        on_cost(cost)
        return model(frames=[{"seconds": 1.5, "seen": "a red curtain in a theatre"}, {"seconds": 999, "seen": "made up"}])

    monkeypatch.setattr(module.llm, "complete_json", answer)
    return asked


def test_described_pictures_can_be_searched_and_stay_inside_the_limit(nas, monkeypatch):
    asked = describer(monkeypatch, 0.2)
    with pytest.raises(BudgetError, match=r"\$0.50"):
        index(describe=True, usd=0.5)
    assert len(asked) == 2, "0.20 twice, and then there is no room for another"
    made = index(describe=True, usd=5)
    assert len(asked) == 3 and made.status()["described"] == 3
    hit = made.search("theatre curtain coast")[0]
    assert (hit.kind, hit.start, hit.clip.title) == ("picture", 1.5, "Lighthouse Nights")
    assert not made.search("made up")
    settings = load_settings()
    assert Store(settings.data_dir).spent(module.LEDGER) == pytest.approx(0.6)


def test_names_in_other_scripts(nas):
    colours(nas / "アニメ/映画/千と千尋の神隠し/film.mp4", "red", "blue")
    made = index()
    assert made.search("千尋")[0].clip.title == "千と千尋の神隠し"


@pytest.mark.parametrize(
    ("at", "seconds", "cuts", "start"),
    [
        (4.0, 2, [3.0, 9.0], 4.0),  # fits before the next cut
        (8.0, 3, [3.0, 9.0], 6.0),  # starts earlier, to stay in the scene
        (4.0, 5, [3.0, 6.0], 3.04),  # the scene is too short: from its first frame
        (9.5, 4, [], 6.0),  # the end of the file
        (0.0, 4, [1.0], 0.0),
    ],
)
def test_clips_keep_clear_of_camera_cuts(at, seconds, cuts, start):
    assert place(at, seconds, cuts, 10.0) == pytest.approx(start)


# --- videos cut from it
pytestmark = pytest.mark.usefixtures("practice")


def test_a_video_is_cut_from_the_archive(nas):
    index()
    found = call("search_footage", words="lighthouse storm")
    assert found["hits"][0]["found"] == "said" and "described" in found["note"]
    sheet = call("look_at_footage", clip_id=found["hits"][0]["clip_id"], start=1, end=3)
    assert sheet.content[0].mime_type == "image/jpeg"
    s = call("create_video", idea="The lighthouse storm in 9 seconds", duration_seconds=9, aspect="16:9", visuals="footage", auto_approve_usd=0)
    assert (s["status"], s["error"], s["warnings"]) == ("done", "", [])
    shots = call("get_script", project_id=s["project_id"])["shots"]
    assert {x["visual"] for x in shots} == {"source_clip"} and shots[0]["source"] == found["hits"][0]["clip_id"]
    assert len({(x["source"], x["source_start"]) for x in shots}) == len(shots)


def test_a_finished_video_survives_without_the_drive(nas, tmp_path):
    index()
    s = call("create_video", idea="lighthouse in 6 seconds", duration_seconds=6, aspect="16:9", visuals="footage")
    nas.rename(tmp_path / "away")
    assert call("get_video", project_id=s["project_id"])["status"] == "awaiting_approval"
    s = call("render_video", project_id=s["project_id"], approve_usd=0)
    assert s["status"] == "failed" and "cannot be reached" in s["error"]
    (tmp_path / "away").rename(nas)
    assert call("render_video", project_id=s["project_id"], approve_usd=0)["status"] == "done"


def test_own_script_must_name_an_indexed_file(nas):
    clip = index().search("holiday")[0].clip
    shot = {"id": "s1", "visual": "source_clip", "duration": 5, "source": clip.id, "source_start": 99}
    s = call("create_video", idea="holiday", script={"title": "T", "shots": [shot]}, aspect="16:9")
    assert call("get_script", project_id=s["project_id"])["shots"][0]["source_start"] == pytest.approx(1, abs=0.1)
    with pytest.raises(ToolError, match="not in the footage index"):
        call("create_video", idea="holiday", script={"title": "T", "shots": [shot | {"source": "nothere"}]})


def test_says_what_to_do_without_an_index(monkeypatch):
    s = call("create_video", idea="a lighthouse", visuals="footage")
    assert s["status"] == "failed" and "video-factory index" in s["error"]
    with pytest.raises(ToolError, match="VF_FOOTAGE_DIR"):
        call("index_footage")
    assert call("index_footage", start=False)["files"] == 0


def test_indexing_through_the_tool_asks_before_it_spends(nas, monkeypatch):
    started = []
    monkeypatch.setattr("video_factory.server.start_indexing", lambda *a: started.append(a[1:]))
    with pytest.raises(ToolError, match="costs money"):
        call("index_footage", describe_pictures=True)
    call("index_footage", describe_pictures=True, max_usd=2, only="Drama")
    assert started == [("Drama", True, False, 2.0)]
