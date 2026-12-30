"""Captions, the final edit and the last check."""

import os
import random
import re
import resource
import subprocess
import threading
import time
from itertools import accumulate
from pathlib import Path

import pytest

from test_media_shots import clip, gray_frames, make, quiet, rms_db, samples, tone
from video_factory.errors import Cancelled, InputError
from video_factory.media import ff, shots
from video_factory.media.captions import write_ass
from video_factory.media.check import inspect
from video_factory.media.edit import EditShot, assemble
from video_factory.models import Word

SIZE = (270, 480)


def shot_file(folder: Path, name: str, seconds: float, look: str) -> Path:
    source = make(
        folder / f"{name}-src.mp4",
        "-f",
        "lavfi",
        "-i",
        f"{look}{':' if '=' in look else '='}s=270x480:r=30:d={seconds + 0.2}",
    )
    out = folder / f"{name}.mp4"
    shots.normalise(source, out, size=SIZE, seconds=seconds, tick=quiet)
    return out


def loudness(path: Path) -> tuple[float, float]:
    log = subprocess.run(
        ["ffmpeg", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr  # fmt: skip
    summary = log[log.rindex("Summary:") :]
    return (
        float(re.search(r"I:\s+(-?[\d.]+) LUFS", summary)[1]),
        float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", summary)[1]),
    )


# --- captions ----------------------------------------------------------------------------------------------


def seconds(stamp: str) -> float:
    hours, minutes, rest = stamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(rest)


def events(path: Path) -> list[tuple[float, float, str, str]]:
    """(start, end, override tags, visible text) of every line."""
    found = []
    for line in path.read_text().splitlines():
        if line.startswith("Dialogue:"):
            parts = line.split(",", 9)
            tags = "".join(re.findall(r"(?<!\\)\{[^}]*\}", parts[9]))
            found.append(
                (seconds(parts[1]), seconds(parts[2]), tags, re.sub(r"(?<!\\)\{[^}]*\}", "", parts[9]))
            )
    return found


def spoken(text: str, step: float = 0.3) -> list[Word]:
    return [Word(text=t, start=i * step, end=(i + 1) * step) for i, t in enumerate(text.split())]


def test_captions_never_overlap_and_stay_small_groups(tmp_path):
    rng = random.Random(1)
    clock, words = 0.0, []
    for number in range(400):
        start = clock + rng.choice([0, 0, 0.05, 1.2, -0.05])
        words.append(
            Word(
                text=f"w{number}" + rng.choice(["", "", ".", "x" * 30]), start=max(0, start), end=start + 0.3
            )
        )
        clock = start + 0.3
    write_ass(words, tmp_path / "c.ass", size=(1080, 1920))
    lines = events(tmp_path / "c.ass")
    assert all(a[1] <= b[0] for a, b in zip(lines, lines[1:], strict=False))
    assert all(1 <= len(line[3].split()) <= 3 for line in lines)
    assert sum("&H00E6FF&" in line[2] for line in lines) == len(lines) >= 395


def test_captions_cannot_inject(tmp_path):
    nasty = ["{\\fs300}big", "a\\Nb", "}{\\p1}m", "line\nbreak,1,2", "\x00\x1b🙂ok"]
    write_ass([Word(text=t, start=i, end=i + 0.5) for i, t in enumerate(nasty)], tmp_path / "c.ass", size=(1080, 1920),
              titles=[(0, 1, "{\\an1}T\\hx")])  # fmt: skip
    text = (tmp_path / "c.ass").read_text()
    assert "\\fs300}" not in text and "\\Nb" not in text and "\\hx" not in text and "{\\p1" not in text
    assert "line break,1,2" in text and "}ok{" in text


def test_japanese_sentence_is_cut_up(tmp_path):
    write_ass(
        [Word(text="五条悟と空条承太郎が渋谷で戦ったらどうなる", start=0, end=4)],
        tmp_path / "c.ass",
        size=(1080, 1920),
    )
    lines = events(tmp_path / "c.ass")
    assert "".join(line[3] for line in lines) == "五条悟と空条承太郎が渋谷で戦ったらどうなる"
    assert len(lines) == 3 and all("Hiragino Sans\\" in line[2] for line in lines)


@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080), (1080, 1080)])
def test_captions_stay_inside_the_safe_area(tmp_path, size):
    write_ass(spoken("Pneumonoultramicroscopicsilicovolcanoconiosis WWWWWWWWWW MMMMMMMMMM"), tmp_path / "c.ass", size=size,
              titles=[(0, 1, "The incomprehensibilities of Donaudampfschifffahrtselektrizitätenhauptbetriebswerk " * 2)])  # fmt: skip
    out = tmp_path / "f.png"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=black:s={size[0]}x{size[1]}:d=1",
         "-vf", "ass=c.ass", "-frames:v", "1", str(out)], check=True, cwd=tmp_path,
    )  # fmt: skip
    from PIL import Image

    left, top, right, bottom = Image.open(out).convert("L").point(lambda v: 255 * (v > 60)).getbbox()
    assert left > size[0] * 0.07 and right < size[0] * 0.93 and top > size[1] * 0.05
    assert right - left > size[0] * 0.5
    assert bottom < size[1] * (0.75 if size[1] > size[0] else 0.95)


# --- edit --------------------------------------------------------------------------------------------------


def test_sync_to_the_end(tmp_path):
    """A white flash and a beep open every shot. Lengths are not whole frames, and drift must not build up."""
    rng = random.Random(7)
    lengths = [round(rng.uniform(0.6, 2.4), 3) for _ in range(60)]
    beep = tone(tmp_path / "beep.mp3", 0.1)
    edit = []
    for number, length in enumerate(lengths):
        picture = tmp_path / f"{number}.mp4"
        source = make(
            tmp_path / "src.mp4", "-f", "lavfi", "-i", f"color=black:s=270x480:r=30:d={length + 0.2}",
            "-vf", "drawbox=c=white:t=fill:enable='lt(n,3)'",
        )  # fmt: skip
        shots.normalise(source, picture, size=SIZE, seconds=length, tick=quiet)
        edit.append(EditShot(picture, length, voice=beep))
    out = tmp_path / "film.mp4"
    total = assemble(edit, out, size=SIZE, tick=quiet)
    assert total == pytest.approx(sum(lengths), abs=1 / 60)
    assert ff.probe(out).frames == round(sum(lengths) * 30)

    starts = [0.0, *accumulate(lengths)][:-1]
    bright = [sum(f) / len(f) > 128 for f in gray_frames(out)]
    flashes = [i / 30 for i in range(len(bright)) if bright[i] and (i == 0 or not bright[i - 1])]
    sound = samples(out)
    loud = [max(map(abs, sound[i : i + 240])) > 3000 for i in range(0, len(sound), 240)]
    beeps = [i / 200 for i in range(len(loud)) if loud[i] and not any(loud[max(0, i - 40) : i])]
    assert len(flashes) == len(beeps) == 60
    picture_error = max(abs(a - b) for a, b in zip(flashes, starts, strict=True))
    sound_error = max(abs(a - b) for a, b in zip(beeps, starts, strict=True))
    print(f"\npicture off by {picture_error * 1000:.1f} ms, sound by {sound_error * 1000:.1f} ms")
    assert picture_error < 0.02 and sound_error < 0.04
    assert max(abs(a - b) for a, b in zip(flashes, beeps, strict=True)) < 0.05


def test_mix_levels_ducking_and_music_loop(tmp_path):
    picture = shot_file(tmp_path, "a", 4, "testsrc2")
    voice = tone(tmp_path / "v.wav", 3, "-12dB")
    music = make(tmp_path / "m.mp3", "-f", "lavfi", "-i", "sine=f=2000:d=5")
    edit = [EditShot(picture, 4, voice=voice, voice_delay=0.2), EditShot(picture, 4), EditShot(picture, 4)]
    out = tmp_path / "o.mp4"
    progress = []
    assert assemble(edit, out, size=SIZE, music=music, tick=quiet, on_progress=progress.append) == 12
    assert progress == sorted(progress) and progress[-1] == 1
    loud, peak = loudness(out)
    assert loud == pytest.approx(-14, abs=1) and peak <= -1.5

    only_music = tmp_path / "hi.wav"
    make(only_music, "-i", str(out), "-af", "highpass=f=1200,highpass=f=1200,highpass=f=1200")
    under_voice, alone = rms_db(samples(only_music, 1.5, 1)), rms_db(samples(only_music, 6, 1))
    assert 5 < alone - under_voice < 20
    level = [rms_db(samples(only_music, t / 2, 0.4)) for t in range(10, 18)]
    assert max(level) - min(level) < 4  # no hole where the 5-second music repeats
    assert rms_db(samples(only_music, 11.85, 0.1)) < alone - 15  # faded out


def test_own_sound_is_lower_under_a_voice(tmp_path):
    source = clip(tmp_path / "s.mp4", 3)
    picture = tmp_path / "p.mp4"
    shots.normalise(source, picture, size=SIZE, seconds=3, tick=quiet, keep_audio=True)
    hush = make(tmp_path / "h.wav", "-f", "lavfi", "-i", "anullsrc=d=2")
    out = tmp_path / "o.mp4"
    edit = [
        EditShot(picture, 3, keep_audio=True, voice=hush),
        EditShot(picture, 3, keep_audio=True),
        EditShot(picture, 3),
    ]
    assemble(edit, out, size=SIZE, tick=quiet)
    low, full, none = (rms_db(samples(out, t, 1)) for t in (1, 4, 7))
    assert full - low == pytest.approx(12, abs=1.5) and none < -70


def test_voice_length_rules(tmp_path):
    picture = shot_file(tmp_path, "a", 1, "testsrc2")
    with pytest.raises(InputError, match="voice of shot 1"):
        assemble(
            [EditShot(picture, 1, voice=tone(tmp_path / "v.wav", 1.2))],
            tmp_path / "o.mp4",
            size=SIZE,
            tick=quiet,
        )
    assert not (tmp_path / "o.mp4").exists() and not list(tmp_path.glob(".*"))
    # Up to 0.1 s too long is squeezed in, not cut: the quiet-loud ending must survive.
    voice = make(
        tmp_path / "w.wav",
        "-f",
        "lavfi",
        "-i",
        "sine=d=1.08",
        "-af",
        "volume='if(gt(t,1.03),1,0.05)':eval=frame",
    )
    assemble([EditShot(picture, 1, voice=voice)], tmp_path / "o.mp4", size=SIZE, tick=quiet)
    assert (
        rms_db(samples(tmp_path / "o.mp4", 0.96, 0.03)) > rms_db(samples(tmp_path / "o.mp4", 0.5, 0.3)) + 10
    )


def test_fade_keeps_length_and_odd_names_and_foreign_shots(tmp_path):
    folder = tmp_path / 'it\'s [odd], 50%: "x";'
    folder.mkdir()
    white = shot_file(folder, "w", 1, "color=white")
    foreign = make(folder / "f,o'r.mov", "-f", "lavfi", "-i", "color=white:s=640x360:r=25:d=1")
    write_ass(spoken("hello odd world"), folder / "c'a:p,t[s].ass", size=SIZE)
    out = folder / "fi'nal.mp4"
    edit = [EditShot(white, 1), EditShot(foreign, 1, fade=True), EditShot(white, 1)]
    assert assemble(edit, out, size=SIZE, ass=folder / "c'a:p,t[s].ass", tick=quiet) == 3
    light = [sum(f[: 27 * 10]) / 270 for f in gray_frames(out)]
    assert len(light) == 90 and light[30] < 40 and light[15] > 200 and light[45] > 200 and light[60] > 200
    assert [p.name for p in folder.glob(".*")] == []


def test_cancelled_edit_leaves_nothing(tmp_path):
    picture = shot_file(tmp_path, "a", 2, "testsrc2")
    before = set(tmp_path.iterdir())
    count = 0

    def tick():
        nonlocal count
        count += 1
        if count == 8:
            raise Cancelled("stop")

    with pytest.raises(Cancelled):
        assemble([EditShot(picture, 2)] * 20, tmp_path / "o.mp4", size=SIZE, tick=tick)
    assert set(tmp_path.iterdir()) == before


# --- check -------------------------------------------------------------------------------------------------


def test_inspect(tmp_path):
    good = shot_file(tmp_path, "g", 3, "testsrc2")
    assert inspect(good, 3, SIZE, False) == []
    assert inspect(good, 3, SIZE, True) == ["The film is silent."]
    assert len(inspect(good, 5, (10, 10), False)) == 2
    bad = make(tmp_path / "b.mp4", "-f", "lavfi", "-i", "color=black:s=270x480:r=30:d=12", "-f", "lavfi", "-i", "sine=d=1", "-af", "apad", "-t", "12")  # fmt: skip
    report = " ".join(inspect(bad, 12, SIZE, True))
    assert "black from 0.0s to 12.0s" in report and "frozen" in report and "no sound from 1.0s" in report
    assert inspect(tmp_path / "none.mp4", 1, SIZE, True)[0].startswith("Cannot open")


def test_inspect_sees_a_frozen_photograph(tmp_path):
    from PIL import Image

    Image.effect_noise((300, 500), 60).save(tmp_path / "p.png")
    shots.still(tmp_path / "p.png", tmp_path / "s.mp4", size=SIZE, seconds=10, move="none", tick=quiet)
    assert "frozen" in " ".join(inspect(tmp_path / "s.mp4", 10, SIZE, False))


def test_inspect_accepts_stills_and_fades(tmp_path):
    from PIL import Image

    Image.linear_gradient("L").resize((900, 1600)).convert("RGB").save(tmp_path / "p.png")
    for move, length in (("in", 20), ("none", 7)):
        shots.still(
            tmp_path / "p.png", tmp_path / f"{move}.mp4", size=SIZE, seconds=length, move=move, tick=quiet
        )
    edit = [EditShot(tmp_path / "in.mp4", 20, fade=True), EditShot(tmp_path / "none.mp4", 7, fade=True)]
    assemble(edit, tmp_path / "o.mp4", size=SIZE, tick=quiet)
    assert inspect(tmp_path / "o.mp4", 27, SIZE, False) == []


# --- the big one -------------------------------------------------------------------------------------------


@pytest.mark.skipif(not os.environ.get("VF_SLOW_TESTS"), reason="set VF_SLOW_TESTS=1 to run")
@pytest.mark.timeout(3000)
def test_full_length_film(tmp_path):
    """15 minutes, 200 shots, full HD, voice, music, effects and captions."""
    size = (1080, 1920)
    kinds = []
    for number, look in enumerate(
        ("testsrc2", "mandelbrot", "gradients=speed=0.05", "life=mold=10:ratio=0.1")
    ):
        source = make(tmp_path / f"s{number}.mp4", "-f", "lavfi", "-i", f"{look}{':' if '=' in look else '='}s=1080x1920:r=30", "-t", "5", "-pix_fmt", "yuv420p")  # fmt: skip
        kinds.append(tmp_path / f"k{number}.mp4")
        shots.normalise(source, kinds[-1], size=size, seconds=4.5, tick=quiet)
    voice, music, sfx = (
        tone(tmp_path / "v.mp3", 3.5),
        tone(tmp_path / "m.mp3", 60),
        tone(tmp_path / "x.mp3", 2),
    )
    edit = [
        EditShot(
            kinds[i % 4],
            4.5,
            voice=voice,
            sfx=sfx if i % 3 == 0 else None,
            keep_audio=i % 5 == 0,
            fade=i % 10 == 0,
        )
        for i in range(200)
    ]
    write_ass(spoken("the quick brown fox jumps over the lazy dog. " * 330), tmp_path / "c.ass", size=size)
    peak = 0
    done = threading.Event()

    def watch():
        nonlocal peak
        while not done.wait(1):
            listing = subprocess.run(["ps", "-axo", "ppid,rss,comm"], capture_output=True, text=True).stdout
            mine = [line.split(None, 2) for line in listing.splitlines()[1:]]
            peak = max(peak, sum(int(r) for p, r, c in mine if int(p) == os.getpid() and "ffmpeg" in c))

    watcher = threading.Thread(target=watch)
    watcher.start()
    ticks = [time.monotonic()]
    started = time.monotonic()
    try:
        total = assemble(edit, tmp_path / "o.mp4", size=size, music=music, ass=tmp_path / "c.ass",
                         tick=lambda: ticks.append(time.monotonic()))  # fmt: skip
    finally:
        done.set()
        watcher.join()
    edited = time.monotonic() - started
    problems = inspect(tmp_path / "o.mp4", 900, size, True)
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gap = max(b - a for a, b in zip(ticks, ticks[1:], strict=False))
    print(
        f"\nedit {edited:.0f}s, check {time.monotonic() - started - edited:.0f}s, ffmpeg {peak / 1024:.0f} MB, "
        f"python {own / 1e6:.0f} MB, file {(tmp_path / 'o.mp4').stat().st_size / 1e6:.0f} MB, longest tick gap {gap:.1f}s, "
        f"loudness {loudness(tmp_path / 'o.mp4')}, {problems}"
    )
    assert total == 900 and ff.probe(tmp_path / "o.mp4").frames == 27000 and gap < 5 and problems == []
