"""Shots, joins, sound helpers and film reading, on media made on the spot by ffmpeg."""

import array
import math
import subprocess
import time
from pathlib import Path

import pytest
from PIL import Image

from video_factory.errors import Cancelled, InputError, MediaError
from video_factory.media import ff, film, shots
from video_factory.media.audio import clean_voice, join_audio

SIZE = (270, 480)


def quiet():
    pass


def make(out: Path, *args: str) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(out)], check=True)
    return out


def clip(out: Path, seconds: float, size="320x240", rate="30", extra=()) -> Path:
    return make(
        out, "-f", "lavfi", "-i", f"testsrc2=s={size}:r={rate}:d={seconds}",
        "-f", "lavfi", "-i", f"sine=f=440:d={seconds}", "-pix_fmt", "yuv420p", *extra,
    )  # fmt: skip


def samples(path: Path, start: float = 0, seconds: float = 1e6) -> array.array:
    """Left channel as 16-bit numbers at 48 kHz."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(seconds), "-i", str(path), "-map", "0:a:0",
         "-af", "pan=mono|c0=c0", "-ar", "48000", "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    return array.array("h", raw)


def gray_frames(path: Path, size=(27, 48)) -> list[bytes]:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
         "-vf", f"scale={size[0]}:{size[1]}", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    step = size[0] * size[1]
    return [raw[i : i + step] for i in range(0, len(raw), step)]


def changed(a: bytes, b: bytes) -> bool:
    """More than the encoder's own noise."""
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a) > 0.3


def rms_db(values) -> float:
    power = sum(v * v for v in values) / max(1, len(values)) / 32768**2
    return 10 * math.log10(power) if power else -200


# --- ff ----------------------------------------------------------------------------------------------------


def running(marker: str) -> bool:
    return subprocess.run(["pgrep", "-f", marker], capture_output=True).returncode == 0


ENDLESS = ["-re", "-f", "lavfi", "-i", "testsrc2=d=600", "-f", "null", "-"]


def test_cancel_kills_ffmpeg(tmp_path):
    marker = f"title={tmp_path.name}-cancel"
    calls = []

    def tick():
        calls.append(time.monotonic())
        if len(calls) == 3:
            assert running(marker)
            raise Cancelled("stop")

    with pytest.raises(Cancelled):
        ff.run([*ENDLESS[:-3], "-metadata", marker, *ENDLESS[-3:]], tick=tick, timeout=60)
    assert not running(marker)
    assert max(b - a for a, b in zip(calls, calls[1:], strict=False)) < 5


def test_timeout_kills_ffmpeg(tmp_path):
    marker = f"title={tmp_path.name}-timeout"
    with pytest.raises(MediaError, match="longer than 1 seconds"):
        ff.run([*ENDLESS[:-3], "-metadata", marker, *ENDLESS[-3:]], tick=quiet, timeout=1)
    assert not running(marker)


def test_error_carries_the_reason_and_leaves_no_file(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a film" * 1000)
    with pytest.raises(MediaError, match="Invalid data"):
        ff.run([*ff.source(bad), "-f", "null", "-"], tick=quiet)
    with pytest.raises(MediaError), ff.atomic(tmp_path / "out.mp4") as tmp:
        tmp.write_bytes(b"half")
        raise MediaError("x")
    assert [p.name for p in tmp_path.iterdir()] == ["bad.mp4"]


@pytest.mark.parametrize(
    "text",
    [
        "#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\nsecret.ts\n#EXT-X-ENDLIST\n",
        "ffconcat version 1.0\nfile secret.ts\n",
    ],
)
@pytest.mark.parametrize("name", ["list.mp4", "list.m3u8", "list.ffconcat"])
def test_playlists_are_refused(tmp_path, text, name):
    clip(tmp_path / "secret.ts", 2)
    (tmp_path / name).write_text(text)
    with pytest.raises(InputError):
        film.check_source(tmp_path / name)


def test_numbered_pattern_is_not_an_image_sequence(tmp_path):
    for number in range(3):
        Image.new("RGB", (64, 64)).save(tmp_path / f"a{number}.png")
    with pytest.raises(MediaError):
        ff.probe(tmp_path / "a%d.png")


# --- normalise ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ['it\'s a [test], 100%d: "x";.mp4', "-y.mp4", "日本 語.mp4", "http:x.mp4"])
def test_odd_names(tmp_path, name):
    source = clip(tmp_path / "plain.mp4", 1).rename(tmp_path / name)
    out = tmp_path / f"out {name}"
    shots.normalise(source, out, size=SIZE, seconds=1, tick=quiet)
    shots.join([out, out], tmp_path / f"joined {name}", quiet)
    shots.last_frame(out, tmp_path / f"{name}.png")
    assert film.check_source(tmp_path / f"joined {name}").frames == 60


@pytest.mark.parametrize("seconds", [0.51, 2.0, 2.2, 5.0])
@pytest.mark.parametrize("fit", ["crop", "blur"])
def test_normalise_is_exact(tmp_path, seconds, fit):
    source = clip(tmp_path / "in.mkv", 2, rate="24000/1001")
    out = tmp_path / "out.mp4"
    shots.normalise(source, out, size=SIZE, seconds=seconds, tick=quiet, fit=fit, keep_audio=True)
    info = ff.probe(out)
    assert (info.width, info.height, info.fps, info.pix_fmt) == (*SIZE, 30, "yuv420p")
    assert info.frames == round(seconds * 30) and info.colorspace == "bt709" and info.square_pixels
    assert info.b_frames == 0
    assert abs(len(samples(out)) - info.frames * 1600) <= 1024
    assert rms_db(samples(out, 0.1, 0.3)) > -30


def test_short_source_is_slowed_then_held(tmp_path):
    source = clip(tmp_path / "in.mp4", 2)
    out = tmp_path / "out.mp4"
    shots.normalise(source, out, size=SIZE, seconds=4, tick=quiet)
    frames = gray_frames(out)
    moving = [i for i in range(1, 120) if changed(frames[i], frames[i - 1])]
    assert 64 <= max(moving) <= 72  # 2 s slowed by 15 % is 69 frames


def test_start_beyond_the_end_is_refused(tmp_path):
    source = clip(tmp_path / "in.mp4", 1)
    with pytest.raises(InputError, match="nothing at"):
        shots.normalise(source, tmp_path / "o.mp4", size=SIZE, seconds=1, start=3, tick=quiet)


def test_rotation_anamorphic_silent_and_variable_rate(tmp_path):
    plain = clip(tmp_path / "p.mp4", 1, size="320x180")
    turned = make(tmp_path / "r.mp4", "-display_rotation", "90", "-i", str(plain), "-c", "copy")
    assert (ff.probe(turned).width, ff.probe(turned).height) == (180, 320)
    wide = clip(tmp_path / "s.mp4", 1, size="180x180", extra=["-vf", "setsar=16/9"])
    assert ff.probe(wide).width == 320
    jumpy = make(
        tmp_path / "v.mkv", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=3",
        "-vf", "select='not(mod(n,7))+lt(n,20)'", "-fps_mode", "vfr",
    )  # fmt: skip
    for source in (turned, wide, jumpy):
        out = tmp_path / "out.mp4"
        shots.normalise(source, out, size=SIZE, seconds=1, tick=quiet, keep_audio=True)
        assert ff.probe(out).frames == 30 and ff.probe(out).has_audio


def test_hdr_becomes_sdr(tmp_path):
    source = make(
        tmp_path / "hdr.mp4", "-f", "lavfi", "-i", "testsrc2=s=320x180:d=1", "-vf",
        "format=gbrpf32le,zscale=tin=bt709:pin=bt709:min=gbr:t=smpte2084:p=bt2020:m=bt2020nc:r=tv:npl=200,format=yuv420p10le",
        "-c:v", "libx265", "-x265-params", "log-level=error:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc",
    )  # fmt: skip
    assert ff.probe(source).transfer == "smpte2084"
    shots.normalise(source, tmp_path / "o.mp4", size=(320, 180), seconds=1, tick=quiet)
    info = ff.probe(tmp_path / "o.mp4")
    assert info.pix_fmt == "yuv420p" and info.transfer == "bt709"


# --- join, stills, pictures --------------------------------------------------------------------------------


def test_join_copies_every_frame(tmp_path):
    parts = []
    for number, seconds in enumerate((1.0, 0.7, 1.3)):
        source = clip(tmp_path / f"s{number}.mp4", 2, extra=["-vf", f"hue=h={number * 90}"])
        parts.append(tmp_path / f"p{number}.mp4")
        shots.normalise(source, parts[-1], size=SIZE, seconds=seconds, tick=quiet, keep_audio=True)
    shots.join(parts, tmp_path / "j.mp4", quiet)
    expected = [frame for part in parts for frame in gray_frames(part)]
    assert gray_frames(tmp_path / "j.mp4") == expected and len(expected) == 90
    sound = samples(tmp_path / "j.mp4")
    assert abs(len(sound) - 90 * 1600) <= 1024
    # The tone never drops out at a seam.
    assert min(rms_db(sound[i : i + 960]) for i in range(4800, 90 * 1600 - 4800, 960)) > -30


def test_join_refuses_foreign_files(tmp_path):
    with pytest.raises(InputError, match="normalised"):
        shots.join([clip(tmp_path / "a.mp4", 1, extra=["-bf", "2"])], tmp_path / "j.mp4", quiet)


@pytest.mark.parametrize("move", ["in", "out", "left", "right", "up", "down", "none"])
def test_still_moves(tmp_path, move):
    picture = Image.effect_noise((600, 900), 60).resize((1200, 1800)).convert("RGBA")
    picture.save(tmp_path / "p%d.png")
    shots.still(tmp_path / "p%d.png", tmp_path / "o.mp4", size=SIZE, seconds=1.5, move=move, tick=quiet)
    frames = gray_frames(tmp_path / "o.mp4")
    assert len(frames) == 45
    assert changed(frames[5], frames[40]) == (move != "none")


def test_still_refuses_nonsense(tmp_path):
    (tmp_path / "p.png").write_text("hello")
    with pytest.raises(MediaError, match="Cannot read the picture"):
        shots.still(tmp_path / "p.png", tmp_path / "o.mp4", size=SIZE, seconds=1, tick=quiet)
    Image.new("RGB", (9, 9)).save(tmp_path / "q.png")
    with pytest.raises(InputError, match="camera move"):
        shots.still(tmp_path / "q.png", tmp_path / "o.mp4", size=SIZE, seconds=1, move="spin", tick=quiet)


def test_pictures_from_film(tmp_path):
    source = clip(tmp_path / "f.mp4", 6)
    frames = shots.sample_frames(source, [5, 0, 99], tmp_path / "frames", quiet)
    assert [Image.open(f).size for f in frames] == [(320, 240)] * 3
    shots.contact_sheet([(f, "12:04.5" * 20) for f in frames], tmp_path / "sheet.jpg", columns=2)
    assert Image.open(tmp_path / "sheet.jpg").size == (978, 558)
    film.frame_at(source, 3, tmp_path / "one.png")
    assert Image.open(tmp_path / "one.png").size == (320, 240)

    def cancel():
        raise Cancelled("stop")

    with pytest.raises(Cancelled):
        shots.sample_frames(source, [1] * 50, tmp_path / "more", cancel)


# --- sound helpers -----------------------------------------------------------------------------------------


def tone(
    out: Path, seconds: float, volume: str = "0dB", before: float = 0, after: float = 0, extra=()
) -> Path:
    chain = f"volume={volume},adelay={int(before * 1000)}:all=1,apad=pad_dur={after}"
    return make(out, "-f", "lavfi", "-i", f"sine=f=300:d={seconds}", "-af", chain, *extra)


def test_join_audio_places_parts(tmp_path):
    a = tone(tmp_path / "a.mp3", 1)
    b = tone(tmp_path / "b.wav", 1, before=0.5, extra=["-ar", "22050"])
    out = tmp_path / "o.wav"
    assert join_audio([(a, 0.5), (b, 3)], out, quiet) == pytest.approx(4.5, abs=0.06)
    sound = samples(out)
    level = rms_db(samples(b, 0.6, 0.5)) - 3  # mono spread over two speakers is as loud at 3 dB less in each
    assert rms_db(sound[: 48000 * 4 // 10]) < -80
    assert rms_db(sound[int(2 * 48000) : int(3.4 * 48000)]) < -80
    assert rms_db(sound[int(3.6 * 48000) : 4 * 48000]) == pytest.approx(level, abs=0.5)
    assert join_audio([(b, 0)], out, quiet, trim=True) == pytest.approx(1.05, abs=0.03)


@pytest.mark.parametrize("name", ["v.wav", "v.mp3", "v.m4a", "v.ogg", "v.flac"])
def test_clean_voice(tmp_path, name):
    source = tone(tmp_path / name, 2, "-20dB", 1, 1, ["-ar", "24000", "-strict", "-2"])
    seconds = clean_voice(source, tmp_path / "o.wav", tick=quiet)
    assert seconds == pytest.approx(2.16, abs=0.12)
    done = subprocess.run(
        ["ffmpeg", "-i", str(tmp_path / "o.wav"), "-af", "ebur128", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    loud = float(done.stderr.rsplit("I:", 1)[1].split()[0])
    assert loud == pytest.approx(-16, abs=1)
    assert clean_voice(source, tmp_path / "o.wav", start=1.5, end=2, gain_db=-6, tick=quiet) == pytest.approx(
        0.5, abs=0.02
    )


def test_clean_voice_refusals(tmp_path):
    silent = make(tmp_path / "s.wav", "-f", "lavfi", "-i", "anullsrc=d=2")
    mute = make(tmp_path / "m.mp4", "-f", "lavfi", "-i", "color=d=1")
    long = tone(tmp_path / "l.mp3", 310)
    for source, message in ((silent, "silent"), (mute, "no sound"), (long, "5 minutes")):
        with pytest.raises(MediaError, match=message):
            clean_voice(source, tmp_path / "o.wav", tick=quiet)
    assert clean_voice(long, tmp_path / "o.wav", start=300, tick=quiet) == pytest.approx(10, abs=0.1)
    assert clean_voice(tone(tmp_path / "t.wav", 0.2), tmp_path / "o.wav", tick=quiet) == pytest.approx(
        0.2, abs=0.05
    )


# --- film --------------------------------------------------------------------------------------------------


def test_check_source(tmp_path):
    good = clip(tmp_path / "g.mp4", 2)
    assert film.check_source(good).has_audio
    protected = tmp_path / "d.mp4"
    protected.write_bytes(good.read_bytes().replace(b"avc1\0\0\0\0\0\0", b"encv\0\0\0\0\0\0"))
    with pytest.raises(InputError, match="copy-protected|damaged"):
        film.check_source(protected)
    with pytest.raises(InputError, match="no picture"):
        film.check_source(tone(tmp_path / "a.mp3", 2))
    with pytest.raises(InputError, match="no file"):
        film.check_source(tmp_path / "none.mp4")


def test_find_scenes(tmp_path):
    colours = [("red", 3), ("blue", 0.4), ("green", 2), ("white", 25), ("black", 2)]
    inputs = [x for c, d in colours for x in ("-f", "lavfi", "-i", f"color={c}:s=320x240:r=25:d={d}")]
    source = make(tmp_path / "f.mp4", *inputs, "-filter_complex", "concat=n=5")
    scenes = film.find_scenes(source, quiet)
    starts = [s.start for s in scenes]
    assert starts == pytest.approx([0, 3, 5.4, 17.9, 30.4], abs=0.45)
    assert scenes[-1].end == pytest.approx(32.4, abs=0.05)
    assert all(0.7 <= s.end - s.start <= 20 for s in scenes)


def test_tidy_scenes():
    scenes = film._tidy([0.2, 5, 5.3, 5.6, 9.8], 10)
    assert [(s.start, s.end) for s in scenes] == [(0, 5), (5, 10)]


def test_extract_audio(tmp_path):
    film.extract_audio(clip(tmp_path / "f.mp4", 3), tmp_path / "a.mp3", quiet)
    assert ff.probe(tmp_path / "a.mp3").duration == pytest.approx(3, abs=0.1)
    mute = make(tmp_path / "m.mp4", "-f", "lavfi", "-i", "color=d=1")
    with pytest.raises(InputError, match="no sound"):
        film.extract_audio(mute, tmp_path / "b.mp3", quiet)


def test_read_subtitles(tmp_path):
    srt = "\ufeff1\r\n00:00:01,000 --> 00:00:03,000\r\n<i>Hello</i> {\\an8}there\r\nR&amp;D\r\n\r\n2\r\n01:00:00,5 --> 01:00:01,0\r\nCafé\r\n"
    vtt = "WEBVTT\n\nNOTE hidden\n\nid\n00:01.000 --> 00:02.000 align:start\n<v Bob>Hi &lt;you&gt;\n"
    for encoding in ("utf-8", "utf-16"):
        (tmp_path / "a.srt").write_bytes(srt.encode(encoding))
        words = film.read_subtitles(tmp_path / "a.srt")
        assert [w.text for w in words] == ["Hello", "there", "R&D", "Café"]
        assert words[0].start == 1 and words[2].end == 3 and words[3].start == 3600.5
    (tmp_path / "l.srt").write_bytes(srt.lstrip("\ufeff").encode("cp1252"))
    assert film.read_subtitles(tmp_path / "l.srt")[-1].text == "Café"
    (tmp_path / "a.vtt").write_text(vtt)
    assert [w.text for w in film.read_subtitles(tmp_path / "a.vtt")] == ["Hi", "<you>"]
    (tmp_path / "e.srt").write_text("")
    with pytest.raises(InputError, match="no subtitles"):
        film.read_subtitles(tmp_path / "e.srt")
