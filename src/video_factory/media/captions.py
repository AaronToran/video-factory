"""Burnt-in captions: short groups of words with the spoken one highlighted, plus titles, as an .ass file."""

from __future__ import annotations

import re
import struct
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from PIL import ImageFont

from ..models import Word
from . import ff

Style = Literal["bold", "clean"]

_FONTS = Path("/System/Library/Fonts")
_EXTRA = _FONTS / "Supplemental"
_UNICODE = ("Arial Unicode MS", _EXTRA / "Arial Unicode.ttf")
_KANA = "\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f"
_HAN = "\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef"
_THAI = "\u0e00-\u0e7f"
_JAPANESE_FONTS = [("Hiragino Sans", _FONTS / "ヒラギノ角ゴシック W7.ttc"), _UNICODE]
# (characters, [(font family, file), ...]). The first match is used, with its first installed font.
_SCRIPTS: list[tuple[str, list[tuple[str, Path]]]] = [
    (_KANA, _JAPANESE_FONTS),
    (_HAN, [("Hiragino Sans GB", _FONTS / "Hiragino Sans GB.ttc"), _UNICODE]),
    (
        "\u1100-\u11ff\u3130-\u318f\uac00-\ud7af",
        [("Apple SD Gothic Neo", _FONTS / "AppleSDGothicNeo.ttc"), _UNICODE],
    ),
    (_THAI, [("Thonburi", _FONTS / "Thonburi.ttc"), ("Thonburi", _EXTRA / "Thonburi.ttc"), _UNICODE]),
    ("\u0900-\u097f", [("Kohinoor Devanagari", _FONTS / "Kohinoor.ttc"), _UNICODE]),
    ("\u0980-\u09ff", [("Kohinoor Bangla", _FONTS / "KohinoorBangla.ttc"), _UNICODE]),
    # Hebrew, Arabic, Vietnamese and other accented letters: Arial Black lacks these, plain Arial has them.
    (
        "\u0590-\u06ff\u0750-\u077f\ufb1d-\ufeff\u0180-\u024f\u1e00-\u1eff",
        [("Arial", _EXTRA / "Arial Bold.ttf")],
    ),
    ("\u0a00-\u0dff\u0e80-\u10ff\u1200-\u1dff", [_UNICODE]),
]
_LATIN = [
    ("Arial Black", _EXTRA / "Arial Black.ttf"),
    ("Arial", _EXTRA / "Arial Bold.ttf"),
    ("DejaVu Sans", Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
]
_UNSPACED = re.compile(f"[{_KANA}{_HAN}{_THAI}]")  # written without spaces between words
_NO_LINE_START = "ぁぃぅぇぉっゃゅょァィゥェォッャュョー、。，．！？…」』）】\u0e31\u0e34-\u0e3a\u0e47-\u0e4e"
_WRAP_PIECE = re.compile(rf"{_UNSPACED.pattern}[{_NO_LINE_START}]*|(?:(?!{_UNSPACED.pattern})\S)+|\s")
_SENTENCE_END = re.compile(r"[.!?…。！？]['\"”’」』)]*$")
_REFERENCE = 100  # size at which text is measured

MAX_WORDS = 3
MAX_UNSPACED = 9  # characters per group when words have no spaces
MAX_GAP = 0.6
HOLD = 0.25


@dataclass(frozen=True)
class _Look:
    text_size: float  # shares of the short side
    title_size: float
    outline: float
    highlight: str  # &HBBGGRR


_LOOKS = {"bold": _Look(0.086, 0.070, 0.0065, "&H00E6FF"), "clean": _Look(0.056, 0.060, 0.0035, "&HFFFFFF")}


@dataclass(frozen=True)
class _Font:
    family: str
    file: str  # "" when nothing suitable is installed; widths are then estimated

    def width(self, text: str, size: float) -> float:
        if not self.file:
            return sum(1.0 if _UNSPACED.match(c) else 0.7 for c in text) * size
        return _load(self.file).getlength(text) * size / _REFERENCE

    def ass_size(self, size: float) -> float:
        """ASS sizes mean the height the font reserves for a line; this converts from a normal letter size."""
        return size * (_line_height(self.file) if self.file else 1.2)


@lru_cache
def _load(file: str) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(file, _REFERENCE)


@lru_cache
def _line_height(file: str) -> float:
    """Line height per unit of letter size, from the same font tables the subtitle renderer uses."""
    with open(file, "rb") as font:

        def numbers(offset: int, layout: str) -> tuple[int, ...]:
            font.seek(offset)
            return struct.unpack(layout, font.read(struct.calcsize(layout)))

        start = numbers(12, ">I")[0] if numbers(0, ">4s")[0] == b"ttcf" else 0
        count = numbers(start + 4, ">H")[0]
        records = (numbers(start + 12 + 16 * i, ">4s4xI4x") for i in range(count))
        tables = {tag: offset for tag, offset in records}
        ascent, descent = numbers(tables[b"OS/2"] + 74, ">HH")
        return (ascent + descent) / numbers(tables[b"head"] + 18, ">H")[0]


@lru_cache(4096)
def _font_for(text: str, japanese: bool) -> _Font:
    fonts = next((fonts for characters, fonts in _SCRIPTS if re.search(f"[{characters}]", text)), _LATIN)
    if japanese and re.search(f"[{_HAN}]", text):  # the same characters look different in a Chinese font
        fonts = _JAPANESE_FONTS
    installed = ((family, str(path)) for family, path in fonts if path.is_file())
    return _Font(*next(installed, (fonts[0][0], "")))


def _clean(text: str) -> str:
    """One line, without control characters and emoji (the subtitle renderer cannot draw colour emoji)."""

    def drop(c: str) -> bool:
        control = unicodedata.category(c)[0] == "C" and c not in "\u200c\u200d"
        return control or 0x1F000 <= ord(c) < 0x20000 or c == "\ufe0f"

    return " ".join("".join(" " if c.isspace() else "" if drop(c) else c for c in text).split())


def _escape(text: str) -> str:
    """Make text inert. ASS cannot escape a backslash, so an invisible joiner keeps it from starting a command."""
    return text.replace("\\", "\\\u2060").replace("{", "\\{").replace("}", "\\}")


def _join(parts: Sequence[str]) -> list[str]:
    """The parts, each with the space that belongs before it."""
    joined = list(parts[:1])
    for before, part in zip(parts, parts[1:], strict=False):
        unspaced = _UNSPACED.match(before[-1]) and _UNSPACED.match(part[0])
        joined.append(part if unspaced else " " + part)
    return joined


def _tidy(words: Sequence[Word]) -> list[Word]:
    """Clean text, times in order, and long unspaced runs (a whole Japanese sentence as one word) cut up."""
    tidy: list[Word] = []
    clock = 0.0
    for word in sorted(words, key=lambda w: w.start):
        text = _clean(word.text)
        if not text:
            continue
        start = max(clock, word.start)
        end = max(start + 0.05, word.end)
        step = (end - start) / len(text)
        unspaced = _UNSPACED.search(text) and " " not in text
        for piece in _wrap(text, lambda t: len(t) <= MAX_UNSPACED) if unspaced else [text]:
            tidy.append(Word(text=piece, start=start, end=start + step * len(piece)))
            start += step * len(piece)
        clock = tidy[-1].start
    return tidy


def _groups(words: list[Word], fits: Callable[[str], bool]) -> list[list[Word]]:
    groups: list[list[Word]] = []
    for word in words:
        group = groups[-1] if groups else []
        texts = [w.text for w in group] + [word.text]
        unspaced = all(_UNSPACED.search(t) for t in texts)
        full = sum(map(len, texts)) > MAX_UNSPACED if unspaced else len(texts) > MAX_WORDS
        if (
            not group
            or full
            or word.start - group[-1].end > MAX_GAP
            or _SENTENCE_END.search(group[-1].text)
            or not fits("".join(_join(texts)))
        ):
            groups.append([word])
        else:
            group.append(word)
    return groups


def _wrap(text: str, fits: Callable[[str], bool]) -> list[str]:
    lines, line = [], ""
    for piece in _WRAP_PIECE.findall(text):
        if line.strip() and not fits((line + piece).strip()):
            lines.append(line.strip())
            line = ""
        line += piece
    return [*lines, line.strip()] if line.strip() else lines


def _stamp(centiseconds: int) -> str:
    seconds, hundredths = divmod(centiseconds, 100)
    return f"{seconds // 3600}:{seconds // 60 % 60:02}:{seconds % 60:02}.{hundredths:02}"


def write_ass(
    words: Sequence[Word],
    out: Path,
    *,
    size: tuple[int, int],
    titles: Sequence[tuple[float, float, str]] = (),
    style: Style = "bold",
) -> None:
    """Write captions (absolute times) and titles (start, end, text) for a film of the given size."""
    width, height = size
    short = min(size)
    look = _LOOKS[style]
    # Phone apps cover the bottom fifth, the right edge and the top of a tall video.
    tall, wide = height > width * 1.2, width > height * 1.2
    room = width * (0.76 if tall else 0.80 if wide else 0.84)
    caption_y = height * (0.68 if tall else 0.86 if wide else 0.82)
    title_y = height * (0.13 if tall else 0.07)

    words = _tidy(words)
    titles = [t for t in sorted((start, end, _clean(text)) for start, end, text in titles) if t[2]]
    japanese = bool(re.search(f"[{_KANA}]", "".join([w.text for w in words] + [t[2] for t in titles])))
    events: list[str] = []

    def add(start: float, end: float, font: _Font, letter: float, y: float, anchor: int, text: str) -> None:
        first, last = round(start * 100), round(end * 100)
        if last > first:
            place = (
                f"{{\\an{anchor}\\pos({width / 2:g},{y:g})\\fn{font.family}\\fs{font.ass_size(letter):.1f}}}"
            )
            events.append(f"Dialogue: 0,{_stamp(first)},{_stamp(last)},Text,,0,0,0,,{place}{text}")

    def fits_at(letter: float) -> Callable[[str], bool]:
        return lambda text: _font_for(text, japanese).width(text, letter) <= room

    normal = look.text_size * short * (0.78 if wide else 1)
    groups = _groups(words, fits_at(normal))
    for number, group in enumerate(groups):
        parts = _join([w.text for w in group])
        font = _font_for("".join(parts), japanese)
        letter = normal * min(1.0, room / font.width("".join(parts), normal))
        limit = groups[number + 1][0].start if number + 1 < len(groups) else float("inf")
        ends = [w.start for w in group[1:]] + [min(group[-1].end + HOLD, limit)]
        for current, (word, end) in enumerate(zip(group, ends, strict=True)):
            shown = "".join(
                f"{{\\c{look.highlight}&}}{_escape(p)}{{\\c&HFFFFFF&}}" if i == current else _escape(p)
                for i, p in enumerate(parts)
            )
            add(word.start, end, font, letter, caption_y, 5, shown)

    for number, (start, end, text) in enumerate(titles):
        if number + 1 < len(titles):
            end = min(end, titles[number + 1][0])
        font = _font_for(text, japanese)
        letter = look.title_size * short
        while len(lines := _wrap(text, fits_at(letter))) > 4 and letter > 0.03 * short:
            letter *= 0.9
        letter *= min(1.0, room / max(font.width(line, letter) for line in lines))
        add(start, end, font, letter, title_y, 8, "\\N".join(map(_escape, lines)))

    outline = look.outline * short
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, \
Alignment, Encoding
Style: Text,Arial,60,&H00FFFFFF,&H00101010,&H80000000,-1,1,{outline:.1f},{outline / 3:.1f},5,-1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    with ff.atomic(out) as tmp:
        tmp.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
