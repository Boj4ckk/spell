from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import skia

if TYPE_CHECKING:  # annotation only: the model has no runtime dependency on the rest of the package
    from spell.text.fonts import Font


WordBreak = Literal['normal', 'break_word']

@dataclass
class Run:
    font: "Font"
    text:str
    source: int = 0  # index of the run's first character in the original text
    dx: float = 0.0
    width: float = 0.0
    glyphs: list[int] = field(default_factory=list)
    positions: list[float]= field(default_factory=list)
    clusters: list[int] = field(default_factory=list)
    # VERTICAL offset per glyph, in canvas pixels (downward): the GPOS `y_offset`, which stacks
    # accents (`mark`, `mkmk`); without it two diacritics would overlap.
    offsets_y: list[float] = field(default_factory=list)
    # Extra advance after every character, in EM of the font size (CSS `letter-spacing`); read by `shape`.
    letter_spacing: float = 0.0


@dataclass
class Line:
    runs: list[Run]
    x: float  # horizontal position of the line
    baseline: float  # vertical position of the baseline in the text layout
    width: float  # sum of the widths of the runs that compose the line
    # INK box of the line, relative to (x, baseline): where pixels actually land, as opposed to
    # `width`, the sum of advances.
    ink: skia.Rect = field(default_factory=skia.Rect.MakeEmpty)


@dataclass
class TextLayout:
    lines: list[Line]
    ink: skia.Rect
    height: float
