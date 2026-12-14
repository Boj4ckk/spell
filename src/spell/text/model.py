from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import skia

if TYPE_CHECKING:  # annotation seule : le modèle reste sans dépendance projet
    from spell.text.fonts import Font


WordBreak = Literal['normal', 'break_word']

@dataclass
class Run:
    font: "Font"
    text:str
    source: int = 0  # index du 1er caractère du run dans le texte d'origine
    dx: float = 0.0
    width: float = 0.0
    glyphs: list[int] = field(default_factory=list)
    positions: list[float]= field(default_factory=list)
    clusters: list[int] = field(default_factory=list)
    # Décalage VERTICAL par glyphe, en pixels de canvas (vers le bas). C'est la
    # part `y_offset` du GPOS : elle empile les accents (`mark`, `mkmk`) les uns
    # sur les autres. Sans elle, deux diacritiques se superposeraient.
    offsets_y: list[float] = field(default_factory=list)


@dataclass
class Line:
    runs: list[Run]
    x: float # horizontal position of the line
    baseline: float # vertical postition of the line in the text layout
    width: float # sum of the width of the runs that compose the line
    # Boîte d'ENCRE de la ligne, relative à (x, baseline) : là où les pixels
    # tombent vraiment, par opposition à `width` qui est la somme des avances.
    ink: skia.Rect = field(default_factory=skia.Rect.MakeEmpty)


@dataclass
class TextLayout:
    lines: list[Line]
    ink: skia.Rect
    height: float
