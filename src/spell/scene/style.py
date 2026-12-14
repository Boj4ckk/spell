"""STYLING vocabulary: fills, strokes, shadows, glows, background, caret.

How a shape is painted, independent of what it draws. These classes are leaves:
they depend on no other part of the model (the quoted names in `Caret` are
forward references for type checkers only).
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Optional, Union

if TYPE_CHECKING:
    from .anim import Animation, Keyframe, RangeUnit


@dataclass
class SolidFill:
    color: str
    opacity: float=1.0


@dataclass
class GradientFill:
    stops: list[tuple[float, str]]
    angle: float = 90.0
    kind: Literal['linear','radial'] = 'linear'
    opacity: float = 1.0

Fill = Union[SolidFill, GradientFill]

@dataclass
class Glow:
    blur: float
    fill: Fill
    spread: float = 0.0
    kind: Literal['outer','inner'] = 'outer'

@dataclass 
class Stroke:
    width: float
    fill: Fill

@dataclass
class Shadow:
    dx: float
    dy: float
    blur: float
    fill: Fill

@dataclass
class Style:
    """How a shape is dressed, independent of what it draws.

    One effect set serves both a title and its background box. Lists are stacks,
    painted in order.
    """
    fill: Fill
    strokes: list[Stroke] = field(default_factory=list)
    shadows: list[Shadow] = field(default_factory=list)
    glows: list[Glow] = field(default_factory=list)


@dataclass
class Background:
    """The box painted behind text.

    `mode` sets what it is sized to:
      'box'   the layer's whole box, edge to edge (the only mode painting for empty text);
      'block' the ink of the WHOLE text block plus padding;
      'line'  one shape PER LINE plus padding;
      'word'  one shape for the LAST word only plus padding (word-by-word subtitles).

    `radius`, `pad_x`, `pad_y` are in EM of the font size, so the background scales with the font.
    """
    style: Style
    radius: float = 0.2
    pad_x: float = 0.4
    pad_y: float = 0.06
    mode: Literal['box', 'block', 'line', 'word'] = 'box'


@dataclass
class Caret:
    """The stroke drawn at a text boundary, nothing more.

    Blinking is ANIMATION, not a caret field. `position` is the fraction of text
    already passed, in [0, 1], a KEYFRAME TRACK like `RangeSelector.start`; `None`
    freezes 1.0 (caret at the end). It SNAPS to unit boundaries (`unit`).

    `animation` carries the caret's OWN `Transform` clock because `Transform.opacity`
    belongs to the whole layer and would blink the title too: a 2 Hz blink is `hold`
    keyframes at 0 and 1. All eight properties apply, about the caret's centre.

    `width`, `height` are in EM of the font: `height = 1.0` is a stroke one em above
    the baseline, `width = 0.6` the block of terminals.
    """
    style: Style
    width: float = 0.08
    height: float = 1.0
    unit: "RangeUnit" = 'char'
    position: Optional[list["Keyframe"]] = None  # None → 1.0
    animation: Optional["Animation"] = None
