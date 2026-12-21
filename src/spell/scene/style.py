"""STYLING vocabulary: fills, strokes, shadows, glows, background, caret.

How a shape is painted, independent of what it draws. These classes are leaves:
they depend on no other part of the model (the quoted names in `Caret` are
forward references for type checkers only).
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Optional, Union

from .anim import Transform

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
    # `conic` sweeps the stops around the box centre, starting at `angle` (same convention as
    # `linear`: 0 points to +x, clockwise). `repeat` tiles the gradient over the span of its
    # stops, like CSS `repeating-*-gradient`, instead of clamping the ends.
    kind: Literal['linear','radial','conic'] = 'linear'
    opacity: float = 1.0
    repeat: bool = False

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
    # Second colour of a title: the end of `color_mix` and the fill of the `box_opacity` rectangle.
    alt_fill: Optional[Fill] = None


@dataclass
class Vertex:
    """One corner of a background polygon, as CSS `polygon()` writes it.

    A percentage resolves against the shape's own box on ITS axis (`x_pct` against the
    width, `y_pct` against the height); an em resolves against the font size on both axes.
    The two add up, like `calc(100% - .3em)`.
    """
    x_pct: float = 0.0
    x_em: float = 0.0
    y_pct: float = 0.0
    y_em: float = 0.0


@dataclass
class Background:
    """The box painted behind text.

    `mode` sets what it is sized to:
      'box'   the layer's whole box, edge to edge (the only mode painting for empty text);
      'block' the ink of the WHOLE text block plus padding;
      'line'  one shape PER LINE plus padding;
      'word'  one shape for the LAST word only plus padding (word-by-word subtitles).

    `radius`, `pad_x`, `pad_y` are in EM of the font size, so the background scales with the font.
    A negative `pad_x` or `pad_y` SHRINKS the background under the ink instead of growing it.

    `shape` replaces the rounded rectangle by a polygon resolved against each shape's own
    rect (`radius` is then unused). `transform` is applied to every shape about its anchor,
    a fraction of that rect (0.5 = centre). Its geometry, filters, clips and opacity count;
    `color_mix` and `box_opacity` (text units) do not. Opacity fades the shape with its
    effects as one group; when nothing filters or clips, the shapes of all lines form that
    group together.

    `animation` is the background's OWN clock, on the layer's time (0 = layer start). The
    background is an object apart from the text, so it must move alone (a ribbon slides in
    while the words stay put). `Layer.animation` cannot: it moves the whole layer, text
    included. Each track overrides the same property of the static `transform`, anchor and
    opacity included.
    """
    style: Style
    radius: float = 0.2
    pad_x: float = 0.4
    pad_y: float = 0.06
    mode: Literal['box', 'block', 'line', 'word'] = 'box'
    shape: Optional[list[Vertex]] = None
    transform: Optional[Transform] = None
    animation: Optional["Animation"] = None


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
