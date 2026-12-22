"""STACKED TITLE: centred lines painted like CSS boxes and layers.

A title is a column of lines. Each line carries its letters' paint layers and the
boxes behind it; every letter is an `inline-block` of its own, so there is no
kerning nor ligature between letters.

Units: every length is in EM of the LINE's font size, or a `Len` adding a
fraction of a reference box (CSS `calc(<pct> + <em>)`). Every list is painted in
order, first item at the bottom (the reverse of the CSS `background` and
`box-shadow` lists). Angles and gradients follow CSS.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

if TYPE_CHECKING:
    from .anim import Animation, TextAnimator


@dataclass(frozen=True)
class Len:
    """`em` plus `pct` of the reference box on that axis (1.0 = 100 %)."""
    em: float = 0.0
    pct: float = 0.0


Length = Union[float, Len]
Point = Tuple[Length, Length]
# "#rgb", "#rrggbb", "#rrggbbaa" or (r, g, b[, a]) with r, g, b in 0..255 and a in 0..1.
Color = Union[str, Tuple[float, ...]]


@dataclass(frozen=True)
class Insets:
    """Padding, in em, in CSS order."""
    top: float = 0.0
    right: float = 0.0
    bottom: float = 0.0
    left: float = 0.0


# ── paints ──


@dataclass
class Stop:
    """A colour stop. `at` None is spread evenly, as CSS does; on a conic gradient `at.pct` is a fraction of a turn."""
    color: Color
    at: Optional[Length] = None


@dataclass
class LinearGradient:
    stops: List[Stop]
    angle: float = 180.0
    repeat: bool = False


@dataclass
class RadialGradient:
    """`size` is the radius (circle: the first value) or the two radii; None is CSS `farthest-corner`."""
    stops: List[Stop]
    circle: bool = False
    size: Optional[Point] = None
    center: Point = (Len(pct=0.5), Len(pct=0.5))
    repeat: bool = False


@dataclass
class ConicGradient:
    stops: List[Stop]
    angle: float = 0.0
    center: Point = (Len(pct=0.5), Len(pct=0.5))
    repeat: bool = False


Paint = Union[Color, LinearGradient, RadialGradient, ConicGradient]


@dataclass
class ImageFill:
    """A paint placed like a CSS background image.

    `size` is the tile (None on an axis: the whole area); `position` follows
    `background-position` (a percentage aligns that point of the tile and of the area).
    """
    paint: Paint
    size: Optional[Tuple[Optional[Length], Optional[Length]]] = None
    position: Point = (0.0, 0.0)
    repeat_x: bool = True
    repeat_y: bool = True


Fill = Union[Paint, ImageFill]


# ── filters (CSS `filter` functions, applied in list order) ──


@dataclass
class Blur:
    """`sigma`: standard deviation, the argument of CSS `blur()`."""
    sigma: Length


@dataclass
class DropShadow:
    """CSS `drop-shadow()`: `sigma` is its third length, a standard deviation."""
    x: Length
    y: Length
    sigma: Length
    color: Color


@dataclass
class HueRotate:
    degrees: float


@dataclass
class Saturate:
    amount: float


@dataclass
class Brightness:
    amount: float


Filter = Union[Blur, DropShadow, HueRotate, Saturate, Brightness]


# ── transforms (CSS `transform` functions, written in CSS order, about the box centre) ──


@dataclass
class Translate:
    x: Length = 0.0
    y: Length = 0.0


@dataclass
class Rotate:
    degrees: float


@dataclass
class Scale:
    x: float = 1.0
    y: float = 1.0


@dataclass
class Skew:
    x_degrees: float = 0.0
    y_degrees: float = 0.0


@dataclass
class Perspective:
    distance: Length


@dataclass
class RotateX:
    degrees: float


@dataclass
class RotateY:
    degrees: float


TransformOp = Union[Translate, Rotate, Scale, Skew, Perspective, RotateX, RotateY]


# ── glyph layers ──


@dataclass
class TextShadow:
    """CSS `text-shadow`: `blur` is its blur radius (twice the standard deviation)."""
    x: Length
    y: Length
    blur: Length = 0.0
    color: Color = "#000000"


@dataclass
class Outline:
    """A stroke of total `width` centred on the glyph outline; `under_fill` is `paint-order: stroke fill`.

    `round_join` is `stroke-linejoin: round`; the default is mitred.
    """
    width: Length
    color: Color
    under_fill: bool = True
    round_join: bool = False


@dataclass
class GlyphLayer:
    """One painting of a letter.

    Args:
        fills: colours or gradients clipped to the glyph, resolved on EACH letter's box; empty is transparent.
        shadows: of the glyph with its outline, under both.
        clip: polygon on the layer box.
        opacity: of the whole layer of this letter.
        z: below 0, painted under every letter of its stacking context (CSS `z-index: -1`, `-2`). List the
            face first among the layers at 0: a CSS pseudo element paints above it.
        padding: None is the FACE, sized by the line's `letter_padding` and `letter_margin`. Set, the layer
            is an absolute box at the letter's top left corner (CSS `::before`) with this padding.
        offset: moves the layer box from that corner, in em.
    """
    fills: List[Fill] = field(default_factory=list)
    outline: Optional[Outline] = None
    shadows: List[TextShadow] = field(default_factory=list)
    filters: List[Filter] = field(default_factory=list)
    clip: Optional[List[Point]] = None
    transform: List[TransformOp] = field(default_factory=list)
    opacity: float = 1.0
    z: int = 0
    padding: Optional[Insets] = None
    offset: Tuple[float, float] = (0.0, 0.0)


# ── boxes ──


@dataclass
class Border:
    width: Length
    color: Color
    dashed: bool = False


@dataclass
class BoxShadow:
    """CSS `box-shadow`: `blur` is its blur radius."""
    x: Length = 0.0
    y: Length = 0.0
    blur: Length = 0.0
    spread: Length = 0.0
    color: Color = "#000000"
    inset: bool = False


@dataclass
class BoxLayer:
    """An absolutely positioned box behind a line.

    Args:
        top, right, bottom, left, width, height: CSS absolute positioning against the line box (padding
            included), or the parent box for a child. None is `auto`. Defaults fill the reference box.
        fills: background layers, bottom first; positioned on the padding box, painted to the border box.
        border: one `Border` for the four sides, or (top, right, bottom, left) with None for a bare side.
        radius: one corner radius, or (top left, top right, bottom right, bottom left).
        clip: polygon on the border box.
        mask: paints whose ALPHAS intersect (CSS `mask-composite: intersect`).
        backdrop_blur: standard deviation of the blur of what lies behind the box.
        z: below 0, under every letter of its stacking context.
        animation: moves the box alone, on the layer's clock, about the anchor (a fraction of the box).
        children: boxes inside this one, moved, clipped, filtered and faded with it.
    """
    fills: List[Fill] = field(default_factory=list)
    top: Optional[Length] = 0.0
    right: Optional[Length] = 0.0
    bottom: Optional[Length] = 0.0
    left: Optional[Length] = 0.0
    width: Optional[Length] = None
    height: Optional[Length] = None
    border: Union[Border, Tuple[Optional[Border], ...], None] = None
    radius: Union[Length, Tuple[Length, ...]] = 0.0
    shadows: List[BoxShadow] = field(default_factory=list)
    clip: Optional[List[Point]] = None
    mask: List[Paint] = field(default_factory=list)
    filters: List[Filter] = field(default_factory=list)
    transform: List[TransformOp] = field(default_factory=list)
    opacity: float = 1.0
    backdrop_blur: Length = 0.0
    z: int = -1
    animation: Optional["Animation"] = None
    children: List["BoxLayer"] = field(default_factory=list)


# ── lines and title ──


@dataclass
class TitleLine:
    """One centred line, never wrapped.

    Args:
        text: words separated by ONE space.
        layers: glyph layers, bottom first; `last_word_layers` replaces them on the last word.
        alt_layers, alt_last_word_layers: the same layers resolved with the second colour. `color_mix`
            interpolates every number and colour from the former to these, so they must have the same shape.
        unit_box_color: colour of the rectangle `box_opacity` fades in behind a unit.
        unit_box_radius: corner radius of that rectangle, in em of the line; bounded as in CSS.
        unit_box_overhang: em the rectangle reaches past the unit on the left and on the right; the text
            does not move.
        size: font size, in em of the title's.
        line_height: multiple of the line's font size.
        letter_spacing: em added after every character.
        padding: of the line box, in em.
        margin_top: em above the line box, may be negative.
        letter_padding, letter_margin: of each letter's face box, in em.
        boxes: behind the text.
        transform: moves the line with its boxes.
        filters: applied to the text of the line as one group, not to its boxes.
    """
    text: str
    font_id: str
    layers: List[GlyphLayer]
    last_word_layers: Optional[List[GlyphLayer]] = None
    alt_layers: Optional[List[GlyphLayer]] = None
    alt_last_word_layers: Optional[List[GlyphLayer]] = None
    unit_box_color: Optional[Color] = None
    unit_box_radius: float = 0.0
    unit_box_overhang: float = 0.0
    size: float = 1.0
    line_height: float = 1.12
    letter_spacing: float = 0.0
    padding: Insets = Insets()
    margin_top: float = 0.0
    letter_padding: Insets = Insets()
    letter_margin: Insets = Insets()
    boxes: List[BoxLayer] = field(default_factory=list)
    transform: List[TransformOp] = field(default_factory=list)
    filters: List[Filter] = field(default_factory=list)


@dataclass
class StackedTitleContent:
    """A column of lines, centred in the layer's box; the box never wraps nor shrinks them.

    Args:
        font_size: size of 1 em of the title, in percent of the scene height, like `TitleContent`.
        animators: move letters, words or lines as CSS boxes (`box` is implied). Their indices run over
            the lines joined by newlines, so a `line` unit is a whole line with its boxes.
    """
    lines: List[TitleLine]
    font_size: float
    animators: List["TextAnimator"] = field(default_factory=list)
