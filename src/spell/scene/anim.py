"""ANIMATION: transform, keyframes, tracks, selectors and text animators."""

import math
from dataclasses import dataclass, field
from typing import Literal, Optional, Union


@dataclass
class Transform:
    """Geometric state of a layer at the rendered instant.

    Kept apart from `Layer` because the base position (`x`, `y`) belongs to the
    edit while this is animation: a momentary offset that keyframes recompute each
    frame. The anchor is a fraction of the layer BOX (0.5 = centre), not pixels, so
    it follows the layer when it resizes. `dx`/`dy` are in output PIXELS.
    """
    anchor_x: float = 0.5
    anchor_y: float = 0.5
    scale_x:float = 1.0
    scale_y: float = 1.0
    dx: float = 0.0
    dy: float = 0.0
    rotation: float = 0.0
    # Shear in DEGREES (its tangent is applied), like `rotation`. `skew_x` shifts x
    # along y (CSS `skewX`), `skew_y` shifts y along x (CSS `skewY`).
    skew_x: float = 0.0
    skew_y: float = 0.0
    # 3D tilt in DEGREES, like CSS `rotateX`/`rotateY`, about the anchor: `rotate_x` tips the
    # top away from the viewer, `rotate_y` turns the right side toward them.
    rotate_x: float = 0.0
    rotate_y: float = 0.0
    # Distance in PIXELS from the viewer to the layer plane, like CSS `perspective()`: the
    # smaller, the stronger the foreshortening. 0 means NO perspective (orthographic), not
    # a camera on the layer.
    perspective: float = 0.0
    opacity: float = 1.0
    # CSS `filter`, applied in this order: blur, hue-rotate, saturate, brightness, drop-shadow. `blur` and
    # `shadow_blur` are gaussian standard deviations, as in `blur()` and the third length of `drop-shadow()`.
    # Every length is in PIXELS, like `dx`/`dy`; `hue_rotate` in degrees.
    blur: float = 0.0
    brightness: float = 1.0
    saturate: float = 1.0
    hue_rotate: float = 0.0
    shadow_x: float = 0.0
    shadow_y: float = 0.0
    shadow_blur: float = 0.0
    # 0 means no shadow.
    shadow_opacity: float = 0.0
    shadow_color: str = "#000000"
    # CSS `clip-path` on the element box, after the filters and before the transform; None = not clipped.
    # `clip_circle`: radius of `circle()` at 50% 50%, as the fraction its percentage stands for.
    clip_circle: Optional[float] = None
    # The four corners of a `polygon()` (top-left, top-right, bottom-right, bottom-left), in fractions of
    # the box, outside [0, 1] allowed. A None among set ones is that corner of the box.
    clip_x0: Optional[float] = None
    clip_y0: Optional[float] = None
    clip_x1: Optional[float] = None
    clip_y1: Optional[float] = None
    clip_x2: Optional[float] = None
    clip_y2: Optional[float] = None
    clip_x3: Optional[float] = None
    clip_y3: Optional[float] = None
    # TEXT UNITS only: `color_mix` goes from the style's `fill` (0) to its `alt_fill` (1); `box_opacity`
    # fades in a rectangle of `alt_fill` behind the unit.
    color_mix: float = 0.0
    box_opacity: float = 0.0


# The animatable `Transform` fields (`shadow_color` is not one). A `Literal` so a typo is caught
# rather than silently creating an attribute the composite ignores.
Property = Literal[
    'anchor_x', 'anchor_y', 'scale_x', 'scale_y', 'dx', 'dy', 'rotation',
    'skew_x', 'skew_y', 'rotate_x', 'rotate_y', 'perspective', 'opacity',
    'blur', 'brightness', 'saturate', 'hue_rotate',
    'shadow_x', 'shadow_y', 'shadow_blur', 'shadow_opacity',
    'clip_circle', 'clip_x0', 'clip_y0', 'clip_x1', 'clip_y1', 'clip_x2', 'clip_y2', 'clip_x3', 'clip_y3',
    'color_mix', 'box_opacity',
]

# Resting value of each property (a default `Transform()`): the "base" of a selector's proportion
# formula. Anchors are absent: a text pivot is the unit's own ink, known only to the rasterizer.
NEUTRAL: dict[str, float] = {
    'scale_x': 1.0, 'scale_y': 1.0,
    'dx': 0.0, 'dy': 0.0, 'rotation': 0.0,
    'skew_x': 0.0, 'skew_y': 0.0, 'rotate_x': 0.0, 'rotate_y': 0.0, 'perspective': 0.0,
    'opacity': 1.0,
    'blur': 0.0, 'brightness': 1.0, 'saturate': 1.0, 'hue_rotate': 0.0,
    'shadow_x': 0.0, 'shadow_y': 0.0, 'shadow_blur': 0.0, 'shadow_opacity': 0.0,
    'color_mix': 0.0, 'box_opacity': 0.0,
}

# The clip that cuts exactly the box: where a partly weighted selector starts from. No clip at
# all (None) differs: it lets effects overflow the box.
CLIP_NEUTRAL: dict[str, float] = {
    'clip_circle': math.sqrt(0.5),
    'clip_x0': 0.0, 'clip_y0': 0.0, 'clip_x1': 1.0, 'clip_y1': 0.0,
    'clip_x2': 1.0, 'clip_y2': 1.0, 'clip_x3': 0.0, 'clip_y3': 1.0,
}

# The properties a text title needs to compose each unit as a whole element.
ELEMENT_PROPERTIES = frozenset(CLIP_NEUTRAL) | {
    'blur', 'brightness', 'saturate', 'hue_rotate',
    'shadow_x', 'shadow_y', 'shadow_blur', 'shadow_opacity', 'color_mix', 'box_opacity',
}

# Segment easing, CSS style: a keyword or an explicit cubic Bezier `(x1, y1, x2, y2)` in
# `cubic-bezier()` order. `linear` interpolates, `hold` jumps at the end; the others are CSS's named
# curves. `x1` and `x2` must stay in [0, 1] (else not a function of time); `y1` and `y2` may leave
# it, which gives "back" overshoot.
Easing = Union[
    Literal['linear', 'hold', 'ease', 'ease-in', 'ease-out', 'ease-in-out'],
    tuple[float, float, float, float],
]


@dataclass
class Keyframe:
    """A (time, value) pair on ONE property: the atom of animation.

    `easing` governs the segment that STARTS at this keyframe (as in CSS and
    Lottie), so one keyframe ends the left segment and starts the right one.
    `time` is in seconds RELATIVE to the layer's `start`. See `Layer.animation`.
    """
    time: float
    value: float
    easing: Easing = 'linear'

    def __setattr__(self, name, value):
        # What was derived from a track is read once: editing a built keyframe must expire it.
        if name in self.__dict__:
            global _edits
            _edits += 1
        super().__setattr__(name, value)


_edits = 0


def keyframe_edits() -> int:
    """Return how many times a keyframe already built has been modified."""
    return _edits


@dataclass
class Animation:
    """A layer's tracks: one keyframe list per animated property.

    Keyed by property NAME so scale can have three keyframes and opacity two
    independently. An absent or empty track leaves `Layer.transform` in place.
    Outside the keyframe range the nearest value is HELD, never extrapolated.
    """
    tracks: dict[Property, list[Keyframe]] = field(default_factory=dict)
    # Colour of the drop shadow the tracks animate, "#rrggbb"; None keeps the base transform's.
    shadow_color: Optional[str] = None


# Range-selector units, as in Lottie and Skottie.
#   'char'          one code point = one unit (spaces count)
#   'char_no_space' same, spaces excluded: "ONE TWO THREE" has 11, not 13
#   'word'          one word = one unit; spaces belong to none
#   'line'          one HARD line (`\n`) = one unit
RangeUnit = Literal['char', 'char_no_space', 'word', 'line']

# Weight profile across the [start, end] window, as Lottie's `shape`: `square` has a hard edge,
# the others soften it (what a weight in [0, 1] buys).
RangeShape = Literal['square', 'ramp_up', 'ramp_down', 'triangle']


@dataclass
class RangeSelector:
    """WHICH PORTION of the text an animator acts on.

    An animator is the product of animated properties and this selector. Staggered
    starts are not a feature: they are the animation of `offset`, which shifts the
    window along the text. `start`, `end` and `offset` are KEYFRAME TRACKS like any
    other property; `None` freezes the default (`end = 1` covers the whole text).
    """
    unit: RangeUnit = 'char'
    shape: RangeShape = 'square'
    start: Optional[list[Keyframe]] = None   # None → 0.0
    end: Optional[list[Keyframe]] = None     # None → 1.0
    offset: Optional[list[Keyframe]] = None  # None → 0.0


@dataclass
class TextAnimator:
    """Animated properties times a range selector: the text animator.

    Tracks are keyed by `Property` like `Animation`, using the same keyframes and
    clock. The value applies IN PROPORTION to the selector's weight (anchors excepted).

    Several animators with `box='box'` on the same unit level ('char' and 'char_no_space' are
    one) animate ONE element and are composed per property: `scale_*`, `opacity`, `brightness`
    and `saturate` multiply; offsets, angles, `perspective`, `blur` and `hue_rotate` add; the
    most opaque shadow is kept whole (the later on a tie); the smallest clip wins; the last
    anchor set wins; `color_mix` and `box_opacity` take the largest. Then ONE transform, ONE
    filter, ONE clip. Otherwise (other levels, or `box='ink'`) they stack: transforms in
    animator order, filters chained, clips intersected.
    """
    selector: RangeSelector
    tracks: dict[Property, list[Keyframe]] = field(default_factory=dict)
    # Seconds, signed: unit i reads the tracks (not the selector) at `t - i * stagger`, i counting every
    # unit of the selector.
    stagger: float = 0.0
    # What pivot and clip refer to. 'ink': the unit's own ink, pivot at its centre (anchor tracks are
    # ignored). 'box': its CSS `inline-block` box (advance width x line height), pivot at
    # `anchor_x`/`anchor_y` of it. With a `char` or `char_no_space` unit, 'box' also makes every letter
    # of the title its own box: no kerning nor ligature between letters, for layout and wrapping too.
    box: Literal['ink', 'box'] = 'ink'
    shadow_color: Optional[str] = None
