"""ANIMATION: transform, keyframes, tracks, selectors and text animators."""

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


# The thirteen `Transform` fields, and only they, can be animated. A `Literal` so a typo is caught
# rather than silently creating an attribute the composite ignores.
Property = Literal[
    'anchor_x', 'anchor_y', 'scale_x', 'scale_y', 'dx', 'dy', 'rotation',
    'skew_x', 'skew_y', 'rotate_x', 'rotate_y', 'perspective', 'opacity',
]

# Resting value of each property (a default `Transform()`): the "base" of a selector's proportion
# formula. Anchors are absent: a text pivot is the unit's own ink, known only to the rasterizer.
NEUTRAL: dict[str, float] = {
    'scale_x': 1.0, 'scale_y': 1.0,
    'dx': 0.0, 'dy': 0.0, 'rotation': 0.0,
    'skew_x': 0.0, 'skew_y': 0.0, 'rotate_x': 0.0, 'rotate_y': 0.0, 'perspective': 0.0,
    'opacity': 1.0,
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


@dataclass
class Animation:
    """A layer's tracks: one keyframe list per animated property.

    Keyed by property NAME so scale can have three keyframes and opacity two
    independently. An absent or empty track leaves `Layer.transform` in place.
    Outside the keyframe range the nearest value is HELD, never extrapolated.
    """
    tracks: dict[Property, list[Keyframe]] = field(default_factory=dict)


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
    clock. Only the geometry of a `Transform` is animatable (`dx`, `dy`, `scale_x`,
    `scale_y`, `rotation`, the 3D tilt, `opacity`): the pivot is each unit's own ink, known only
    to the rasterizer. The value applies IN PROPORTION to the selector's weight;
    several animators on one title compose independently.
    """
    selector: RangeSelector
    tracks: dict[Property, list[Keyframe]] = field(default_factory=dict)
