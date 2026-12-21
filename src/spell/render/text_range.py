"""Range-selector weights: WHICH PORTION of the text an animator acts on.

An animator is the PRODUCT of animated properties and a range selector (as in
After Effects, Lottie, Skottie). Staggered starts are the animation of the
selector's `offset`, whose window sweeps the text: no `stagger`, `typewriter` or
preset here. The animated value applies IN PROPORTION to the weight `w` in [0, 1]
a unit gets,

    value = base + (animated_value - base) * w,

so edges are soft and w = 0.5 is half the effect. Draws nothing and knows neither
Skia nor layout; each unit's pivot (its OWN ink) lives in the rasterizer.
"""

import math
import re
from bisect import bisect_right
from collections.abc import Container

from spell.render.animation import _value_at
from spell.scene import (
    Keyframe,
    RangeSelector,
    TextAnimator,
    Transform,
)
from spell.scene.anim import CLIP_NEUTRAL, NEUTRAL


def _line_spans(text: str) -> list[tuple[int, int]]:
    """Return HARD line spans: a newline opens one; soft wrapping does not exist here.

    The box width is unknown, so a `line` unit is a typed line, not a laid-out one.
    """
    spans, at = [], 0
    for paragraph in text.split("\n"):
        spans.append((at, at + len(paragraph)))
        at += len(paragraph) + 1  # +1 for the consumed newline
    return spans


# Selector units as CHARACTER INDEX spans, the key linking a unit to glyphs (`Run.clusters` gives each
# glyph's source index). A dict of small functions, not an `if/elif` cascade: each unit is checkable alone.
_UNITS = {
    "char": lambda text: [(i, i + 1) for i in range(len(text))],
    "char_no_space": lambda text: [
        (i, i + 1) for i, c in enumerate(text) if not c.isspace()
    ],
    "word": lambda text: [(m.start(), m.end()) for m in re.finditer(r"\S+", text)],
    "line": _line_spans,
}


def spans(text: str, unit: str) -> list[tuple[int, int]]:
    """Return the character spans of each selector unit.

    "ONE TWO THREE" gives 13 units for `char`, 11 for `char_no_space`, 3 for `word`
    and 1 for `line`: granularity is all that separates a word-by-word pop from a
    letter-by-letter one.
    """
    return _UNITS[unit](text)


# ── weight profile across the window ──


def _part(v: float, span: float) -> float:
    """Return the fraction of `v` in an interval of width `span`, clamped to [0, 1].

    A zero-width interval has no ramp: returning 0 avoids a division by zero in both ramps.
    """
    return 0.0 if span <= 0 else max(0.0, min(1.0, v / span))


def _square(x: float, f0: float, f1: float) -> float:
    return 1.0 if f0 <= x <= f1 else 0.0


def _ramp_up(x: float, f0: float, f1: float) -> float:
    return _part(x - f0, f1 - f0)


def _ramp_down(x: float, f0: float, f1: float) -> float:
    return _part(f1 - x, f1 - f0)


def _triangle(x: float, f0: float, f1: float) -> float:
    """Return a peak at the window's middle where the two ramps meet."""
    mid = (f0 + f1) / 2
    return _part(x - f0, mid - f0) if x < mid else _part(f1 - x, f1 - mid)


# Profile chosen by name: a table, as `_UNITS`. `square` alone would suffice for a typewriter; the
# ramps give soft edges where `square` would snap.
_SHAPES = {
    "square": _square,
    "ramp_up": _ramp_up,
    "ramp_down": _ramp_down,
    "triangle": _triangle,
}


def _center(index: int, count: int) -> float:
    """Return the centre of unit `index` of `count`, in [0, 1]: `(i + 0.5) / N`.

    The CENTRE, not the raw index: the window never sticks to the bounds and
    `start = 0, end = 0.5` keeps EXACTLY half the units whatever their parity.
    """
    return (index + 0.5) / count


def weights(
    count: int, start: float, end: float, offset: float, shape: str
) -> list[float]:
    """Return the weight of EACH unit under a window, in [0, 1].

    `offset` SHIFTS the window (a unit with centre `c` is evaluated at `c - offset`):
    animating it alone gives the staggered start. A reversed window is flipped (as
    Lottie); bounds outside [0, 1] clamp, so an open window covers the whole text.
    """
    f0, f1 = (start, end) if start <= end else (end, start)
    profile = _SHAPES[shape]
    return [profile(_center(i, count) - offset, f0, f1) for i in range(count)]


# ── selector and animator at an instant ──


def _track(track: list[Keyframe] | None, t: float, default: float) -> float:
    """Return a selector track's value at `t` (relative to the layer), or `default` if None.

    Same interpolator as `Animation` tracks.
    """
    return _value_at(track, t) if track else default


def selector_at(selector: RangeSelector, t: float) -> tuple[float, float, float]:
    """Return `(start, end, offset)` of the selector at `t` (seconds, relative to the layer)."""
    return (
        _track(selector.start, t, 0.0),
        _track(selector.end, t, 1.0),
        _track(selector.offset, t, 0.0),
    )


def unit_weights(
    text: str, animator: TextAnimator, t: float
) -> list[tuple[tuple[int, int], float]]:
    """Return `(span, weight)` for each unit of the animator at `t`.

    The selector's complete answer: which characters each unit covers and how much.
    The rasterizer adds the pivot (ink, geometry) itself.
    """
    unit_spans = spans(text, animator.selector.unit)
    start, end, offset = selector_at(animator.selector, t)
    weight_list = weights(len(unit_spans), start, end, offset, animator.selector.shape)
    return list(zip(unit_spans, weight_list))


def animated_values(animator: TextAnimator, t: float) -> dict[str, float]:
    """Return the ANIMATED value of each animator track at `t`."""
    return {
        prop: _value_at(track, t)
        for prop, track in animator.tracks.items()
        if track
    }


def unit_transform(values: dict[str, float], weight: float) -> Transform:
    """Return one unit's `Transform`: each animated property reduced by its weight.

    The model's central formula lives only here:

        value = base + (animated_value - base) * weight

    with `base` the property's REST value (`NEUTRAL`). Weight 0 gives the rest
    `Transform`, 1 the full animated value, 0.5 half way (so it is never a boolean).
    Anchors are taken as given (the rasterizer reads them for box pivots only). A clip
    starts from the unit's whole box, and weight 0 leaves the unit unclipped.
    """
    tf = Transform()
    for prop, animated in values.items():
        base = NEUTRAL.get(prop)
        if base is not None:
            setattr(tf, prop, base + (animated - base) * weight)
        elif prop in CLIP_NEUTRAL:
            if weight > 0:
                box = CLIP_NEUTRAL[prop]
                setattr(tf, prop, box + (animated - box) * weight)
        elif prop in ("anchor_x", "anchor_y"):
            setattr(tf, prop, animated)
    return tf


# Composition of several animators on one unit, per property as on a layer.
_PRODUCTS = ("scale_x", "scale_y", "opacity", "brightness", "saturate")
_SUMS = ("dx", "dy", "rotation", "skew_x", "skew_y", "rotate_x", "rotate_y", "perspective", "blur", "hue_rotate")
# A negative amount, which an overshooting curve produces, counts as 0: two of them must not turn positive.
_AMOUNTS = ("opacity", "brightness", "saturate")
_SHADOW = ("shadow_x", "shadow_y", "shadow_blur", "shadow_opacity", "shadow_color")


def compose(parts: list[tuple[Transform, Container[str]]]) -> Transform:
    """Return the ONE `Transform` of a unit carried by several animators, in animator order.

    Each part is `(unit transform, names of the anchor tracks its animator sets)`. The most
    opaque shadow is kept whole (the later one on a tie), the last anchor set wins per axis.
    Clips are not composed here: the smallest one wins, which needs the box (`effects.smallest_clip`).
    """
    out = Transform()
    for transform, anchored in parts:
        for name in _SUMS:
            setattr(out, name, getattr(out, name) + getattr(transform, name))
        for name in _PRODUCTS:
            value = getattr(transform, name)
            setattr(out, name, getattr(out, name) * (max(0.0, value) if name in _AMOUNTS else value))
        for name in ("anchor_x", "anchor_y"):
            if name in anchored:
                setattr(out, name, getattr(transform, name))
        out.color_mix = max(out.color_mix, transform.color_mix)
        out.box_opacity = max(out.box_opacity, transform.box_opacity)
        if transform.shadow_opacity > 0 and transform.shadow_opacity >= out.shadow_opacity:
            for name in _SHADOW:
                setattr(out, name, getattr(transform, name))
    return out


# ── the boundary where a caret sits ──


def caret_unit(text: str, unit: str, position: float) -> int:
    """Return the NUMBER of units crossed at fraction `position`, in [0, N].

    Counts by CENTRES like `_center`, so the caret lands on the first hidden unit of
    a typewriter selector: `k = ceil(position * N - 0.5)`. Another convention would
    drift half a unit, invisibly on short text. Returns 0 for a text with no unit.
    """
    count = len(spans(text, unit))
    if count == 0:
        return 0
    return max(0, min(count, math.ceil(position * count - 0.5)))


def caret_char(text: str, unit: str, index: int) -> int | None:
    """Return the CHARACTER index before which the caret of unit `index` sits.

    Takes the UNIT index, since `caret_unit` already decided the snap. `None` means
    the position AFTER the last unit, which no character designates: the rasterizer
    translates it from the line advance.
    """
    unit_spans = spans(text, unit)
    return unit_spans[index][0] if index < len(unit_spans) else None


def caret_position(caret, t: float) -> float:
    """Return the fraction of text crossed by the caret at `t` (relative to the layer); None track freezes 1.0."""
    return _track(caret.position, t, 1.0)


def glyph_units(
    indices: list[int], span_list: list[tuple[tuple[int, int], float]]
) -> list[int | None]:
    """Return, for each source index in `indices`, the unit containing it, or None.

    Spans are disjoint and increasing, so a bisection on their starts suffices; a
    character outside every unit (`char_no_space`, `word` spaces) stays at rest.
    """
    starts = [span[0] for span, _ in span_list]
    chosen: list[int | None] = []
    for index in indices:
        i = bisect_right(starts, index) - 1
        inside = i >= 0 and index < span_list[i][0][1]
        chosen.append(i if inside else None)
    return chosen
