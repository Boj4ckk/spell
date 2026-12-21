"""Per-instant layer interpolation: the bridge between keyframes and the `Transform` the composite paints.

The composite composes, it does not interpolate; this lets interpolation be
verified alone, without building a frame. Rules, as in CSS, Lottie and After Effects:

  - a keyframe is an (instant, value) pair, never a (start, end) pair;
  - outside the range the value is HELD, never extrapolated;
  - a segment's easing is that of its LEFT keyframe;
  - each property animates independently.
"""

from bisect import bisect_right
from dataclasses import replace

from spell.render.easing import ease
from spell.scene import Keyframe, Layer, Transform


def transform_at(layer: Layer, t: float) -> Transform:
    """Return the layer's `Transform` at scene time `t` (ABSOLUTE seconds).

    Converts to the layer clock (`t - layer.start`) here, so callers keep reasoning
    in scene time. Without animation the frozen `transform` is returned AS IS (same
    object, not a copy) so the composite's identity short-circuit stays bit-exact.
    """
    return apply_tracks(layer.transform, layer.animation, t - layer.start)


def apply_tracks(base: Transform, animation, t: float) -> Transform:
    """Return `base` with each track of `animation` rewriting its property at `t`.

    Args:
        animation: None returns `base` itself (same object), keeping the identity
            short-circuit bit-exact.
        t: seconds, ALREADY relative to the layer; the caller owns the clock.

    Shared by non-layer animations (the caret's blink) so one interpolator serves all.
    """
    if animation is None:
        return base
    out = replace(base)
    for prop, track in animation.tracks.items():
        if track:
            setattr(out, prop, _value_at(track, t))
    if animation.shadow_color is not None:
        out.shadow_color = animation.shadow_color
    return out


def _value_at(track: list[Keyframe], t: float) -> float:
    """Return one property's value at `t` (seconds, relative to the layer).

    Sorts a COPY on every call: keyframes may arrive in any order and the model must
    not mutate its input. At equal instants the last keyframe given wins (stable
    `sorted` + `bisect_right`), as with a late CSS declaration.
    """
    kfs = sorted(track, key=lambda k: k.time)
    index = bisect_right([k.time for k in kfs], t) - 1
    if index < 0:
        return kfs[0].value
    if index == len(kfs) - 1:
        return kfs[-1].value
    return _eased(kfs[index], kfs[index + 1], t)


def _eased(left: Keyframe, right: Keyframe, t: float) -> float:
    """Return the value between two neighbouring keyframes, easing read from the LEFT one.

    `hold` keeps the left value until the right keyframe, then jumps. The caller
    guarantees `right.time > left.time`, so the division is defined.
    """
    if left.easing == 'hold':
        return left.value
    progress = (t - left.time) / (right.time - left.time)
    return left.value + (right.value - left.value) * ease(left.easing, progress)
