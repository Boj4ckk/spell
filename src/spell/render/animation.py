"""Per-instant layer interpolation: the bridge between keyframes and the `Transform` the composite paints.

The composite composes, it does not interpolate; this lets interpolation be
verified alone, without building a frame. Rules, as in CSS, Lottie and After Effects:

  - a keyframe is an (instant, value) pair, never a (start, end) pair;
  - outside the range the value is HELD, never extrapolated;
  - a segment's easing is that of its LEFT keyframe;
  - each property animates independently.
"""

import threading
from bisect import bisect_right
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import replace
from typing import Optional

from spell.render.easing import ease
from spell.scene import Keyframe, Layer, Transform
from spell.scene.anim import keyframe_edits

# Tracks whose reading is kept; far above what one scene holds.
_MAX_TRACKS = 1024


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


class Track:
    """What the engine reads from one keyframe list, derived once: `keys` sorted by time, their
    `times`, and in `derived` whatever a caller computes from the whole track (bounds, cache key).

    Sorts a COPY: keyframes may arrive in any order and the model must not mutate its input. At
    equal instants the last keyframe given wins (stable `sorted` + `bisect_right`), as with a late
    CSS declaration.
    """

    def __init__(self, source: list[Keyframe]) -> None:
        self.source = source
        self.snapshot = list(source)
        self.edits = keyframe_edits()
        self.keys = sorted(source, key=lambda k: k.time)
        self.times = [k.time for k in self.keys]
        self.derived: dict = {}


_tracks: "OrderedDict[int, Track]" = OrderedDict()
_lock = threading.Lock()
_reading = threading.local()


@contextmanager
def reading():
    """Within, the scene does not change: each track is checked against its list once, not per use."""
    if getattr(_reading, "checked", None) is not None:
        yield
        return
    _reading.checked, _reading.memo = set(), {}
    try:
        yield
    finally:
        _reading.checked = _reading.memo = None


def frame_memo() -> Optional[dict]:
    """Return a dict living as long as the current `reading()`, or None outside one."""
    return getattr(_reading, "memo", None)


def read(track: list[Keyframe]) -> Track:
    """Return the `Track` of a keyframe list, rebuilt when the list or one of its keyframes changed."""
    checked = getattr(_reading, "checked", None)
    found = _tracks.get(id(track))
    if found is not None and found.source is track:
        if checked is not None and id(track) in checked:
            return found
        # Comparing lists is by identity first: unchanged, it costs a pointer per keyframe.
        if found.edits != keyframe_edits() or found.snapshot != track:
            found = None
    else:
        found = None
    if found is None:
        found = Track(track)
        with _lock:
            _tracks[id(track)] = found
            _tracks.move_to_end(id(track))
            while len(_tracks) > _MAX_TRACKS:
                _tracks.popitem(last=False)
    if checked is not None:
        checked.add(id(track))
    return found


def _value_at(track: list[Keyframe], t: float) -> float:
    """Return one property's value at `t` (seconds, relative to the layer)."""
    found = read(track)
    kfs = found.keys
    index = bisect_right(found.times, t) - 1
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
