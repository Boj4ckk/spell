"""Render grid: the instants at which a keyframe must land.

An effect or title animation emits ONE keyframe per rendered frame. The engine
samples frame `k` at `t = k / fps` and keeps a layer active on `start <= t < end`;
this predicate is reproduced exactly, otherwise a keyframe would fall between two
render instants and the interpolator would have to work (exact parity lost).
"""

import math


def grille(start: float, end: float, fps: float) -> list[tuple[int, float]]:
    """Return `(k, relative_time)` for each frame where a layer `[start, end)` is active.

    Args:
        start, end: scene seconds.
        fps: frames per second.

    `relative_time` (seconds, relative to the layer's `start`) goes in `Keyframe.time`.
    It is `k / fps - start`, NOT `(k - k0) / fps`: only the former matches the
    engine's local clock (`t - layer.start`) bit for bit; a 1e-15 drift makes it
    interpolate between keyframes.

    Raises:
        ValueError: `fps <= 0` or `end <= start`.
    """
    if fps <= 0:
        raise ValueError(f"fps doit être > 0 (images par seconde), reçu {fps!r}")
    if end <= start:
        raise ValueError(f"end ({end}) doit dépasser start ({start}), en secondes")
    k0 = max(0, math.floor(start * fps) - 1)
    k1 = math.floor(end * fps) + 1
    return [(k, k / fps - start) for k in range(k0, k1 + 1) if start <= k / fps < end]
