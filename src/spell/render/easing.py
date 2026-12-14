"""Easing resolution: from the fraction of TIME to the fraction of PROGRESS.

CSS, Lottie and After Effects share one cubic Bezier, ends fixed at `(0, 0)` and
`(1, 1)`: CSS `cubic-bezier(x1, y1, x2, y2)`, whose keywords are `ease`
(0.25, 0.1, 0.25, 1), `ease-in` (0.42, 0, 1, 1), `ease-out` (0, 0, 0.58, 1),
`ease-in-out` (0.42, 0, 0.58, 1).

The curve is PARAMETRIC: `(x(s), y(s))`, while we have `x` (time fraction) and want
`y`. SOLVE `x(s) = x` for `s`, then evaluate `y(s)`; using the time fraction as the
parameter gives a plausible but wrong curve, except where the two coincide.
"""

import math

from spell.scene.anim import Easing

# CSS keywords are Beziers, not special cases: this table reduces them to their four numbers and is
# the ONLY place that knows their names.
_NAMED: dict[str, tuple[float, float, float, float]] = {
    'linear': (0.0, 0.0, 1.0, 1.0),
    'ease': (0.25, 0.1, 0.25, 1.0),
    'ease-in': (0.42, 0.0, 1.0, 1.0),
    'ease-out': (0.0, 0.0, 0.58, 1.0),
    'ease-in-out': (0.42, 0.0, 0.58, 1.0),
}

# The tolerance bears on the RESIDUAL `x(s) - x`, not on `y`: `x` is what is inverted, and once `s` is
# right to 1e-9, `y(s)` is too. A looser tolerance (1e-2) breaks the exact equalities the Bezier
# imposes (verified by an injected defect).
_TOLERANCE = 1e-9
# Newton converges in 3-4 steps where the derivative does not vanish; bisection halves the interval
# each turn, so 40 turns guarantee 2^-40 ~ 1e-12 even if EVERY step falls back to bisection (edges
# where the derivative collapses, like `ease-out` at `s = 0`).
_MAX_STEPS = 40
# Below this the derivative counts as zero: dividing by it would make Newton diverge instead of
# fall back (edge of curves with `x1 = 0` or `x2 = 1`).
_MIN_DERIVATIVE = 1e-12


def _cubic(p1: float, p2: float, s: float) -> float:
    """Return the Bezier cubic with ends 0 and 1: `3(1-s)^2 s p1 + 3(1-s) s^2 p2 + s^3`.

    One formula for `x` and `y` (they differ only by `(p1, p2)`) so the two cannot diverge.
    """
    return 3.0 * (1.0 - s) ** 2 * s * p1 + 3.0 * (1.0 - s) * s**2 * p2 + s**3


def _derivative_at(p1: float, p2: float, s: float) -> float:
    """Return the derivative at `s`: `3(1-s)^2 p1 + 6(1-s)s (p2-p1) + 3s^2 (1-p2)`."""
    return (
        3.0 * (1.0 - s) ** 2 * p1
        + 6.0 * (1.0 - s) * s * (p2 - p1)
        + 3.0 * s**2 * (1.0 - p2)
    )


def _solve_parameter(x: float, x1: float, x2: float) -> float:
    """Return `s` such that `x(s) = x`: Newton-Raphson with a bisection fallback.

    The derivative vanishes at the edges when `x1 = 0` or `x2 = 1` (e.g. `ease-out`)
    and the step would shoot off. A BRACKET `[low, high]` is therefore kept; when a
    step leaves it (or the derivative collapses) bisection takes over, which always
    converges. Same algorithm as browsers (WebKit `UnitBezier`).
    """
    low, high = 0.0, 1.0
    s = x
    for _ in range(_MAX_STEPS):
        residual = _cubic(x1, x2, s) - x
        if abs(residual) < _TOLERANCE:
            break
        if residual > 0.0:
            high = s
        else:
            low = s
        derivative = _derivative_at(x1, x2, s)
        candidate = s - residual / derivative if abs(derivative) > _MIN_DERIVATIVE else (low + high) / 2
        s = candidate if low < candidate < high else (low + high) / 2
    return s


def _control_points(easing: Easing) -> tuple[float, float, float, float]:
    """Return the four numbers of a curve, names resolved, `x` bounds checked.

    Explicit Beziers are `(x1, y1, x2, y2)`; `y` is free ("back" overshoot).

    Raises:
        ValueError: unknown name, or `x1`/`x2` outside [0, 1] (`x(s)` would stop being
            monotone; raised rather than clamped so a typo cannot silently give
            another curve).
    """
    points = easing if isinstance(easing, tuple) else _NAMED.get(easing)
    if points is None:
        raise ValueError(f"unknown easing curve: {easing!r}")
    if not (0.0 <= points[0] <= 1.0 and 0.0 <= points[2] <= 1.0):
        raise ValueError(f"x1 and x2 must stay within [0, 1]: {points!r}")
    return points


def ease(easing: Easing, x: float) -> float:
    """Return the progress fraction at time fraction `x` in [0, 1] under curve `easing`.

    Ends are returned EXACTLY (`0`, `1`) without the solver: `y(0) = 0` and
    `y(1) = 1` bit for bit. `hold` never gets here: the caller handles it.

    Raises:
        ValueError: see `_control_points`.
    """
    x1, y1, x2, y2 = _control_points(easing)
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return _cubic(y1, y2, _solve_parameter(x, x1, x2))


def _roots(a: float, b: float, c: float) -> list[float]:
    """Return the REAL roots of `a s^2 + b s + c`, empty if none.

    `a = 0` (linear derivative) is handled apart: division by zero is the formula's
    only trap, and aligned control points must not raise.
    """
    if abs(a) < 1e-12:
        return [] if abs(b) < 1e-12 else [-c / b]
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return []
    root = math.sqrt(discriminant)
    return [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]


def ease_range(easing: Easing) -> tuple[float, float]:
    """Return the true (min, max) of the curve on [0, 1].

    A "back" Bezier (`y1` or `y2` outside [0, 1]) OVERSHOOTS its arrival keyframe,
    which is what makes a "pop" or "bounce"; a bound taken from keyframe values
    alone would clip it. Ends are exact and extrema come from the roots of the
    derivative: closed form, not sampling that could miss the peak between steps.

    Raises:
        ValueError: see `_control_points`. `hold` never gets here.
    """
    _, y1, _, y2 = _control_points(easing)
    # y'(s)/3 = A s^2 + B s + C: coefficients of the control cubic `y1`, `y2`, expanded once (see `_cubic`).
    a = 1.0 + 3.0 * (y1 - y2)
    b = 2.0 * (y2 - 2.0 * y1)
    c = y1
    bounds = [0.0, 1.0]
    bounds.extend(
        _cubic(y1, y2, s) for s in _roots(a, b, c) if 0.0 < s < 1.0
    )
    return min(bounds), max(bounds)
