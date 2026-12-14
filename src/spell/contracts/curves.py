"""Courbes d'easing et bruit déterministe — la math PARTAGÉE avec le front et ffmpeg.

Extrait de `services/edition/effects_builder.py` de HiLite : seuls les symboles
PURS sont repris (aucun ne construit de filtergraph ffmpeg).

Correspondance des noms. Les symboles à préfixe `_` étaient importés par
d'autres modules ; ils perdent leur underscore ici :

    _noise_py            -> noise
    _edge_envelope_py    -> edge_envelope
    _CURVE_SMOOTH        -> CURVE_SMOOTH
    _DEF                 -> DEFAULTS
    _PUNCH_IN_DEFAULT    -> PUNCH_IN_DEFAULT
    _PUNCH_OUT_DEFAULT   -> PUNCH_OUT_DEFAULT

Inchangés : `cubic_bezier_y`, `zoom_punch_ramp`. `eval_title_effect_transform`
et `title_effect_max_extents` sont repris aussi, parce que `frame_state`
(voir `title_anim`) ne peut pas s'en passer ; ils sont purs.
"""

import math
from typing import Dict

# Mirror of EFFECT_DEFAULTS in frontend-react/src/utils/videoEffects.ts.
#   zoom : extra scale at intensity 1   amp : shake amplitude (fraction of box)
#   freq : default oscillation Hz (overridable per effect)
DEFAULTS: Dict[str, Dict[str, float]] = {
    "zoomPunch": {"zoom": 0.6, "amp": 0.0, "freq": 0.0},
    "zoomIn": {"zoom": 0.5, "amp": 0.0, "freq": 0.0},
    "zoomOut": {"zoom": 0.5, "amp": 0.0, "freq": 0.0},
    "shake": {"zoom": 0.0, "amp": 0.06, "freq": 9.0},
    "shakeZoom": {"zoom": 0.45, "amp": 0.05, "freq": 10.0},
    "pulse": {"zoom": 0.18, "amp": 0.0, "freq": 2.0},
}


# Default easing curves, mirror of utils/videoEffects.ts (E1). `curve` on a
# zoomIn/zoomOut overrides CURVE_SMOOTH; `curve_in`/`curve_out` override the
# punch ramps (with legacy `curve` as fallback for the rise).
CURVE_SMOOTH = [0.42, 0.0, 0.58, 1.0]
PUNCH_IN_DEFAULT = [0.16, 1.0, 0.3, 1.0]
PUNCH_OUT_DEFAULT = [0.42, 0.0, 0.58, 1.0]


def zoom_punch_ramp(d: float) -> float:
    """Rise/descent ramp length (s) for the « Zoom dézoom » — mirror of
    zoomPunchRamp() in utils/videoEffects.ts: bounded so a long block keeps
    punchy ramps (the PLATEAU stretches instead), and ≤ d/2 so the two ramps
    never overlap."""
    return min(0.9, max(0.15, d * 0.35), d / 2)


def cubic_bezier_y(x1: float, y1: float, x2: float, y2: float, x: float) -> float:
    """CSS cubic-bezier(x1,y1,x2,y2) timing function y(x) — exact mirror of
    cubicBezierY() in utils/videoEffects.ts (Newton + bisection fallback)."""
    # Endpoints are exact; only the open interval (0, 1) needs solving. A
    # single boundary guard (instead of two separate `x <= 0` / `x >= 1`
    # early returns) keeps the analyzer from reading the second comparison as
    # dead — same clamp, byte-for-byte.
    if not 0.0 < x < 1.0:
        return 1.0 if x >= 1.0 else 0.0
    cx = 3 * x1
    bx = 3 * (x2 - x1) - cx
    ax = 1 - cx - bx
    cy = 3 * y1
    by = 3 * (y2 - y1) - cy
    ay = 1 - cy - by

    def sample_x(t: float) -> float:
        return ((ax * t + bx) * t + cx) * t

    def sample_y(t: float) -> float:
        return ((ay * t + by) * t + cy) * t

    def sample_dx(t: float) -> float:
        return (3 * ax * t + 2 * bx) * t + cx

    t = x
    for _ in range(8):
        dx = sample_x(t) - x
        if abs(dx) < 1e-6:
            return sample_y(t)
        d = sample_dx(t)
        if abs(d) < 1e-6:
            break
        t -= dx / d
    lo, hi, t = 0.0, 1.0, x
    for _ in range(24):
        if hi - lo <= 1e-6:
            break
        xt = sample_x(t)
        if abs(xt - x) < 1e-6:
            break
        if x > xt:
            lo = t
        else:
            hi = t
        t = (lo + hi) / 2
    return sample_y(t)


def edge_envelope(p: float, e: float = 0.12) -> float:
    """Python mirror of the frontend edgeEnvelope() (smoothstep 12% ramps)."""
    up = min(1.0, max(0.0, p / e))
    down = min(1.0, max(0.0, (1 - p) / e))
    env = min(up, down)
    return env * env * (3 - 2 * env)


def noise(phase: float, seed: float) -> float:
    """Python mirror of the frontend noise() — deterministic sines in [-1,1]."""
    return (
        math.sin(phase * 6.2831853 + seed) * 0.5
        + math.sin(phase * 4.5429 + seed * 1.7) * 0.3
        + math.sin(phase * 2.1971 + seed * 2.3) * 0.2
    )


def eval_title_effect_transform(
    effect_type: str,
    intensity: float,
    d: float,
    lt: float,
) -> tuple[float, float, float]:
    """(scale, dx, dy) of a TITLE effect at local time ``lt`` — G (retours
    2026-07-20). Python mirror of ``evalTitleEffectTransform`` in
    utils/videoEffects.ts: same motion as the zone effects, minus the shake
    over-scan (a text PNG is transparent — there is no video edge to hide,
    so shake translates without inflating the scale). dx/dy are fractions
    of the title BOX. Used to bake the per-frame PNG sequence the render
    overlays; the editor preview computes the identical values in CSS.
    """
    if effect_type not in DEFAULTS or d <= 0 or lt < 0 or lt > d:
        return (1.0, 0.0, 0.0)
    k = max(0.0, min(1.0, intensity))
    p = lt / d
    zoom_amt = DEFAULTS[effect_type]["zoom"] * k
    amp = DEFAULTS[effect_type]["amp"] * k
    freq = DEFAULTS[effect_type]["freq"]

    if effect_type == "zoomPunch":
        ramp = zoom_punch_ramp(d)
        if lt < ramp:
            prog = cubic_bezier_y(*PUNCH_IN_DEFAULT, lt / ramp)
        elif lt <= d - ramp:
            prog = 1.0
        else:
            prog = 1.0 - cubic_bezier_y(*PUNCH_OUT_DEFAULT, (lt - (d - ramp)) / ramp)
        return (1.0 + zoom_amt * max(0.0, prog), 0.0, 0.0)
    if effect_type == "zoomIn":
        return (1.0 + zoom_amt * cubic_bezier_y(*CURVE_SMOOTH, p), 0.0, 0.0)
    if effect_type == "zoomOut":
        return (1.0 + zoom_amt * (1.0 - cubic_bezier_y(*CURVE_SMOOTH, p)), 0.0, 0.0)
    if effect_type == "shake":
        env = edge_envelope(p)
        return (
            1.0,
            amp * noise(lt * freq, 1.0) * env,
            amp * noise(lt * freq, 5.3) * env,
        )
    if effect_type == "shakeZoom":
        env = edge_envelope(p)
        return (
            1.0 + zoom_amt * max(0.0, 1.0 - p),
            amp * noise(lt * freq, 1.0) * env,
            amp * noise(lt * freq, 5.3) * env,
        )
    if effect_type == "pulse":
        return (1.0 + zoom_amt * abs(math.sin(math.pi * freq * lt)), 0.0, 0.0)
    return (1.0, 0.0, 0.0)


def title_effect_max_extents(effect_type: str, intensity: float) -> tuple[float, float]:
    """(max_scale, max_translation_fraction) a title effect can reach —
    sizes the transparent margin around the baked frames so the motion
    never clips at the canvas edge."""
    if effect_type not in DEFAULTS:
        return (1.0, 0.0)
    k = max(0.0, min(1.0, intensity))
    s_max = 1.0 + DEFAULTS[effect_type]["zoom"] * k
    amp = DEFAULTS[effect_type]["amp"] * k
    return (s_max, amp)
