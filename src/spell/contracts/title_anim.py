"""Title-animation sampler: a Python mirror of the front end's `sampleTitleAnimation`.

It reproduces the front-end formulas one for one (same analytic easings, same
constants). A shared fixture of samples is asserted by both test suites, so a
divergence on either side fails a gate on the same file. Every curve is analytic
so pure translations (slide, ghost) can be written as ffmpeg `overlay` x/y
expressions without baking frames.
"""

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from .curves import cubic_bezier_y, eval_title_effect_transform

# Mirror of the front end's TITLE_ANIM; keep in lockstep.
TITLE_ANIM = {
    "slideDistance": 1.4,
    "ghostAmpX": 0.012,
    "ghostAmpY": 0.0096,
    "ghostFreqHz": 0.35,
    "ghostFreqYRatio": 0.73,
    "ghostPhaseY": 1.3,
    "bounceBezier": (0.34, 1.56, 0.64, 1.0),
    "cursorHz": 2,
    "defaultInMs": 400,
    "defaultOutMs": 300,
}

IN_KINDS = {"none", "fade", "typewriter", "bounce", "slide"}
OUT_KINDS = {"none", "fade", "slideRight", "slideDown"}


@dataclass(frozen=True)
class TitleAnimationSpec:
    """Normalized view of a title `animation` payload."""

    in_kind: str = "none"
    in_duration_ms: float = TITLE_ANIM["defaultInMs"]
    in_cursor: bool = False
    out_kind: str = "none"
    out_duration_ms: float = TITLE_ANIM["defaultOutMs"]
    ghost: bool = False

    @classmethod
    def from_payload(
        cls, data: Optional[dict[str, Any]]
    ) -> Optional["TitleAnimationSpec"]:
        """Build a spec from the front end's `animation` blob; None if absent, unusable or a no-op.

        Unknown kinds degrade to 'none' rather than raise, so an export survives a
        forward-compatible animation id.
        """
        if not data or not isinstance(data, dict):
            return None
        in_phase = data.get("in") or {}
        out_phase = data.get("out") or {}
        spec = cls(
            in_kind=(
                in_phase.get("kind") if in_phase.get("kind") in IN_KINDS else "none"
            ),
            in_duration_ms=float(
                in_phase.get("durationMs", TITLE_ANIM["defaultInMs"]) or 0.0
            ),
            in_cursor=bool(in_phase.get("cursor", False)),
            out_kind=(
                out_phase.get("kind") if out_phase.get("kind") in OUT_KINDS else "none"
            ),
            out_duration_ms=float(
                out_phase.get("durationMs", TITLE_ANIM["defaultOutMs"]) or 0.0
            ),
            ghost=bool(data.get("ghost", False)),
        )
        if spec.is_noop:
            return None
        return spec

    @property
    def is_noop(self) -> bool:
        return self.in_kind == "none" and self.out_kind == "none" and not self.ghost


@dataclass(frozen=True)
class TitleAnimSample:
    """Visual state of an animated title at one instant."""

    reveal_chars: Optional[int]
    cursor_on: bool
    opacity: float
    scale: float
    dx: float
    dy: float


IDENTITY_SAMPLE = TitleAnimSample(
    reveal_chars=None, cursor_on=False, opacity=1.0, scale=1.0, dx=0.0, dy=0.0
)


def _ease_out_cubic(p: float) -> float:
    return 1.0 - (1.0 - p) ** 3


def _ease_out_quad(p: float) -> float:
    return 1.0 - (1.0 - p) ** 2


def _ease_in_cubic(p: float) -> float:
    return p**3


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def resolve_phase_durations(
    spec: TitleAnimationSpec, duration: float
) -> tuple[float, float]:
    """Return the (in, out) phase durations in seconds, shrunk proportionally to fit `duration` (seconds)."""
    in_dur = 0.0 if spec.in_kind == "none" else max(0.0, spec.in_duration_ms) / 1000.0
    out_dur = (
        0.0 if spec.out_kind == "none" else max(0.0, spec.out_duration_ms) / 1000.0
    )
    total = in_dur + out_dur
    if total > duration and total > 0:
        k = duration / total
        in_dur *= k
        out_dur *= k
    return in_dur, out_dur


def sample_title_animation(
    spec: TitleAnimationSpec,
    text_length: int,
    start_time: float,
    end_time: float,
    t: float,
) -> TitleAnimSample:
    """Sample the animation at montage instant `t`, mirroring the front end.

    Args:
        text_length: characters (typewriter reveal).
        start_time, end_time, t: seconds; `t` outside the window gives the identity sample.
    """
    duration = end_time - start_time
    if duration <= 0:
        return IDENTITY_SAMPLE
    lt = t - start_time
    if lt < 0 or lt > duration:
        return IDENTITY_SAMPLE

    in_dur, out_dur = resolve_phase_durations(spec, duration)

    reveal_chars: Optional[int] = None
    cursor_on = False
    opacity = 1.0
    scale = 1.0
    dx = 0.0
    dy = 0.0

    # ── IN phase ─────────────────────────────────────────────────────────────
    p = _clamp01(lt / in_dur) if in_dur > 0 else 1.0
    if spec.in_kind == "fade":
        opacity *= _ease_out_cubic(p)
    elif spec.in_kind == "typewriter":
        # Python's round() is banker's; JS Math.round rounds half UP. Mirror
        # the JS semantics so both sides reveal the same char at half-steps.
        reveal_chars = math.floor(_ease_out_quad(p) * text_length + 0.5)
        if spec.in_cursor and p < 1.0:
            cursor_on = math.floor(lt * TITLE_ANIM["cursorHz"] * 2) % 2 == 0
    elif spec.in_kind == "bounce":
        x1, y1, x2, y2 = TITLE_ANIM["bounceBezier"]
        scale *= cubic_bezier_y(x1, y1, x2, y2, p)
    elif spec.in_kind == "slide":
        dx += -TITLE_ANIM["slideDistance"] * (1.0 - p) ** 3

    # ── OUT phase ────────────────────────────────────────────────────────────
    if out_dur > 0 and lt >= duration - out_dur:
        q = _clamp01((lt - (duration - out_dur)) / out_dur)
        if spec.out_kind == "fade":
            opacity *= 1.0 - _ease_in_cubic(q)
        elif spec.out_kind == "slideRight":
            dx += TITLE_ANIM["slideDistance"] * _ease_in_cubic(q)
        elif spec.out_kind == "slideDown":
            dy += TITLE_ANIM["slideDistance"] * _ease_in_cubic(q)

    # ── Ghost / Floating — additive over the whole presence ─────────────────
    if spec.ghost:
        w = 2.0 * math.pi * TITLE_ANIM["ghostFreqHz"]
        dx += TITLE_ANIM["ghostAmpX"] * math.sin(w * lt)
        dy += TITLE_ANIM["ghostAmpY"] * math.sin(
            w * TITLE_ANIM["ghostFreqYRatio"] * lt + TITLE_ANIM["ghostPhaseY"]
        )

    return TitleAnimSample(
        reveal_chars=reveal_chars,
        cursor_on=cursor_on,
        opacity=opacity,
        scale=scale,
        dx=dx,
        dy=dy,
    )


# ── Per-frame state ──

# Typewriter cursor glyph. '|' exists in every bundled font; U+258C risks a tofu box in display faces like Anton.
TYPEWRITER_CURSOR = "|"


def frame_state(
    spec: TitleAnimationSpec,
    effect_type: Optional[str],
    effect_intensity: float,
    text_length: int,
    duration: float,
    lt: float,
):
    """Return `(reveal_chars, cursor_on, opacity, scale, dx, dy)` for one frame.

    Args:
        effect_type: None = no title effect; else composed with the animation (scales multiply, translations add).
        duration, lt: seconds.

    `dx`/`dy` are fractions of the title box.
    """
    smp = sample_title_animation(spec, text_length, 0.0, duration, lt)
    scale = smp.scale
    dx = smp.dx
    dy = smp.dy
    if effect_type:
        e_scale, e_dx, e_dy = eval_title_effect_transform(
            effect_type, effect_intensity, duration, lt
        )
        scale *= e_scale
        dx += e_dx
        dy += e_dy
    return smp.reveal_chars, smp.cursor_on, smp.opacity, scale, dx, dy


def content_key(reveal_chars: Optional[int], cursor_on: bool) -> Tuple:
    """Return the memoisation key of a frame's content; static content collapses to a single key."""
    return (reveal_chars, cursor_on)


def typewriter_text(text: str, reveal_chars: Optional[int], cursor_on: bool) -> str:
    """Return the frame text: revealed slice plus blinking cursor while typing; `None` reveal = full text."""
    if reveal_chars is None:
        return text
    sliced = text[: max(0, min(len(text), reveal_chars))]
    if cursor_on:
        return sliced + TYPEWRITER_CURSOR
    return sliced
