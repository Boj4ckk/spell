"""Motion effects, baked into keyframes: ONE PER rendered frame.

Each function returns a plain `spell.scene.Animation`. The math lives only in
`contracts.curves.eval_title_effect_transform`; this module samples it on the
render grid. One keyframe per frame because `shake` is a sum of sines no Bezier
reproduces, and each keyframe lands on a render instant so the interpolator never works.

Units: `start`, `end` scene seconds; `fps` render frames per second; `intensity`
unitless in [0, 1]; `Keyframe.time` seconds relative to the layer's `start`;
`box` (width, height) in output PIXELS of the moving box. `eval_title_effect_transform`
returns `dx`/`dy` as FRACTIONS of the box while `Transform.dx`/`dy` are pixels:
without `box` the layer would shift by a sub-pixel amount.
"""

from spell.contracts.curves import eval_title_effect_transform
from spell.scene import Animation, Keyframe

from ._grid import grid

# Front-end default (`intensity ?? 0.6`).
INTENSITY = 0.6


def _bake(
    name: str,
    start: float,
    end: float,
    fps: float,
    intensity: float,
    box: tuple[float, float] | None,
    tracks: tuple[str, ...],
) -> Animation:
    """Sample effect `name` on the render grid into tracks named by `tracks`.

    `tracks` selects the tracks emitted (a zoom has no `dx`; a constant-0 track would
    misstate what moves).

    Raises:
        ValueError: `dx` among `tracks` but `box` is None.
    """
    if ("dx" in tracks) and box is None:
        raise ValueError(
            f"{name} moves the layer: `box=(width, height)` in PIXELS is required"
        )
    bw, bh = box if box is not None else (0.0, 0.0)
    duration = end - start
    points = grid(start, end, fps)
    values: dict[str, list[Keyframe]] = {p: [] for p in tracks}
    for _k, rel in points:
        scale_anim, fx, fy = eval_title_effect_transform(name, intensity, duration, rel)
        computed = {"scale_x": scale_anim, "scale_y": scale_anim, "dx": fx * bw, "dy": fy * bh}
        for p in tracks:
            values[p].append(Keyframe(time=rel, value=computed[p]))
    return Animation(tracks=dict(values))  # type: ignore[arg-type]


_SCALE_TRACKS = ("scale_x", "scale_y")
_MOTION_TRACKS = ("dx", "dy")


def zoom_punch(start: float, end: float, *, fps: float, intensity: float = INTENSITY) -> Animation:
    """Fast rise, plateau, fall: the "zoom in/out" punch. Animates `scale_x`, `scale_y` (1.0 = neutral).

    Args:
        start, end: layer window, scene seconds.
        fps: render frames per second.
        intensity: [0, 1].
    """
    return _bake("zoomPunch", start, end, fps, intensity, None, _SCALE_TRACKS)


def zoom_in(start: float, end: float, *, fps: float, intensity: float = INTENSITY) -> Animation:
    """Slow smoothed zoom from 1.0 to `1 + 0.5 * intensity`. Args as `zoom_punch`."""
    return _bake("zoomIn", start, end, fps, intensity, None, _SCALE_TRACKS)


def zoom_out(start: float, end: float, *, fps: float, intensity: float = INTENSITY) -> Animation:
    """Slow smoothed zoom from `1 + 0.5 * intensity` to 1.0. Args as `zoom_punch`."""
    return _bake("zoomOut", start, end, fps, intensity, None, _SCALE_TRACKS)


def shake(
    start: float, end: float, *, fps: float, box: tuple[float, float], intensity: float = INTENSITY
) -> Animation:
    """Deterministic noise on `dx`/`dy` with a soft envelope at the edges.

    Args:
        box: (width, height) of the shaking box in output PIXELS (for a title, its
            `at` box converted to pixels). Emitted `dx`/`dy` are PIXELS.
        start, end, fps, intensity: as `zoom_punch`.

    The layer is not enlarged: on a video the shake reveals its edge.
    """
    return _bake("shake", start, end, fps, intensity, box, _MOTION_TRACKS)


def shake_zoom(
    start: float, end: float, *, fps: float, box: tuple[float, float], intensity: float = INTENSITY
) -> Animation:
    """Shake with a settling zoom; animates scale and `dx`/`dy`. Args as `shake`."""
    return _bake("shakeZoom", start, end, fps, intensity, box, _SCALE_TRACKS + _MOTION_TRACKS)


def pulse(start: float, end: float, *, fps: float, intensity: float = INTENSITY) -> Animation:
    """Regular scale beat (|sin|). Args as `zoom_punch`."""
    return _bake("pulse", start, end, fps, intensity, None, _SCALE_TRACKS)
