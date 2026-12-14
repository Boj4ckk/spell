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

from ._grille import grille

# Front-end default (`intensity ?? 0.6`).
INTENSITE = 0.6


def _cuire(
    nom: str,
    start: float,
    end: float,
    fps: float,
    intensity: float,
    box: tuple[float, float] | None,
    pistes: tuple[str, ...],
) -> Animation:
    """Sample effect `nom` on the render grid into tracks named by `pistes`.

    `pistes` selects the tracks emitted (a zoom has no `dx`; a constant-0 track would
    misstate what moves).

    Raises:
        ValueError: `dx` among `pistes` but `box` is None.
    """
    if ("dx" in pistes) and box is None:
        raise ValueError(
            f"{nom} déplace le calque : `box=(largeur, hauteur)` en PIXELS est requis"
        )
    bw, bh = box if box is not None else (0.0, 0.0)
    duree = end - start
    points = grille(start, end, fps)
    valeurs: dict[str, list[Keyframe]] = {p: [] for p in pistes}
    for _k, rel in points:
        echelle, fx, fy = eval_title_effect_transform(nom, intensity, duree, rel)
        calcule = {"scale_x": echelle, "scale_y": echelle, "dx": fx * bw, "dy": fy * bh}
        for p in pistes:
            valeurs[p].append(Keyframe(time=rel, value=calcule[p]))
    return Animation(tracks=dict(valeurs))  # type: ignore[arg-type]


_ECHELLE = ("scale_x", "scale_y")
_MOUVEMENT = ("dx", "dy")


def zoom_punch(start: float, end: float, *, fps: float, intensity: float = INTENSITE) -> Animation:
    """Fast rise, plateau, fall: the "zoom in/out" punch. Animates `scale_x`, `scale_y` (1.0 = neutral).

    Args:
        start, end: layer window, scene seconds.
        fps: render frames per second.
        intensity: [0, 1].
    """
    return _cuire("zoomPunch", start, end, fps, intensity, None, _ECHELLE)


def zoom_in(start: float, end: float, *, fps: float, intensity: float = INTENSITE) -> Animation:
    """Slow smoothed zoom from 1.0 to `1 + 0.5 * intensity`. Args as `zoom_punch`."""
    return _cuire("zoomIn", start, end, fps, intensity, None, _ECHELLE)


def zoom_out(start: float, end: float, *, fps: float, intensity: float = INTENSITE) -> Animation:
    """Slow smoothed zoom from `1 + 0.5 * intensity` to 1.0. Args as `zoom_punch`."""
    return _cuire("zoomOut", start, end, fps, intensity, None, _ECHELLE)


def shake(
    start: float, end: float, *, fps: float, box: tuple[float, float], intensity: float = INTENSITE
) -> Animation:
    """Deterministic noise on `dx`/`dy` with a soft envelope at the edges.

    Args:
        box: (width, height) of the shaking box in output PIXELS (for a title, its
            `at` box converted to pixels). Emitted `dx`/`dy` are PIXELS.
        start, end, fps, intensity: as `zoom_punch`.

    The layer is not enlarged: on a video the shake reveals its edge.
    """
    return _cuire("shake", start, end, fps, intensity, box, _MOUVEMENT)


def shake_zoom(
    start: float, end: float, *, fps: float, box: tuple[float, float], intensity: float = INTENSITE
) -> Animation:
    """Shake with a settling zoom; animates scale and `dx`/`dy`. Args as `shake`."""
    return _cuire("shakeZoom", start, end, fps, intensity, box, _ECHELLE + _MOUVEMENT)


def pulse(start: float, end: float, *, fps: float, intensity: float = INTENSITE) -> Animation:
    """Regular scale beat (|sin|). Args as `zoom_punch`."""
    return _cuire("pulse", start, end, fps, intensity, None, _ECHELLE)
