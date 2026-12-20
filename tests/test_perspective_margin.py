"""A unit tilted under a short perspective must not be clipped by its layer surface.

A projection enlarges what comes toward the viewer, so the margin computed for
animator excursions has to know the projective terms: otherwise the unit leaves the
surface and is cropped silently.
"""

import dataclasses

import numpy as np
import skia

from spell import build
from spell.render import rasterizer
from spell.render.rasterizer import _anim_bound, rasterize
from spell.scene import Keyframe, RangeSelector, TextAnimator

from .font_guard import needs_fonts


def _tilt_animator(angle: float, distance: float) -> TextAnimator:
    return TextAnimator(
        selector=RangeSelector(unit="word"),
        tracks={
            "rotate_x": [Keyframe(0.0, angle)],
            "perspective": [Keyframe(0.0, distance)],
        },
    )


def _alpha(layer) -> np.ndarray:
    raster = rasterize(layer, 600, 800, t=0.5)
    return raster.image.toarray()[..., 3]


def test_bound_grows_under_a_short_perspective() -> None:
    ink = skia.Rect.MakeLTRB(-100, -20, 100, 20)
    bound = _anim_bound(ink, [_tilt_animator(60.0, 120.0)])
    assert bound.width() > ink.width() and bound.height() > ink.height(), (
        "a strong perspective must widen the margin, got the bare ink"
    )
    flat = _anim_bound(ink, [_tilt_animator(60.0, 0.0)])
    assert flat.width() == ink.width(), "no perspective means no growth"


@needs_fonts
def test_tilted_unit_is_not_clipped() -> None:
    layer = build.title("WIDE", at=(10, 40, 30, 10), size=10, font="anton", end=1.0)
    animated = dataclasses.replace(
        layer, content=dataclasses.replace(layer.content, animators=[_tilt_animator(75.0, 80.0)])
    )
    alpha = _alpha(animated)
    edges = [alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]]
    assert all(int(edge.max()) == 0 for edge in edges), (
        "ink reaches the surface border: the projected unit was cropped"
    )
    assert int(alpha.max()) > 0, "nothing was drawn"


@needs_fonts
def test_clipping_is_real_without_the_margin(monkeypatch) -> None:
    # Negative control: with the tilt margin disabled the same unit touches the border,
    # so the test above can fail.
    monkeypatch.setattr(rasterizer, "_tilt_growth", lambda *_: (0.0, 0.0))
    layer = build.title("WIDE", at=(10, 40, 30, 10), size=10, font="anton", end=1.0)
    animated = dataclasses.replace(
        layer, content=dataclasses.replace(layer.content, animators=[_tilt_animator(75.0, 80.0)])
    )
    alpha = _alpha(animated)
    assert any(int(edge.max()) > 0 for edge in [alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]])
