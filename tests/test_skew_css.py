"""`skew_x` / `skew_y` must mean what CSS's `skewX()` / `skewY()` mean.

The editor's preview is CSS; this engine is Skia. A title that leans one way in
the preview and the other at render is worse than no skew at all, so the angle's
SIGN and the composition ORDER are pinned here against matrices read from
Chromium, not against our own formula.

`fixtures_skew_css.json` is FROZEN: a red case is fixed in the engine, never here.
"""

import json
from pathlib import Path

import pytest
import skia

from spell.render.compositor import _push_transform
from spell.scene.anim import Transform

FIXTURE = json.loads((Path(__file__).parent / "fixtures_skew_css.json").read_text("utf-8"))


def _composed(transform: Transform) -> tuple[float, ...]:
    """Return the engine's composed matrix as CSS's (a, b, c, d, e, f).

    A zero-sized box at the origin puts the pivot on (0, 0), which is the
    `transform-origin: 0 0` the oracle was read with.
    """
    surface = skia.Surface(1, 1)
    canvas = surface.getCanvas()
    _push_transform(canvas, transform, 0.0, 0.0, 0.0, 0.0)
    m = canvas.getTotalMatrix()
    # Skia rows are [scaleX skewX transX / skewY scaleY transY]; CSS is column-major.
    return (m.getScaleX(), m.getSkewY(), m.getSkewX(), m.getScaleY(),
            m.getTranslateX(), m.getTranslateY())


@pytest.mark.parametrize("cas", FIXTURE["cas"], ids=lambda c: c["css"])
def test_matches_the_css_matrix(cas):
    got = _composed(Transform(**cas["transform"]))
    assert got == pytest.approx(cas["matrix"], abs=FIXTURE["tolerance"]), (
        f"CSS `{cas['css']}` composes {cas['matrix']}, the engine composes {list(got)}"
    )
