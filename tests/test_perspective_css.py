"""`rotate_x` / `rotate_y` / `perspective` must project exactly as CSS does.

The nine 3D effects in the title catalogue are authored in CSS and previewed in
the browser. Substituting an affine transform for them was measured to cost 7 to
17 % of the title's height in shape error at production size, while Skia's matrix
is 3x3 projective and reproduces the projection EXACTLY - so we project.

`fixtures_persp_css.json` is FROZEN: homographies read from Chromium. A red case
is fixed in the engine, never here. Three of the nine effects apply per letter or
per word, so `_unit_matrix` is held to the same contract as the layer.
"""

import json
from pathlib import Path

import pytest
import skia

from spell.render.compositor import _push_transform
from spell.render.rasterizer import _unit_matrix
from spell.scene.anim import Transform

FIXTURE = json.loads((Path(__file__).parent / "fixtures_persp_css.json").read_text("utf-8"))


def _rows(m: skia.Matrix) -> list[float]:
    return [m.get(i) for i in range(9)]


def _layer(transform: Transform) -> list[float]:
    """The layer matrix, pivot on (0, 0) - the oracle's `transform-origin: 0 0`."""
    canvas = skia.Surface(1, 1).getCanvas()
    _push_transform(canvas, transform, 0.0, 0.0, 0.0, 0.0)
    return _rows(canvas.getTotalMatrix())


@pytest.mark.parametrize("cas", FIXTURE["cas"], ids=lambda c: c["css"])
def test_layer_matches_the_css_homography(cas):
    got = _layer(Transform(**cas["transform"]))
    assert got == pytest.approx(cas["h"], abs=FIXTURE["tolerance"]), (
        f"CSS `{cas['css']}` composes {cas['h']}, the layer composes {got}"
    )


@pytest.mark.parametrize("cas", FIXTURE["cas"], ids=lambda c: c["css"])
def test_text_unit_matches_the_css_homography(cas):
    # Same contract, pivot on (0, 0): a per-letter 3D effect must project like
    # the whole layer, or `Lettres : volet 3D` leans the wrong way.
    got = _rows(_unit_matrix(Transform(**cas["transform"]), (0.0, 0.0)))
    assert got == pytest.approx(cas["h"], abs=FIXTURE["tolerance"]), (
        f"CSS `{cas['css']}` composes {cas['h']}, the text unit composes {got}"
    )
