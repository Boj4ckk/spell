"""The join of a stacked title's outline: mitred by default, round on demand."""

import math
import os

import numpy as np
import pytest
import skia

from spell.render import cache, stack
from spell.render.compositor import render_frame
from spell.scene import (
    GlyphLayer,
    Keyframe,
    Layer,
    Outline,
    RangeSelector,
    Scene,
    StackedTitleContent,
    TextAnimator,
    TitleLine,
)
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts

SIZE = 1200
# A font size of 70 % of the scene is 840 px: the outline is 168 px wide, its radius 84 px.
FONT_SIZE, WIDTH_EM = 70.0, 0.2
RADIUS = WIDTH_EM * FONT_SIZE / 100 * SIZE / 2


@pytest.fixture(autouse=True)
def fonts():
    if os.environ.get("SPELL_FONTS_DIR"):
        set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    _clear()


def _clear():
    cache.cache().clear()
    stack.sprites().clear()


def _frame(layer: GlyphLayer, animators=()) -> np.ndarray:
    """Return the red channel of a large `E`, white on black: the coverage of what is painted."""
    content = StackedTitleContent([TitleLine("E", "anton", [layer])], FONT_SIZE, animators=list(animators))
    title = Layer("t", "title", 1, 0, 9, 0, 0, 100, 100, content)
    image = render_frame(Scene(SIZE, SIZE, 30, 9.0, [title]), 0)
    return image.toarray(colorType=skia.kRGBA_8888_ColorType)[..., 0] / 255


def _corners() -> list:
    """Return `(x, y, angles)` of the two square corners on the left of the glyph, to the sub-pixel."""
    glyph = _frame(GlyphLayer(fills=["#ffffff"]))
    xs, ys = np.nonzero(glyph.max(axis=0))[0], np.nonzero(glyph.max(axis=1))[0]
    # Measured across the stem (left) and down it (top and bottom).
    row, column = (ys[0] + ys[-1]) // 2, xs[0] + 10
    left = xs[0] + 1 - glyph[row, xs[0]]
    top = ys[0] + 1 - glyph[ys[0], column]
    bottom = ys[-1] + glyph[ys[-1], column]
    return [(left, top, range(180, 271, 5)), (left, bottom, range(90, 181, 5))]


def _reach(image: np.ndarray, x: float, y: float, degrees: float) -> float:
    """Return how far from `(x, y)` the ink goes in one direction: where its coverage falls under half."""
    dx, dy = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    for radius in np.arange(RADIUS / 2, RADIUS * 2, 0.25):
        # Pixel centres are at half units.
        px, py = x + dx * radius - 0.5, y + dy * radius - 0.5
        i, j = int(px), int(py)
        u, v = px - i, py - j
        cell = image[j:j + 2, i:i + 2]
        if (cell * np.outer([1 - v, v], [1 - u, u])).sum() < 0.5:
            return float(radius)
    raise AssertionError("the ink does not end")


@needs_fonts
def test_a_round_join_turns_the_corner_on_an_arc_of_half_the_width():
    image = _frame(GlyphLayer(outline=Outline(WIDTH_EM, "#ffffff", round_join=True)))
    for x, y, angles in _corners():
        for degrees in angles:
            assert abs(_reach(image, x, y, degrees) - RADIUS) <= 1, degrees


@needs_fonts
def test_the_default_join_stays_mitred():
    default = _frame(GlyphLayer(outline=Outline(WIDTH_EM, "#ffffff")))
    for x, y, angles in _corners():
        diagonal = angles[len(angles) // 2]
        assert abs(_reach(default, x, y, diagonal) - RADIUS * math.sqrt(2)) <= 1
    _clear()
    assert np.array_equal(default, _frame(GlyphLayer(outline=Outline(WIDTH_EM, "#ffffff", round_join=False))))


@needs_fonts
@pytest.mark.parametrize("animated", [False, True], ids=["vectors", "letter pictures"])
def test_titles_differing_by_the_join_share_no_picture(animated):
    animators = [TextAnimator(RangeSelector("char"), {"scale": [Keyframe(0, 1.0)]}, box="box")] if animated else []
    mitred, rounded = (GlyphLayer(outline=Outline(WIDTH_EM, "#ffffff", round_join=r)) for r in (False, True))
    alone = _frame(rounded, animators)
    _clear()
    first = _frame(mitred, animators)
    # The caches still hold the mitred title.
    assert np.array_equal(_frame(rounded, animators), alone)
    assert not np.array_equal(first, alone)
