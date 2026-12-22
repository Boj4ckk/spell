"""The box behind a stacked title's animated unit: rounded corners and a sideways overhang."""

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
    RangeSelector,
    Scene,
    StackedTitleContent,
    TextAnimator,
    TitleLine,
)
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts

SIZE = 800
# A font size of 50 % of the scene: 1 em of the line is 400 px.
FONT_SIZE = 50.0
EM = FONT_SIZE / 100 * SIZE


@pytest.fixture(autouse=True)
def fonts():
    if os.environ.get("SPELL_FONTS_DIR"):
        set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    _clear()


def _clear():
    cache.cache().clear()
    stack.sprites().clear()


def _frame(ink="#00000000", **fields) -> np.ndarray:
    """Return the RGBA frame of `II` with a green box behind the word; its letters are invisible by default."""
    line = TitleLine("II", "anton", [GlyphLayer(fills=[ink])], unit_box_color="#00ff00", **fields)
    animator = TextAnimator(RangeSelector("word"), {"box_opacity": [Keyframe(0, 1.0)]}, box="box")
    content = StackedTitleContent([line], FONT_SIZE, animators=[animator])
    title = Layer("t", "title", 1, 0, 9, 0, 0, 100, 100, content)
    image = render_frame(Scene(SIZE, SIZE, 30, 9.0, [title]), 0)
    return image.toarray(colorType=skia.kRGBA_8888_ColorType)


def _edges(image: np.ndarray) -> tuple:
    """Return `(left, top, right, bottom)` of the box, to the sub-pixel, measured across its middle."""
    green = image[..., 1] / 255
    xs, ys = np.nonzero(green.max(axis=0))[0], np.nonzero(green.max(axis=1))[0]
    row, column = (ys[0] + ys[-1]) // 2, (xs[0] + xs[-1]) // 2
    return (
        xs[0] + 1 - green[row, xs[0]], ys[0] + 1 - green[ys[0], column],
        xs[-1] + green[row, xs[-1]], ys[-1] + green[ys[-1], column],
    )


def _assert_corners(image: np.ndarray, radius: float) -> None:
    """Assert that the four corners of the box turn on a quarter circle of `radius`."""
    green = image[..., 1] / 255
    left, top, right, bottom = _edges(image)
    corners = [
        (left + radius, top + radius, 180), (right - radius, top + radius, 270),
        (right - radius, bottom - radius, 0), (left + radius, bottom - radius, 90),
    ]
    for x, y, start in corners:
        for degrees in range(start, start + 91, 5):
            dx, dy = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
            for distance, inside in ((radius - 1, True), (radius + 1, False)):
                # The pixel holding the point one unit inside, then one unit outside, the arc.
                pixel = green[int(y + dy * distance), int(x + dx * distance)]
                assert pixel > 0 if inside else pixel < 1, degrees


@needs_fonts
def test_the_box_overhangs_on_the_left_and_right_only():
    left, top, right, bottom = _edges(_frame())
    wide = _edges(_frame(unit_box_overhang=0.1))
    assert np.abs(np.subtract(wide, (left - 0.1 * EM, top, right + 0.1 * EM, bottom))).max() <= 1


@needs_fonts
def test_the_corners_turn_on_an_arc_of_the_radius():
    _assert_corners(_frame(unit_box_radius=0.16, unit_box_overhang=0.1), 0.16 * EM)


@needs_fonts
def test_too_large_a_radius_is_bounded_to_half_the_shorter_side():
    image = _frame(unit_box_radius=10.0)
    left, top, right, bottom = _edges(image)
    _assert_corners(image, min(right - left, bottom - top) / 2)


@needs_fonts
def test_the_text_does_not_move():
    plain = _frame(ink="#ff0000")
    boxed = _frame(ink="#ff0000", unit_box_radius=0.16, unit_box_overhang=0.1)
    # The box is pure green: the red channel is the text alone.
    assert plain[..., 0].max() == 255 and np.array_equal(plain[..., 0], boxed[..., 0])


@needs_fonts
def test_the_default_box_stays_the_square_rectangle_of_the_unit():
    default = _frame()
    xs, ys = np.nonzero(default[..., 1])[1], np.nonzero(default[..., 1])[0]
    # A square corner is covered on both sides: its pixel holds the product of the two edge coverages.
    left, top, _, _ = _edges(default)
    corner = (xs.min() + 1 - left) * (ys.min() + 1 - top)
    assert default[ys.min(), xs.min(), 1] / 255 == pytest.approx(corner, abs=0.02)
    _clear()
    assert np.array_equal(default, _frame(unit_box_radius=0.0, unit_box_overhang=0.0))


@needs_fonts
@pytest.mark.parametrize("field", ["unit_box_radius", "unit_box_overhang"])
def test_titles_differing_by_the_box_shape_share_no_picture(field):
    alone = _frame(ink="#ff0000", **{field: 0.1})
    pictures = stack.sprites().painted
    _clear()
    first = _frame(ink="#ff0000")
    # The caches still hold the other title.
    assert np.array_equal(_frame(ink="#ff0000", **{field: 0.1}), alone)
    assert stack.sprites().painted == 2 * pictures > 0
    assert not np.array_equal(first, alone)
