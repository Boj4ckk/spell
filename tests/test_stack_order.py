"""CSS order of a stacked title's transforms, and what a turned mask leaves behind."""

import math
import os

import numpy as np
import pytest
import skia

from spell.render import cache, compositor, stack
from spell.render.compositor import render_frame
from spell.render.rasterizer import _unit_matrix, rasterize
from spell.scene import (
    Animation,
    BoxLayer,
    GlyphLayer,
    Keyframe,
    Layer,
    LinearGradient,
    Rotate,
    Scene,
    SolidContent,
    SolidFill,
    StackedTitleContent,
    Stop,
    Style,
    TitleLine,
    Transform,
)
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts

W, H = 400, 200
MOVE = {"dx": 30.0, "dy": 10.0, "scale_x": 1.8, "scale_y": 0.7, "rotation": 35.0, "skew_x": 12.0}


@pytest.fixture(autouse=True)
def fonts():
    if os.environ.get("SPELL_FONTS_DIR"):
        set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    cache.cache().clear()
    stack.sprites().clear()


def _expected(point, pivot, values) -> tuple:
    """CSS `translate scale rotate skew` about `pivot`, written out."""
    x, y = point[0] - pivot[0], point[1] - pivot[1]
    x += math.tan(math.radians(values["skew_x"])) * y
    a = math.radians(values["rotation"])
    x, y = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
    x, y = x * values["scale_x"], y * values["scale_y"]
    return pivot[0] + x + values["dx"], pivot[1] + y + values["dy"]


def test_the_css_order_is_translate_scale_rotate_skew():
    got = _unit_matrix(Transform(**MOVE), (50.0, 40.0), css=True).mapXY(90.0, 60.0)
    assert (got.x(), got.y()) == pytest.approx(_expected((90, 60), (50, 40), MOVE), abs=1e-3)


def test_a_translation_is_inside_the_perspective():
    """CSS `perspective() translate() rotateY()`: what moves a tilted point is divided with it."""
    transform = Transform(dx=40.0, rotate_y=30.0, perspective=200.0)
    got = _unit_matrix(transform, (0.0, 0.0), css=True).mapXY(100.0, 0.0)
    w = 1 + 100 * math.sin(math.radians(30)) / 200
    assert got.x() == pytest.approx((100 * math.cos(math.radians(30)) + 40) / w, abs=1e-3)


def _block(content, **kwargs) -> Layer:
    return Layer("t", "title", 1, 0, 9, 25, 25, 50, 50, content, **kwargs)


def _ink(layer) -> tuple:
    ground = Layer("g", "solid", 0, 0, 9, 0, 0, 100, 100, SolidContent(Style(SolidFill("#000000"))))
    image = render_frame(Scene(W, H, 30, 9.0, [ground, layer]), 0.0).toarray(colorType=skia.kRGBA_8888_ColorType)
    ys, xs = np.nonzero(image[..., :3].max(axis=2) > 127)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _bounds(box: tuple, values: dict) -> tuple:
    left, top, right, bottom = box
    pivot = ((left + right) / 2, (top + bottom) / 2)
    points = [_expected(p, pivot, values) for p in ((left, top), (right, top), (right, bottom), (left, bottom))]
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def _title(**box) -> StackedTitleContent:
    """A title painting one white box, as large as its single line."""
    line = TitleLine("II", "anton", [GlyphLayer()], boxes=[BoxLayer(["#ffffff"], **box)])
    return StackedTitleContent([line], 20.0)


@needs_fonts
def test_the_whole_layer_of_a_stacked_title_follows_the_css_order():
    rest = _ink(_block(_title()))
    assert _ink(_block(_title(), transform=Transform(**MOVE))) == pytest.approx(_bounds(rest, MOVE), abs=1.5)


@needs_fonts
def test_a_filtered_layer_follows_the_css_order():
    rest = _ink(_block(_title()))
    moved = Transform(**MOVE, brightness=0.99)
    assert _ink(_block(_title(), transform=moved)) == pytest.approx(_bounds(rest, MOVE), abs=1.5)


@needs_fonts
def test_the_backdrop_blur_moves_in_the_same_order_as_its_box(monkeypatch):
    orders, push = [], compositor._push_transform

    def spy(*args, css=False):
        orders.append(css)
        push(*args, css)

    monkeypatch.setattr(compositor, "_push_transform",
                        lambda *args, **kwargs: spy(*args[:6], css=kwargs.get("css", args[6] if args[6:] else False)))
    _ink(_block(_title(backdrop_blur=0.2), transform=Transform(**MOVE)))
    assert orders == [True, True]


@needs_fonts
def test_an_animated_box_follows_the_css_order():
    moving = Animation({name: [Keyframe(0, value)] for name, value in MOVE.items()})
    rest = _ink(_block(_title()))
    assert _ink(_block(_title(animation=moving))) == pytest.approx(_bounds(rest, MOVE), abs=1.5)


@needs_fonts
def test_other_layers_keep_their_order():
    """A solid is turned, skewed, THEN scaled: existing contents do not move."""
    block = Layer("b", "solid", 1, 0, 9, 40, 40, 20, 20, SolidContent(Style(SolidFill("#ffffff"))),
                  transform=Transform(**MOVE))
    want = _unit_matrix(Transform(**MOVE), (200.0, 100.0)).mapRect(skia.Rect.MakeXYWH(160, 80, 80, 40))
    assert _ink(block) == pytest.approx((want.left(), want.top(), want.right(), want.bottom()), abs=1.5)


@needs_fonts
def test_a_mask_leaves_nothing_of_a_turned_box():
    hidden = LinearGradient([Stop("#0000"), Stop("#0000")])
    line = TitleLine("II", "anton", [GlyphLayer()],
                     boxes=[BoxLayer(["#ffffff"], mask=[hidden], transform=[Rotate(-1.4)])])
    layer = Layer("t", "title", 1, 0, 9, 0, 0, 100, 100, StackedTitleContent([line], 30.0))
    assert rasterize(layer, W, H).image.toarray()[..., 3].max() == 0
