"""Animators of one text that share a box are composed per property, then applied ONCE, as on a layer."""

import os

import numpy as np
import pytest
import skia

from spell.render import effects
from spell.render.compositor import render_frame
from spell.render.text_range import compose
from spell.scene import (
    GlyphLayer,
    Keyframe,
    Layer,
    RangeSelector,
    Scene,
    SolidFill,
    StackedTitleContent,
    Style,
    TextAnimator,
    TitleContent,
    TitleLine,
    Transform,
)
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts

PRODUCTS = ("scale_x", "scale_y", "opacity", "brightness", "saturate")
SUMS = ("dx", "dy", "rotation", "skew_x", "skew_y", "rotate_x", "rotate_y", "perspective", "blur", "hue_rotate")


@pytest.mark.parametrize("name", PRODUCTS)
def test_factors_multiply(name):
    got = compose([(Transform(**{name: 0.5}), ()), (Transform(**{name: 0.6}), ())])
    assert getattr(got, name) == pytest.approx(0.3)


@pytest.mark.parametrize("name", SUMS)
def test_offsets_and_angles_add(name):
    got = compose([(Transform(**{name: 5.0}), ()), (Transform(**{name: 7.0}), ())])
    assert getattr(got, name) == pytest.approx(12.0)


@pytest.mark.parametrize("name", ["opacity", "brightness", "saturate"])
def test_an_overshoot_below_zero_counts_as_zero(name):
    got = compose([(Transform(**{name: -0.5}), ()), (Transform(**{name: -0.5}), ())])
    assert getattr(got, name) == 0.0


@pytest.mark.parametrize("name", ["color_mix", "box_opacity"])
def test_colour_progress_takes_the_largest(name):
    got = compose([(Transform(**{name: 0.7}), ()), (Transform(**{name: 0.2}), ())])
    assert getattr(got, name) == 0.7


def test_the_most_opaque_shadow_wins_whole():
    strong = Transform(shadow_x=3, shadow_y=4, shadow_blur=2, shadow_opacity=0.9, shadow_color="#ff0000")
    weak = Transform(shadow_x=30, shadow_y=40, shadow_blur=20, shadow_opacity=0.2, shadow_color="#00ff00")
    for order in ([strong, weak], [weak, strong]):
        got = compose([(t, ()) for t in order])
        assert (got.shadow_x, got.shadow_y, got.shadow_blur, got.shadow_opacity, got.shadow_color) == (
            3, 4, 2, 0.9, "#ff0000")


def test_the_last_anchor_set_wins_per_axis():
    got = compose([
        (Transform(anchor_x=0.1, anchor_y=0.2), ("anchor_x", "anchor_y")),
        (Transform(anchor_x=0.9), ("anchor_x",)),
        (Transform(), ()),
    ])
    assert (got.anchor_x, got.anchor_y) == (0.9, 0.2)


def test_the_smallest_clip_wins():
    box = skia.Rect.MakeWH(100, 100)
    half = Transform(clip_x1=0.5, clip_x2=0.5)
    dot, wide = Transform(clip_circle=0.1), Transform(clip_circle=0.7)
    for transforms, width in (([wide, half], 50), ([half, dot], None), ([dot, wide], None)):
        [path] = effects.smallest_clip(transforms, box)
        assert path.getBounds().width() == pytest.approx(width or 0.2 * 100, abs=0.1)
    assert effects.smallest_clip([Transform(), Transform()], box) == []


# ── on screen: several animators paint exactly what their composition paints ──

W, H = 400, 200
STATIC = {
    "transforms": (
        [{"rotation": 20, "scale_x": 1.5, "dx": 9, "opacity": 0.8, "anchor_x": 0.0},
         {"rotation": 15, "scale_x": 0.8, "dy": 5, "opacity": 0.5}],
        {"rotation": 35, "scale_x": 1.2, "dx": 9, "dy": 5, "opacity": 0.4, "anchor_x": 0.0},
    ),
    "filters": (
        [{"blur": 1, "hue_rotate": 60, "brightness": 0.5, "shadow_x": 8, "shadow_opacity": 0.3},
         {"blur": 2, "hue_rotate": 60, "brightness": 0.8, "shadow_y": 9, "shadow_opacity": 1}],
        {"blur": 3, "hue_rotate": 120, "brightness": 0.4, "shadow_y": 9, "shadow_opacity": 1},
    ),
    "clips": (
        [{"clip_x1": 0.4, "clip_x2": 0.4}, {"clip_y0": 0.5, "clip_y1": 0.5}],
        {"clip_x1": 0.4, "clip_x2": 0.4},
    ),
}


def _animators(values: list, units: list) -> list:
    return [
        TextAnimator(RangeSelector(unit=unit), {k: [Keyframe(0, v)] for k, v in one.items()}, box="box")
        for one, unit in zip(values, units)
    ]


def _frame(kind: str, values: list, unit: str, box=(0, 0, 100, 100), width=W) -> np.ndarray:
    animators = _animators(values, [unit] * len(values))
    if kind == "plain":
        content = TitleContent("Ab Cd", "anton", 30, Style(SolidFill("#e04040")), animators=animators)
    else:
        content = StackedTitleContent([TitleLine("Ab Cd", "anton", [GlyphLayer(fills=["#e04040"])])], 30.0,
                                      animators=animators)
    layer = Layer("t", "title", 1, 0, 9, *box, content)
    return render_frame(Scene(width, H, 30, 9.0, [layer]), 0.0).toarray().astype(int)


@needs_fonts
@pytest.mark.parametrize("kind", ["plain", "stacked"])
@pytest.mark.parametrize("unit", ["char", "word", "line"])
@pytest.mark.parametrize("family", STATIC)
def test_animators_of_a_unit_paint_as_their_composition(kind, unit, family):
    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    several, one = STATIC[family]
    got, want = _frame(kind, several, unit), _frame(kind, [one], unit)
    assert want[..., 3].max() > 0 and np.array_equal(got, want)


@needs_fonts
def test_char_and_char_no_space_animate_the_same_boxes():
    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    values = [{"rotation": 20}, {"rotation": 15}]
    layers = []
    for units in (["char", "char_no_space"], ["char", "char"]):
        content = TitleContent("Ab Cd", "anton", 30, Style(SolidFill("#e04040")),
                               animators=_animators(values, units))
        layers.append(Layer("t", "title", 1, 0, 9, 0, 0, 100, 100, content))
    got, want = (render_frame(Scene(W, H, 30, 9.0, [x]), 0.0).toarray().astype(int) for x in layers)
    assert np.array_equal(got, want)


@needs_fonts
def test_composed_slides_stay_inside_the_surface():
    """Skews add as ANGLES, so two of them reach farther than one after the other: the margin must follow."""
    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    # A scene far wider than the layer box: what the margin misses is cut inside the picture.
    box = (46, 35, 8, 30)
    several = [{"skew_x": 43, "anchor_y": 1.0}, {"skew_x": 43}]
    got = _frame("plain", several, "line", box, width=3000)
    assert got[..., 0].any()
    assert np.array_equal(got, _frame("plain", [{"skew_x": 86, "anchor_y": 1.0}], "line", box, width=3000))
