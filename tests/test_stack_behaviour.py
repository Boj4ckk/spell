"""What a stacked title does over time and in the composite, where no still screenshot can tell."""

import os
from dataclasses import replace

import numpy as np
import pytest

from spell.render import cache, rasterizer
from spell.render.compositor import render_frame
from spell.scene import (
    Animation,
    BoxLayer,
    GlyphLayer,
    Keyframe,
    Layer,
    RangeSelector,
    Scene,
    StackedTitleContent,
    TextAnimator,
    TextShadow,
    TitleLine,
    Transform,
)
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts
from tests.stack_css import render

W, H = 400, 200
RED, GREEN, BLUE = "#ff0000", "#00ff00", "#0000ff"


@pytest.fixture(autouse=True)
def fonts():
    if os.environ.get("SPELL_FONTS_DIR"):
        set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    cache.cache().clear()


def _layer(lines, animators=(), **kwargs) -> Layer:
    content = StackedTitleContent(lines, 30.0, animators=list(animators))
    return Layer(id="t", kind="title", z=1, start=0.0, end=9.0, x=0.0, y=0.0, width=100.0, height=100.0,
                 content=content, **kwargs)


def _line(text="II II", color=RED, **kwargs) -> TitleLine:
    return TitleLine(text, "anton", [GlyphLayer(fills=[color])], **kwargs)


def _frame(layer, t=0.0) -> np.ndarray:
    return render_frame(Scene(W, H, 30, 9.0, [layer]), t).toarray(colorType=render.RGBA)[..., :3].astype(int)


def _where(image, color):
    """Return the (x, y) of the pixels of one pure colour."""
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    ys, xs = np.nonzero((np.abs(image - rgb) <= 8).all(axis=2))
    return xs, ys


def _animator(unit, stagger=0.0, **tracks) -> TextAnimator:
    keys = {name: [Keyframe(t, v) for t, v in values] for name, values in tracks.items()}
    return TextAnimator(RangeSelector(unit=unit), tracks=keys, stagger=stagger, box="box")


@needs_fonts
def test_an_animated_box_moves_alone():
    box = BoxLayer([BLUE], height=0.1, bottom=None, animation=Animation({"dy": [Keyframe(0, 0), Keyframe(1, -40)]}))
    layer = _layer([_line(boxes=[box])])
    before, after = _frame(layer, 0.0), _frame(layer, 1.0)
    assert _where(before, BLUE)[1].min() - _where(after, BLUE)[1].min() == 40
    assert np.array_equal(_where(before, RED), _where(after, RED))


@needs_fonts
def test_a_box_fades_and_is_clipped_by_its_animation():
    faded = BoxLayer([BLUE], animation=Animation({"opacity": [Keyframe(0, 0.5)]}))
    clipped = BoxLayer([BLUE], animation=Animation({"clip_x1": [Keyframe(0, 0.5)], "clip_x2": [Keyframe(0, 0.5)]}))
    full = _where(_frame(_layer([_line(boxes=[BoxLayer([BLUE])])])), BLUE)[0]
    half = _where(_frame(_layer([_line(boxes=[clipped])])), BLUE)[0]
    assert half.max() == pytest.approx((full.min() + full.max()) / 2, abs=1.5)
    assert _frame(_layer([_line(boxes=[faded])]))[..., 2].max() == pytest.approx(128, abs=2)


@needs_fonts
@pytest.mark.parametrize("unit, moved", [("char", 1), ("word", 2), ("line", 4)])
def test_a_unit_holds_the_letters_of_its_level(unit, moved):
    """Only the first unit of the selector moves: one letter, one word or the whole line."""
    animator = _animator(unit, dy=[(0, -70)])
    animator.selector.end = [Keyframe(0, 1 / {"char": 5, "word": 2, "line": 1}[unit])]
    rest = _frame(_layer([_line()]))
    got = _frame(_layer([_line()], [animator]))
    ys = _where(rest, RED)[1]
    raised = (_where(got, RED)[1] < ys.min()).sum()
    assert raised / len(ys) == pytest.approx(moved / 4, abs=0.02)


@needs_fonts
def test_stagger_delays_each_unit():
    animator = _animator("char", stagger=0.5, opacity=[(0, 0), (0.01, 1)])
    layer = _layer([_line()], [animator])
    counts = [len(_where(_frame(layer, t), RED)[0]) for t in (0.1, 0.6, 1.6, 2.1)]
    assert np.array(counts) / counts[-1] == pytest.approx([0.25, 0.5, 0.75, 1.0], abs=0.02)


@needs_fonts
def test_color_mix_reaches_every_layer():
    def layers(color):
        return [GlyphLayer(fills=[color], shadows=[TextShadow(0.3, 0, 0, color)], z=0)]

    line = TitleLine("II", "anton", layers(RED), alt_layers=layers(BLUE))
    mixed = _frame(_layer([line], [_animator("char", color_mix=[(0, 1)])]))
    assert np.array_equal(mixed, _frame(_layer([replace(line, layers=layers(BLUE))])))
    assert len(_where(mixed, RED)[0]) == 0


@needs_fonts
def test_box_opacity_lays_the_second_colour_under_the_unit():
    line = _line("I", unit_box_color=GREEN)
    plain = _frame(_layer([line]))
    boxed = _frame(_layer([line], [_animator("char", box_opacity=[(0, 1)])]))
    xs, ys = _where(boxed, GREEN)
    assert len(_where(plain, GREEN)[0]) == 0
    # The unit box is the letter's, so it stands around the ink.
    assert xs.min() <= _where(boxed, RED)[0].min() and ys.min() < _where(boxed, RED)[1].min()


@needs_fonts
def test_an_animated_unit_keeps_its_negative_layers_inside():
    """As CSS: a transformed element is a stacking context, so it covers the letter before it."""
    under = GlyphLayer(fills=[BLUE], shadows=[TextShadow(-0.25, 0, 0, BLUE)], z=-1, padding=None)
    line = TitleLine("II", "anton", [under, GlyphLayer(fills=[RED])])
    still = _frame(_layer([line]))
    animated = _frame(_layer([line], [_animator("char", dy=[(0, 0)])]))
    assert len(_where(animated, RED)[0]) < len(_where(still, RED)[0])


@needs_fonts
def test_nothing_is_cut_by_the_surface():
    """Shadows, blur and a thrown unit leave the line box: the raster grows with them."""
    layer = _layer(
        [_line("I", color="#ffffff", filters=[])],
        [_animator("char", dx=[(0, -150)], blur=[(0, 6)], shadow_x=[(0, 60)], shadow_opacity=[(0, 1)],
                   shadow_color=[])],
    )
    layer.content.animators[0].shadow_color = "#ffffff"
    alpha = rasterizer.rasterize(layer, W, H, 0.0).image.toarray()[..., 3]
    border = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    assert alpha.max() > 0 and border.max() == 0


@needs_fonts
def test_a_still_title_is_rasterized_once():
    layer = _layer([_line(boxes=[BoxLayer([BLUE])])])
    before = dict(cache.cache().hits)
    for k in range(5):
        _frame(layer, k / 30)
    assert cache.cache().hits.get("title_stacked", 0) - before.get("title_stacked", 0) == 4


@needs_fonts
def test_the_cache_follows_an_animated_child_box():
    moving = BoxLayer([BLUE], width=0.2, right=None, animation=Animation({"dx": [Keyframe(0, 0), Keyframe(1, 30)]}))
    layer = _layer([_line(boxes=[BoxLayer(children=[moving])])])
    assert not np.array_equal(_frame(layer, 0.0), _frame(layer, 1.0))


@needs_fonts
def test_the_backdrop_blur_follows_the_layer():
    box = BoxLayer(backdrop_blur=0.4)
    stripes = [
        Layer(id=f"s{i}", kind="title", z=-1, start=0, end=9, x=i * 2, y=0, width=1, height=100,
              content=render.SolidContent(render.Style(render.SolidFill("#ffffff"))))
        for i in range(50)
    ]
    line = _line("II", color="#ffffff00", boxes=[box])
    moved = _layer([line], transform=Transform(dy=-60))
    frame = render_frame(Scene(W, H, 30, 9.0, [*stripes, moved]), 0.0).toarray(colorType=render.RGBA)[..., 0]
    sharp = [np.abs(np.diff(frame[y, 190:210].astype(int))).max() for y in (40, 100)]
    assert sharp[0] < 100 < sharp[1]


@needs_fonts
def test_a_settled_entrance_is_rasterized_once():
    layer = _layer([_line()], [_animator("char", stagger=0.1, dy=[(0, 40), (0.5, 0)])])
    moving = [_frame(layer, k / 10) for k in (0, 3)]
    before = cache.cache().hits.get("title_stacked", 0)
    settled = [_frame(layer, t) for t in (1.0, 2.0, 3.0)]
    assert cache.cache().hits.get("title_stacked", 0) - before == 2
    assert not np.array_equal(*moving) and np.array_equal(settled[0], settled[2])
