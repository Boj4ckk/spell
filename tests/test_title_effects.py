"""What the new animatable properties promise beyond the look of one box: units, stagger, margins, cache."""

import os

import numpy as np
import pytest
import skia

from spell.render.cache import rasterize_cached
from spell.render.compositor import render_frame
from spell.render.rasterizer import rasterize
from spell.scene import (
    Animation,
    Background,
    GradientFill,
    GroupContent,
    Keyframe,
    Layer,
    RangeSelector,
    Scene,
    SolidContent,
    SolidFill,
    Stroke,
    Style,
    TextAnimator,
    TitleContent,
    Transform,
)
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts

W, H = 600, 600
RGBA = skia.kRGBA_8888_ColorType


def _const(values):
    return {name: [Keyframe(0.0, value)] for name, value in values.items()}


def _title(text="HIM", animators=(), *, width=80.0, height=30.0, size=12.0, style=None,
           background=None, transform=None, animation=None) -> Layer:
    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    return Layer(
        id="t", kind="title", z=0, start=0.0, end=2.0,
        x=(100 - width) / 2, y=(100 - height) / 2, width=width, height=height,
        content=TitleContent(
            text=text, font_id="anton", font_size=size,
            style=style or Style(fill=SolidFill("#ffffff")),
            animators=list(animators), background=background,
        ),
        transform=transform or Transform(), animation=animation,
    )


def _animator(values=None, *, tracks=None, unit="char", **kwargs):
    return TextAnimator(selector=RangeSelector(unit=unit), tracks=tracks or _const(values or {}), **kwargs)


def _pixels(layer, t=0.0):
    return rasterize(layer, W, H, t=t).image.toarray(colorType=RGBA).astype(int)


def _frame(layer, t=0.0):
    return render_frame(Scene(W, H, 30, 2.0, layers=[layer]), t).toarray(colorType=RGBA).astype(int)


def _columns(pixels):
    """Horizontal spans of the separate ink blobs."""
    used = np.concatenate(([False], (pixels[:, :, 3] > 127).any(axis=0), [False]))
    edges = np.flatnonzero(used[1:] != used[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


# ── unit effects are the layer effects ──

UNIT_EFFECTS = {
    "blur": {"blur": 7.0},
    "hue": {"hue_rotate": 120.0, "saturate": 1.4, "brightness": 0.7},
    "shadow": {"shadow_x": 30.0, "shadow_y": 40.0, "shadow_blur": 5.0, "shadow_opacity": 0.8},
    "faded_shadow": {"opacity": 0.5, "shadow_x": 6.0, "shadow_y": 8.0, "shadow_opacity": 1.0},
    "clip": {"clip_circle": 0.4},
    "quad": {"clip_x0": 0.3, "clip_y0": 0.1, "clip_x1": 0.9, "clip_y1": 0.0,
             "clip_x2": 1.0, "clip_y2": 0.8, "clip_x3": 0.1, "clip_y3": 0.9},
}


@needs_fonts
@pytest.mark.parametrize("values", UNIT_EFFECTS.values(), ids=UNIT_EFFECTS)
def test_a_line_unit_renders_like_the_same_effect_on_the_layer(values):
    """One line whose box IS the layer box: the unit path and the layer path must agree."""
    style = Style(fill=SolidFill("#e06030"))
    height = 1.5 * 12.0  # one line-height: the layer box is the line box
    boxed = _pixels(_title(
        style=Style(fill=SolidFill("#e06030"), alt_fill=SolidFill("#00ff00")), height=height,
        animators=[_animator({"box_opacity": 1.0}, unit="line", box="box")]))
    width = _columns(boxed)[0]
    fitted = (width[1] - width[0]) / W * 100
    # A shadow that shows on the black frame the scene composites onto.
    color = "#3060ff"
    unit = _frame(_title(style=style, height=height, width=fitted,
                         animators=[_animator(values, unit="line", box="box", shadow_color=color)]))
    layer = _frame(_title(style=style, height=height, width=fitted,
                          transform=Transform(**values, shadow_color=color)))
    plain = _frame(_title(style=style, height=height, width=fitted))
    assert np.abs(layer - plain).max() > 40, "the effect does nothing"
    error = np.abs(unit - layer)
    assert error.mean() < 0.15 and np.percentile(error, 99.9) <= 24, (error.mean(), error.max())


@needs_fonts
def test_a_unit_clip_uses_the_ink_box_by_default():
    half = {"clip_x0": 0.0, "clip_y0": 0.0, "clip_x1": 0.5, "clip_y1": 0.0,
            "clip_x2": 0.5, "clip_y2": 1.0, "clip_x3": 0.0, "clip_y3": 1.0}
    full = _columns(_pixels(_title("H", [_animator({})])))[0]
    cut = _columns(_pixels(_title("H", [_animator(half)])))[-1]
    assert cut[1] - cut[0] == pytest.approx((full[1] - full[0]) / 2, abs=2)


# ── stagger ──


def _slide(stagger):
    return _animator(tracks={"dy": [Keyframe(0.0, 0.0), Keyframe(1.0, 100.0)]},
                     unit="char_no_space", stagger=stagger)


def _tops(layer, t):
    pixels = _pixels(layer, t)
    return [int(np.flatnonzero((pixels[:, a:b, 3] > 127).any(axis=1))[0]) for a, b in _columns(pixels)]


@needs_fonts
@pytest.mark.parametrize("stagger,expected", [(0.25, [100, 75, 50]), (-0.25, [50, 75, 100])])
def test_unit_i_reads_its_tracks_i_staggers_late(stagger, expected):
    t = 1.0 if stagger > 0 else 0.5
    layer = _title("I I I", [_slide(stagger)], height=60.0)
    rest = _tops(_title("I I I", [_slide(stagger)], height=60.0), -1.0)
    assert [b - a for a, b in zip(rest, _tops(layer, t))] == pytest.approx(expected, abs=1)


# ── surface margins ──


def _edge_alpha(pixels):
    return max(pixels[0, :, 3].max(), pixels[-1, :, 3].max(), pixels[:, 0, 3].max(), pixels[:, -1, 3].max())


TIGHT = {"width": 30.0, "height": 18.0}
WIDE = {
    "blur": {"blur": 25.0},
    "shadow": {"shadow_x": 90.0, "shadow_y": -70.0, "shadow_blur": 10.0, "shadow_opacity": 1.0},
    "scaled_shadow": {"scale_x": 2.0, "scale_y": 2.0, "shadow_y": 60.0, "shadow_opacity": 1.0},
    "edge_anchor": {"anchor_x": 0.0, "anchor_y": 1.0, "scale_x": 2.5, "scale_y": 2.5, "rotation": 40.0},
    "skew_blur": {"skew_x": 55.0, "blur": 3.0},
}


@needs_fonts
@pytest.mark.parametrize("values", WIDE.values(), ids=WIDE)
def test_unit_effects_are_never_truncated(values):
    pixels = _pixels(_title("HIM", [_animator(values, unit="word", box="box")], **TIGHT))
    assert pixels[:, :, 3].max() > 0
    assert _edge_alpha(pixels) <= 1


def _background(animation=None, transform=None):
    return Background(style=Style(fill=SolidFill("#1b6ef3")), mode="box", radius=0.0,
                      animation=animation, transform=transform)


@needs_fonts
@pytest.mark.parametrize("how", ["animation", "transform"])
def test_background_effects_are_applied_and_never_truncated(how):
    values = {"blur": 12.0, "shadow_x": 60.0, "shadow_opacity": 1.0}
    background = (_background(animation=Animation(tracks=_const(values))) if how == "animation"
                  else _background(transform=Transform(**values)))
    pixels = _pixels(_title(" ", background=background, **TIGHT))
    plain = _pixels(_title(" ", background=_background(), **TIGHT))
    assert pixels.shape[0] > plain.shape[0] + 50
    assert _edge_alpha(pixels) <= 1
    assert pixels[:, :, 3].max() > 200


@needs_fonts
def test_background_clip_cuts_the_background_only():
    animation = Animation(tracks=_const({"clip_circle": 0.0}))
    pixels = _pixels(_title("HIM", background=_background(animation=animation)))
    text = _pixels(_title("HIM"))
    spare = (pixels.shape[0] - text.shape[0]) // 2
    np.testing.assert_array_equal(pixels[spare:pixels.shape[0] - spare, spare:pixels.shape[1] - spare], text)


@needs_fonts
def test_an_animated_background_effect_is_not_served_stale():
    animation = Animation(tracks={"blur": [Keyframe(0.0, 0.0), Keyframe(1.0, 12.0)]})
    layer = _title("HIM", background=_background(animation=animation))
    first = rasterize_cached(layer, W, H, 0.0).image.toarray()
    last = rasterize_cached(layer, W, H, 1.0).image.toarray()
    assert not np.array_equal(first, last)


@needs_fonts
def test_box_opacity_alone_stays_behind_the_letters_and_fades():
    style = Style(fill=SolidFill("#ffffff"), alt_fill=SolidFill("#ff0000"))
    pixels = _pixels(_title("H", [_animator({"box_opacity": 0.5}, box="box")], style=style))
    assert (pixels[:, :, :3] == 255).all(axis=2).any(), "the letter must stay on top of its box"
    alphas = pixels[:, :, 3][(pixels[:, :, 0] > 200) & (pixels[:, :, 1] < 20)]
    assert alphas.size and abs(int(np.median(alphas)) - 128) <= 2


@needs_fonts
def test_box_of_a_word_is_painted_once_under_a_letter_animator():
    style = Style(fill=SolidFill("#ffffff", 0.0), alt_fill=SolidFill("#ff0000"))
    word = _animator({"box_opacity": 0.5}, unit="word", box="box")
    letters = _animator({}, unit="char")
    pixels = _pixels(_title("HIM", [word, letters], style=style))
    assert pixels[:, :, 3].max() == pytest.approx(128, abs=2)


@needs_fonts
def test_colour_mix_interpolates_from_a_gradient_and_leaves_the_stroke():
    style = Style(
        fill=GradientFill(stops=[(0.0, "#ff0000"), (1.0, "#ffff00")]),
        alt_fill=SolidFill("#0000ff"), strokes=[Stroke(0.6, SolidFill("#00ff00"))],
    )
    ends = [_pixels(_title("H", [_animator({"color_mix": m})], style=style)) for m in (0.0, 0.4, 1.0)]
    solid = (ends[0][:, :, 3] == 255) & (ends[2][:, :, 3] == 255)
    expected = 0.6 * ends[0] + 0.4 * ends[2]
    assert np.abs(ends[1] - expected)[solid].max() <= 2
    assert np.abs(ends[0] - ends[2])[solid].max() > 200


@needs_fonts
def test_shadow_colour_comes_with_the_animation():
    values = _const({"shadow_x": 40.0, "shadow_opacity": 1.0})
    for layer in (
        _title("H", [_animator(tracks=values, shadow_color="#ff0000")]),
        _title("H", background=Background(
            style=Style(fill=SolidFill("#ffffff")), mode="block",
            animation=Animation(tracks=values, shadow_color="#ff0000"))),
    ):
        pixels = _pixels(layer)
        assert ((pixels[:, :, 0] > 200) & (pixels[:, :, 1] < 30) & (pixels[:, :, 3] > 200)).any()
    layered = _frame(_title("H", animation=Animation(tracks=values, shadow_color="#ff0000")))
    assert ((layered[:, :, 0] > 200) & (layered[:, :, 1] < 30)).any()


def test_a_group_takes_the_effect_as_one_picture():
    def solid(x):
        return Layer(id=f"s{x}", kind="solid", z=0, start=0.0, end=2.0, x=x, y=40.0, width=20.0, height=20.0,
                     content=SolidContent(style=Style(fill=SolidFill("#ffffff"))))

    group = Layer(id="g", kind="group", z=0, start=0.0, end=2.0, x=0.0, y=0.0, width=100.0, height=100.0,
                  content=GroupContent(children=[solid(30.0), solid(50.0)]), transform=Transform(blur=8.0))
    frame = _frame(group)
    assert 0 < frame[300, 175, 0] < 255, "the group edge is not blurred"
    assert frame[300, 300, 0] >= 254, "the seam between children blurred separately"
