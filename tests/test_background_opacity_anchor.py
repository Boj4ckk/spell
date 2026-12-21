"""A background honours the opacity and anchor of its transform, static or animated.

Opacity is that of the shape as a whole, shadows included; the anchor is a fraction of the shape.
"""

import os

import numpy as np
import pytest
import skia

from spell.render.rasterizer import rasterize
from spell.scene import (
    Animation,
    Background,
    Keyframe,
    Layer,
    Shadow,
    SolidFill,
    Style,
    TextAnimator,
    RangeSelector,
    TitleContent,
    Transform,
)
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts

W, H = 800, 800
BOX_W, BOX_H = 320, 80


def _raster(background=None, t=0.0, **content):
    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    layer = Layer(
        id="t", kind="title", z=0, start=0.0, end=2.0,
        x=10.0, y=10.0, width=BOX_W / W * 100, height=BOX_H / H * 100,
        content=TitleContent(**{
            "text": "", "font_id": "anton", "font_size": 6.0, "style": Style(SolidFill("#ffffff")),
            "background": background, **content,
        }),
    )
    return rasterize(layer, W, H, t)


def _alpha(raster) -> np.ndarray:
    return raster.image.toarray(colorType=skia.kRGBA_8888_ColorType)[:, :, 3].astype(int)


def _extent(raster) -> tuple[int, int, int, int]:
    """Return `(left, top, right, bottom)` of the painted pixels, in layer-box coordinates."""
    ys, xs = np.nonzero(_alpha(raster) > 127)
    pad = raster.anchor_x
    return xs.min() - pad, ys.min() - pad, xs.max() + 1 - pad, ys.max() + 1 - pad


def _background(transform=None, tracks=None, shadows=(), **extra):
    return Background(
        Style(SolidFill("#1b6ef3"), shadows=list(shadows)), radius=0.0, transform=transform,
        animation=None if tracks is None else Animation(
            {name: [Keyframe(time, value) for time, value in keys] for name, keys in tracks.items()}
        ), **extra,
    )


SHADOW = Shadow(1.0, 1.0, 0.0, SolidFill("#000000"))


@needs_fonts
@pytest.mark.parametrize("background", [
    _background(transform=Transform(opacity=0.5), shadows=[SHADOW]),
    _background(tracks={"opacity": [(0.0, 0.5)]}, shadows=[SHADOW]),
    _background(transform=Transform(opacity=0.5, blur=2.0), shadows=[SHADOW]),
    _background(tracks={"opacity": [(0.0, 0.5)], "blur": [(0.0, 2.0)]}, shadows=[SHADOW]),
], ids=["static", "animated", "static-filtered", "animated-filtered"])
def test_opacity_fades_the_shape_and_its_shadow_as_one(background):
    transform = background.transform
    opaque = Background(background.style, radius=0.0)
    if (transform and transform.blur) or (background.animation and "blur" in background.animation.tracks):
        opaque.transform = Transform(blur=2.0)
    full, half = _alpha(_raster(opaque)), _alpha(_raster(background))
    assert full.shape == half.shape
    assert np.abs(half - full * 0.5).max() <= 1.0


@needs_fonts
def test_opacity_track_changes_over_time():
    background = _background(tracks={"opacity": [(0.0, 0.0), (1.0, 1.0)]})
    assert _alpha(_raster(background, 0.0)).max() == 0
    assert _alpha(_raster(background, 0.5)).max() == pytest.approx(128, abs=1)
    assert _alpha(_raster(background, 1.0)).max() == 255


@needs_fonts
@pytest.mark.parametrize("background", [
    _background(transform=Transform(anchor_x=0.0, anchor_y=1.0, scale_x=0.5, scale_y=0.5)),
    _background(tracks={"anchor_x": [(0.0, 0.0)], "anchor_y": [(0.0, 1.0)],
                        "scale_x": [(0.0, 0.5)], "scale_y": [(0.0, 0.5)]}),
    _background(transform=Transform(anchor_x=0.0, anchor_y=1.0),
                tracks={"scale_x": [(0.0, 0.5)], "scale_y": [(0.0, 0.5)]}),
    _background(transform=Transform(anchor_x=0.0, anchor_y=1.0, scale_x=0.5, scale_y=0.5, blur=0.01)),
], ids=["static", "animated", "static-anchor", "filtered"])
def test_anchor_is_a_fraction_of_the_shape(background):
    assert _extent(_raster(background)) == (0, BOX_H // 2, BOX_W // 2, BOX_H)


@needs_fonts
@pytest.mark.parametrize("tracks,transform,expected", [
    ({"rotation": [(0.0, 90.0)]}, Transform(anchor_x=0.0, anchor_y=0.0), (-BOX_H, 0, 0, BOX_W)),
    ({"anchor_x": [(0.0, 1.0)], "scale_x": [(0.0, 2.0)]}, None, (-BOX_W, 0, BOX_W, BOX_H)),
    ({"scale_x": [(0.0, 1.0)]}, Transform(anchor_x=0.0, scale_x=3.0), (0, 0, BOX_W, BOX_H)),
    ({"dx": [(0.0, 0.0)]}, Transform(anchor_x=0.0, scale_x=3.0), (0, 0, 3 * BOX_W, BOX_H)),
], ids=["rotate-about-corner", "scale-about-edge", "track-over-static", "static-under-track"])
def test_off_centre_pivot_is_never_clipped(tracks, transform, expected):
    assert _extent(_raster(_background(transform=transform, tracks=tracks))) == expected


# ── shear excursion ──


@needs_fonts
@pytest.mark.parametrize("name", ["skew_x", "skew_y"])
def test_animated_background_shear_is_never_clipped(name):
    raster = _raster(_background(tracks={name: [(0.0, 45.0)]}))
    area = int((_alpha(raster) > 127).sum())
    assert area == pytest.approx(BOX_W * BOX_H, rel=0.02)


@needs_fonts
@pytest.mark.parametrize("name", ["skew_x", "skew_y"])
def test_unit_shear_is_never_clipped(name):
    """The same title on a much roomier surface paints no more ink."""
    shear = TextAnimator(RangeSelector(unit="line"), tracks={name: [Keyframe(0.0, 60.0)]})
    # Selects no unit: it only widens the margin.
    room = TextAnimator(RangeSelector(end=[Keyframe(0.0, 0.0)]),
                        tracks={"dx": [Keyframe(0.0, 600.0)], "dy": [Keyframe(0.0, 600.0)]})

    def ink(*animators):
        return _alpha(_raster(text="MMMMMMMM", font_size=10.0, animators=list(animators))).sum()

    assert ink(shear) == pytest.approx(ink(shear, room), rel=1e-4)
