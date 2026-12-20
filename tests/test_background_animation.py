"""A background must be able to carry its OWN animation.

The editor's catalogue animates the background apart from the text in 29 of its
113 effects: the ribbon slides in while the words stay put. `Background` already
carries its own static `transform` for exactly that reason - the background is
an object, not a decoration of the layer - but it had no clock, so
`Layer.animation` could only move BOTH together.

This file is FROZEN: a red case is fixed in the engine, never here.
"""

import os

import skia

from spell.render.rasterizer import rasterize
from spell.scene import (
    Animation,
    Background,
    Keyframe,
    Layer,
    SolidFill,
    Style,
    TitleContent,
)
from tests.font_guard import needs_fonts

BLANC = SolidFill(color="#ffffff")
BLEU = SolidFill(color="#1b6ef3")


def _layer(animation: Animation | None, layer_animation: Animation | None = None) -> Layer:
    from spell.text.registry import set_fonts_dir

    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    return Layer(
        id="t", kind="title", z=0, start=0.0, end=2.0,
        x=10.0, y=40.0, width=80.0, height=20.0, animation=layer_animation,
        content=TitleContent(
            text="FOND", font_id="anton", font_size=6.0, style=Style(fill=BLANC),
            background=Background(style=Style(fill=BLEU), radius=0.1, mode="block",
                                  animation=animation),
        ),
    )


def _bleu_bbox(raster) -> skia.Rect:
    """The bounding box of the blue background's pixels."""
    import numpy as np

    # `toarray()` hands back the NATIVE order, which is BGRA here: without the
    # explicit colour type the probe reads the wrong channel and finds nothing.
    a = raster.image.toarray(colorType=skia.kRGBA_8888_ColorType)
    # The fill is the only strongly blue thing in the frame.
    bleu = (a[:, :, 2] > 120) & (a[:, :, 0] < 90)
    ys, xs = np.nonzero(bleu)
    assert ys.size, "no background pixel found: the probe itself is wrong"
    return skia.Rect.MakeLTRB(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))


@needs_fonts
def test_background_animation_moves_the_background_over_time():
    anim = Animation(tracks={"scale_x": [Keyframe(0.0, 1.0), Keyframe(1.0, 2.0)]})
    debut = _bleu_bbox(rasterize(_layer(anim), 720, 1280, t=0.0))
    fin = _bleu_bbox(rasterize(_layer(anim), 720, 1280, t=1.0))
    assert fin.width() > debut.width() * 1.6, (
        f"the background did not widen: {debut.width()} then {fin.width()}"
    )


@needs_fonts
def test_background_animation_leaves_the_text_alone():
    """Only the background moves: that is the whole point of the field."""
    import numpy as np

    anim = Animation(tracks={"dx": [Keyframe(0.0, 0.0), Keyframe(1.0, 60.0)]})
    def blanc(a):
        return (a[:, :, 0] > 200) & (a[:, :, 1] > 200) & (a[:, :, 2] > 200)

    rgba = skia.kRGBA_8888_ColorType
    a0 = rasterize(_layer(anim), 720, 1280, t=0.0).image.toarray(colorType=rgba)
    a1 = rasterize(_layer(anim), 720, 1280, t=1.0).image.toarray(colorType=rgba)
    ys0, xs0 = np.nonzero(blanc(a0))
    ys1, xs1 = np.nonzero(blanc(a1))
    assert xs0.size and xs1.size, "no text pixel found: the probe itself is wrong"
    assert abs(float(xs0.mean()) - float(xs1.mean())) < 1.5, (
        "the text moved with the background"
    )


@needs_fonts
def test_no_background_animation_is_static():
    """Without the field, nothing changes with time: the existing behaviour."""
    import numpy as np

    a0 = rasterize(_layer(None), 720, 1280, t=0.0).image.toarray()
    a1 = rasterize(_layer(None), 720, 1280, t=1.0).image.toarray()
    assert np.array_equal(a0, a1)


@needs_fonts
def test_background_animation_is_in_the_cache_key():
    """Two instants that paint differently must not share a cache entry.

    `cache.py` says the key is a CONTRACT and must be EXHAUSTIVE: if two distinct
    states can yield the same key, the wrong image is shown and nothing raises.
    """
    from spell.render.cache import _token

    anim = Animation(tracks={"scale_x": [Keyframe(0.0, 1.0), Keyframe(1.0, 2.0)]})
    couche = _layer(anim)
    a = _token(couche, 720.0, 1280.0, 0.0, 1.0)
    b = _token(couche, 720.0, 1280.0, 1.0, 1.0)
    assert a != b, "the same key for two different images"
