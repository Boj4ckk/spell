"""An animated background must not be clipped by the surface when it leaves the box."""

import os

from spell.render.cache import _token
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


def _layer(animation: Animation) -> Layer:
    from spell.text.registry import set_fonts_dir

    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    return Layer(
        id="t", kind="title", z=0, start=1.0, end=3.0,
        x=10.0, y=40.0, width=80.0, height=20.0,
        content=TitleContent(
            text="FOND", font_id="anton", font_size=6.0,
            style=Style(fill=SolidFill(color="#ffffff")),
            background=Background(
                style=Style(fill=SolidFill(color="#1b6ef3")), mode="box", animation=animation,
            ),
        ),
    )


@needs_fonts
def test_surface_margin_covers_the_background_excursion():
    anim = Animation(tracks={"scale_x": [Keyframe(0.0, 1.0), Keyframe(1.0, 1.5)]})
    start = rasterize(_layer(anim), 720, 1280, t=1.0)
    end = rasterize(_layer(anim), 720, 1280, t=2.0)
    assert start.image.width() == end.image.width(), "surface size depends on the instant"
    assert end.image.width() >= 0.8 * 720 * 1.5, "the widened background was clipped"


@needs_fonts
def test_cache_key_follows_the_layer_clock_and_holds_when_still():
    anim = Animation(tracks={"dx": [Keyframe(0.0, 0.0), Keyframe(1.0, 50.0)]})
    layer = _layer(anim)
    assert _token(layer, 720.0, 1280.0, 1.0, 1.0) != _token(layer, 720.0, 1280.0, 1.5, 1.0)
    assert _token(layer, 720.0, 1280.0, 2.0, 1.0) == _token(layer, 720.0, 1280.0, 2.5, 1.0)
