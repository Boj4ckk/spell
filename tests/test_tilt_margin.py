"""A box tilted on both axes without perspective shears past its own rect: the surface must hold it."""

import numpy as np
import pytest

from spell.render import rasterizer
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


@needs_fonts
@pytest.mark.parametrize("angles", [(45, 45), (-60, 45)])
def test_background_tilted_on_both_axes_is_not_cut(angles):
    animation = Animation({"rotate_x": [Keyframe(0.0, angles[0])], "rotate_y": [Keyframe(0.0, angles[1])]})
    layer = Layer(
        id="t", kind="title", z=0, start=0.0, end=1.0, x=0.0, y=0.0, width=40.0, height=40.0,
        content=TitleContent(
            text="", font_id="anton", font_size=1.0, style=Style(SolidFill("#ffffff", 0.0)),
            background=Background(Style(SolidFill("#ff0000")), radius=0.0, animation=animation),
        ),
    )
    raster = rasterizer.rasterize(layer, 1000, 1000)
    alpha = raster.image.toarray()[..., 3]
    # The sheared square keeps its area times |cos a cos b|: nothing was cut off.
    expected = 400 * 400 * abs(np.cos(np.radians(angles[0])) * np.cos(np.radians(angles[1])))
    assert alpha.sum() / 255 == pytest.approx(expected, rel=0.005)
