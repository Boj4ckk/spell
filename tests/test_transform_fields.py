"""Every `Transform` field must move or repaint a layer on its own, and a group likewise.

A field added to `Transform` without a case here fails `test_every_field_has_a_case`.
"""

from dataclasses import fields

import numpy as np
import pytest

from spell.render.compositor import render_frame
from spell.scene import (
    GradientFill,
    GroupContent,
    Layer,
    Scene,
    SolidContent,
    SolidFill,
    Style,
    Transform,
)

# field -> (other fields it needs to have an effect, value)
_SHADOW = {"shadow_x": 12.0, "shadow_opacity": 1.0}
CASES = {
    "anchor_x": ({"rotation": 30.0}, 0.0),
    "anchor_y": ({"rotation": 30.0}, 0.0),
    "scale_x": ({}, 1.5),
    "scale_y": ({}, 1.5),
    "dx": ({}, 10.0),
    "dy": ({}, 10.0),
    "rotation": ({}, 30.0),
    "skew_x": ({}, 20.0),
    "skew_y": ({}, 20.0),
    "rotate_x": ({}, 50.0),
    "rotate_y": ({}, 50.0),
    "perspective": ({"rotate_y": 50.0}, 200.0),
    "opacity": ({}, 0.5),
    "blur": ({}, 3.0),
    "brightness": ({}, 0.5),
    "saturate": ({}, 0.0),
    "hue_rotate": ({}, 90.0),
    "shadow_x": ({"shadow_opacity": 1.0}, 12.0),
    "shadow_y": ({"shadow_opacity": 1.0}, 12.0),
    "shadow_blur": (_SHADOW, 4.0),
    "shadow_opacity": ({"shadow_x": 12.0}, 1.0),
    "shadow_color": (_SHADOW, "#ff0000"),
    "clip_circle": ({}, 0.2),
    **{f"clip_{axis}{i}": ({}, 0.3) for i in range(4) for axis in "xy"},
}
# Read by text units only: a layer or a group has no `alt_fill` to mix or box with.
TEXT_UNIT_ONLY = {"color_mix", "box_opacity"}


def test_every_field_has_a_case():
    assert set(CASES) | TEXT_UNIT_ONLY == {f.name for f in fields(Transform)}


def _frame(transform: Transform, grouped: bool) -> np.ndarray:
    box = dict(x=20.0, y=30.0, width=50.0, height=30.0)
    fill = GradientFill([(0.0, "#c03020"), (1.0, "#2060c0")], 30.0)
    layer = Layer(id="s", kind="solid", z=1, start=0.0, end=1.0, content=SolidContent(style=Style(fill)), **box)
    if grouped:
        layer = Layer(id="g", kind="group", z=1, start=0.0, end=1.0, content=GroupContent([layer]), **box)
    layer.transform = transform
    back = Layer(id="b", kind="solid", z=0, start=0.0, end=1.0, x=0.0, y=0.0, width=100.0, height=100.0,
                 content=SolidContent(style=Style(SolidFill("#ffffff"))))
    return render_frame(Scene(200, 200, 30, 1.0, [back, layer]), 0.0).toarray()


@pytest.mark.parametrize("grouped", [False, True], ids=["layer", "group"])
@pytest.mark.parametrize("name", CASES)
def test_field_alone_changes_the_frame(name, grouped):
    base, value = CASES[name]
    before = _frame(Transform(**base), grouped)
    after = _frame(Transform(**base, **{name: value}), grouped)
    assert not np.array_equal(before, after), f"`{name}` changed no pixel"
