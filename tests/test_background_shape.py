"""A background's polygon must resolve to the pixels CSS resolves it to.

Every shape in the title catalogue is a POLYGON - 15 distinct ones, 4 to 26
vertices, no curve - written in CSS as `clip-path: polygon(...)` with vertices
mixing percentages and ems, sometimes in a `calc()`. So a vertex is four
numbers, and this needs no path parser and no 9-slice.

What could be wrong silently is what each unit resolves AGAINST. Measured in
Chromium on an 856x115 box at font-size 76.8: a percentage resolves against the
box dimension OF ITS OWN AXIS (50% in x painted to 428 px, 50% in y to 57.5 px)
while an em resolves against the FONT SIZE on both axes (1em painted to 76.8 px
either way). `fixtures_shape_css.json` freezes that.

A red case is fixed in the engine, never here.
"""

import json
from pathlib import Path

import pytest


def _plat(points) -> list[float]:
    """Flatten [(x, y), ...] to [x, y, ...]: `pytest.approx` has no nested form."""
    return [float(c) for point in points for c in point]


FIXTURE = json.loads((Path(__file__).parent / "fixtures_shape_css.json").read_text("utf-8"))


@pytest.mark.parametrize("cas", FIXTURE["cas"], ids=lambda c: c["nom"])
def test_vertices_resolve_like_css(cas):
    import skia

    from spell.render.rasterizer import shape_points
    from spell.scene.style import Vertex

    rect = skia.Rect.MakeWH(FIXTURE["box_w"], FIXTURE["box_h"])
    shape = [Vertex(**v) for v in cas["sommets"]]
    got = shape_points(shape, rect, FIXTURE["font_px"])
    # Flattened: `pytest.approx` refuses a nested structure, and comparing the
    # pairs one by one would stop at the first bad vertex instead of showing
    # the whole shape.
    assert _plat(got) == pytest.approx(_plat(cas["pixels"]), abs=FIXTURE["tolerance"]), (
        f"{cas['nom']}: CSS resolves to {cas['pixels']}, the engine to {[list(p) for p in got]}"
    )


def test_shape_follows_the_rect_it_is_given():
    """The polygon is resolved against the rect it is handed, not the layer box.

    `block`, `line` and `word` backgrounds hug the ink, so each shape must be
    built on ITS rect: a chamfer on a short line is cut from that line's box.
    """
    import skia

    from spell.render.rasterizer import shape_points
    from spell.scene.style import Vertex

    carre = [Vertex(x_pct=0.0, x_em=0.0, y_pct=0.0, y_em=0.0),
             Vertex(x_pct=1.0, x_em=0.0, y_pct=1.0, y_em=0.0)]
    decale = shape_points(carre, skia.Rect.MakeXYWH(100.0, 50.0, 200.0, 40.0), 10.0)
    assert _plat(decale) == pytest.approx([100.0, 50.0, 300.0, 90.0])
