"""The surface margin must follow the geometry the background is really drawn with.

A polygon or a transform can leave the layer box. `_required_pad` has to measure the
FINAL path, otherwise the shape is cropped silently at the surface border.
"""

import dataclasses

import skia

from spell import build
from spell.render.rasterizer import _background_paths, rasterize
from spell.scene import SolidFill, Style, Transform
from spell.scene.style import Background, GradientFill, Vertex

from .font_guard import needs_fonts


def _layer(background: Background):
    return build.title(
        "HI", at=(10, 40, 30, 10), size=10, font="anton", end=1.0, background=background
    )


def _plain() -> Background:
    return Background(style=Style(fill=SolidFill("#FF0000")))


def _surface_grows(background: Background) -> bool:
    raster = rasterize(_layer(background), 600, 800, t=0.5)
    return raster.anchor_x > 0


def _edges_are_clear(background: Background) -> bool:
    alpha = rasterize(_layer(background), 600, 800, t=0.5).image.toarray()[..., 3]
    edges = [alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]]
    return all(int(edge.max()) == 0 for edge in edges)


@needs_fonts
def test_plain_box_needs_no_margin() -> None:
    assert not _surface_grows(_plain()), "a box background fits its layer: no margin expected"


@needs_fonts
def test_polygon_leaving_the_box_grows_the_surface() -> None:
    wide = [
        Vertex(x_pct=0.0, y_pct=0.0), Vertex(x_pct=1.0, x_em=1.0, y_pct=0.0),
        Vertex(x_pct=1.0, x_em=1.0, y_pct=1.0), Vertex(x_pct=0.0, y_pct=1.0),
    ]
    background = dataclasses.replace(_plain(), shape=wide)
    assert _surface_grows(background), "a polygon 1em past the box must widen the surface"
    raster = rasterize(_layer(background), 600, 800, t=0.5)
    alpha = raster.image.toarray()[..., 3]
    right = int(alpha.max(axis=0).nonzero()[0].max()) + 1
    expected = raster.anchor_x + 180 + 80  # margin + box (30% of 600) + 1em (10% of 800)
    assert right >= expected - 1, f"polygon cropped: painted to {right}px, expected {expected}px"


@needs_fonts
def test_transform_leaving_the_box_grows_the_surface() -> None:
    background = dataclasses.replace(_plain(), transform=Transform(rotation=20.0, skew_x=-15.0))
    assert _surface_grows(background), "a rotated background must widen the surface"
    assert _edges_are_clear(background), "the rotated background was cropped at the border"


def test_bounds_include_the_transform() -> None:
    from spell.scene import TitleContent

    background = dataclasses.replace(_plain(), mode="box", transform=Transform(rotation=45.0))
    content = TitleContent(
        text="", font_id="x", font_size=10, style=Style(fill=SolidFill("#FFFFFF")),
        background=background,
    )
    (path,) = _background_paths(content, None, 10.0, 100, 100)
    assert path.getBounds().width() > 100, "the path must carry its rotation"
    assert skia.Rect.MakeWH(100, 100) != path.getBounds()


def test_repeating_and_conic_gradients_paint() -> None:
    from spell.render.rasterizer import _paint

    for kind in ("linear", "radial", "conic"):
        fill = GradientFill(stops=[(0.0, "#FF0000"), (0.2, "#0000FF")], kind=kind, repeat=True)
        assert _paint(fill, 100, 100).getShader() is not None, f"{kind} repeat has no shader"
