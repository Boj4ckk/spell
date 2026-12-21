"""Filters, clips, unit boxes and colour mixing must look like Chromium's.

`fixtures_effects_css.json` is FROZEN: pixels, DOM rects and computed colours read from headless
Chrome, with the thresholds written before the first measurement. A red case is fixed in the engine,
never here.

Lengths are pixels of the output, like `dx`/`dy`.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import skia

from spell.render.compositor import render_frame
from spell.render.rasterizer import rasterize
from spell.scene import (
    Keyframe,
    Layer,
    RangeSelector,
    Scene,
    SolidContent,
    SolidFill,
    Style,
    TextAnimator,
    TitleContent,
    Transform,
)
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts

FIXTURE = json.loads((Path(__file__).parent / "fixtures_effects_css.json").read_text("utf-8"))
TEXT = FIXTURE["text"]
THRESHOLDS = FIXTURE["thresholds"]


def _solid(x, y, w, h, color, transform=None) -> Layer:
    width, height = FIXTURE["width"], FIXTURE["height"]
    return Layer(
        id="s", kind="solid", z=0, start=0.0, end=1.0,
        x=x / width * 100, y=y / height * 100, width=w / width * 100, height=h / height * 100,
        content=SolidContent(style=Style(fill=SolidFill(color))),
        transform=transform or Transform(),
    )


@pytest.mark.parametrize("index", range(len(FIXTURE["cases"])), ids=[c["name"] for c in FIXTURE["cases"]])
def test_layer_effect_matches_chrome(index):
    case = FIXTURE["cases"][index]
    width, height = FIXTURE["width"], FIXTURE["height"]
    cell_w, cell_h = FIXTURE["cell"]
    step_x, step_y = FIXTURE["step"]
    cx, cy = index % (width // cell_w) * cell_w, index // (width // cell_w) * cell_h
    x, y, w, h = FIXTURE["box"]
    scene = Scene(width, height, 30, 1.0, layers=[
        _solid(0, 0, width, height, "#ffffff"),
        _solid(cx + x, cy + y, w, h, FIXTURE["color"], Transform(**case["transform"])),
    ])
    frame = render_frame(scene, 0.0).toarray(colorType=skia.kRGBA_8888_ColorType)
    got = frame[cy:cy + cell_h:step_y, cx:cx + cell_w:step_x, :3].astype(int)
    want = np.array(
        [list(bytes.fromhex(row)) for row in case["rows"]], dtype=int
    ).reshape(got.shape)
    error = np.abs(got - want)
    limit = THRESHOLDS[case["class"]]
    assert error.max() <= limit["max"] and error.mean() <= limit["mean"], (
        f"CSS `{case['css']}`: max {error.max()} (<= {limit['max']}), mean {error.mean():.3f} (<= {limit['mean']})"
    )


# ── units ──

SCENE_W, SCENE_H = 1000, 1000
GREEN = "#00ff00"


def _unit_raster(tracks, index, *, fill_opacity=0.0, alt=GREEN, fill="#ffffff", box="box", text=None):
    """Rasterize the title with `tracks` applied to letter `index` only."""
    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    text = text or TEXT["text"]
    n = len(text)
    animator = TextAnimator(
        selector=RangeSelector(
            unit="char",
            start=[Keyframe(0.0, index / n)], end=[Keyframe(0.0, (index + 1) / n)],
        ),
        tracks={name: [Keyframe(0.0, value)] for name, value in tracks.items()},
        box=box,
    )
    layer = Layer(
        id="t", kind="title", z=0, start=0.0, end=1.0, x=0.0, y=0.0, width=80.0, height=60.0,
        content=TitleContent(
            text=text, font_id=TEXT["font_id"], font_size=TEXT["size_px"] / SCENE_H * 100,
            style=Style(fill=SolidFill(fill, fill_opacity), alt_fill=SolidFill(alt)),
            animators=[animator],
        ),
    )
    raster = rasterize(layer, SCENE_W, SCENE_H, t=0.0)
    return raster.image.toarray(colorType=skia.kRGBA_8888_ColorType).astype(int), raster


def _bounds(mask):
    ys, xs = np.nonzero(mask)
    assert ys.size, "nothing was painted: the probe is wrong or the feature is missing"
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])


@needs_fonts
@pytest.mark.parametrize("index", range(len(TEXT["text"])))
def test_unit_box_is_the_inline_block_box(index):
    pixels, _ = _unit_raster({"box_opacity": 1.0}, index)
    left, top, right, bottom = _bounds(pixels[:, :, 3] > 127)
    want = TEXT["boxes"][index]
    # Coverage summed across one row: the fractional width, not the pixel-quantised one.
    width = pixels[(top + bottom) // 2, :, 3].sum() / 255
    assert width == pytest.approx(want["width"], abs=THRESHOLDS["width_px"])
    assert bottom - top == pytest.approx(want["height"], abs=THRESHOLDS["box_px"])


@needs_fonts
def test_unit_box_sits_on_the_baseline_like_css():
    # `W` has a flat foot: the bottom of its ink is the baseline.
    boxed, _ = _unit_raster({"box_opacity": 1.0}, 0)
    inked, _ = _unit_raster({}, 0, fill_opacity=1.0, alt="#000000")
    left, top, right, _ = _bounds(boxed[:, :, 3] > 127)
    baseline = _bounds(inked[:, left:right - 8, 3] > 127)[3]
    assert top - baseline == pytest.approx(TEXT["boxes"][0]["top"], abs=THRESHOLDS["box_px"])


@needs_fonts
@pytest.mark.parametrize("case", TEXT["transforms"], ids=lambda c: c["css"])
def test_unit_pivot_is_the_box_anchor_like_css(case):
    rest, rest_raster = _unit_raster({"box_opacity": 1.0}, 0)
    anchor = dict(zip(("anchor_x", "anchor_y"), case["anchor"]))
    moved, moved_raster = _unit_raster({"box_opacity": 1.0, **anchor, **case["transform"]}, 0)
    origin = _bounds(rest[:, :, 3] > 127)[:2] - rest_raster.anchor_x
    got = _bounds(moved[:, :, 3] > 127) - moved_raster.anchor_x - np.tile(origin, 2)
    assert got == pytest.approx(case["bounds"], abs=THRESHOLDS["box_px"]), case["css"]


@needs_fonts
@pytest.mark.parametrize("case", TEXT["mixes"], ids=lambda c: str(c["mix"]))
def test_colour_mix_matches_css_interpolation(case):
    def hexa(rgb):
        return "#%02x%02x%02x" % tuple(rgb)

    pixels, _ = _unit_raster(
        {"color_mix": case["mix"]}, 0, fill_opacity=1.0,
        fill=hexa(TEXT["mix_from"]), alt=hexa(TEXT["mix_to"]), text="I",
    )
    inside = pixels[pixels[:, :, 3] == 255][:, :3]
    assert inside.size, "no solid pixel"
    assert np.abs(inside - np.array(case["rgb"])).max() <= THRESHOLDS["mix"]
