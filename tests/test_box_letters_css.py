"""Letters animated as CSS `inline-block` boxes neither kern nor ligate with each other.

`fixtures_box_letters_css.json` is FROZEN: line widths read from headless Chrome, threshold written
before the first measurement. A red case is fixed in the engine, never here.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from spell.render import rasterizer
from spell.scene import (
    Keyframe,
    Layer,
    RangeSelector,
    SolidFill,
    Style,
    TextAnimator,
    TitleContent,
)
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts

FIXTURE = json.loads((Path(__file__).parent / "fixtures_box_letters_css.json").read_text("utf-8"))
SIZE = FIXTURE["size_px"]


def _animator(unit: str, box: str = "box") -> TextAnimator:
    return TextAnimator(RangeSelector(unit=unit), tracks={"rotation": [Keyframe(0.0, 0.0)]}, box=box)


def _layout(monkeypatch, text, font_id, animators, width=3000):
    """Return the layout the rasterizer draws for a title carrying `animators`."""
    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    seen = []
    real = rasterizer.text_layout

    def spy(*args, **kwargs):
        seen.append(real(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(rasterizer, "text_layout", spy)
    layer = Layer(
        id="t", kind="title", z=0, start=0.0, end=1.0, x=0.0, y=0.0, width=width / 10, height=50.0,
        content=TitleContent(
            text=text, font_id=font_id, font_size=SIZE / 10, style=Style(SolidFill("#ffffff")),
            animators=animators,
        ),
    )
    raster = rasterizer.rasterize(layer, 1000, 1000)
    return seen[-1], raster


@needs_fonts
@pytest.mark.parametrize("unit", ["char", "char_no_space"])
@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: f"{c['font_id']}-{c['text']}")
def test_letter_boxes_are_as_wide_as_chrome(monkeypatch, case, unit):
    layout, _ = _layout(monkeypatch, case["text"], case["font_id"], [_animator(unit)])
    (line,) = layout.lines
    assert line.width == pytest.approx(case["letters_width"], abs=FIXTURE["threshold_px"])


@needs_fonts
@pytest.mark.parametrize("animators", [[], [_animator("word")], [_animator("char", "ink")]], ids=["none", "word", "ink"])
@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: f"{c['font_id']}-{c['text']}")
def test_without_letter_boxes_text_keeps_its_kerning(monkeypatch, case, animators):
    layout, _ = _layout(monkeypatch, case["text"], case["font_id"], animators)
    (line,) = layout.lines
    assert line.width == pytest.approx(case["plain_width"], abs=FIXTURE["threshold_px"])


@needs_fonts
def test_line_breaks_follow_the_unkerned_width(monkeypatch):
    """A box between the two widths holds the kerned line but not the lettered one."""
    case = next(c for c in FIXTURE["cases"] if c["font_id"] == "montserrat-extrabold" and c["text"] == "AVATAR To")
    width = (case["plain_width"] + case["letters_width"]) / 2
    kerned, _ = _layout(monkeypatch, case["text"], case["font_id"], [_animator("word")], width)
    lettered, _ = _layout(monkeypatch, case["text"], case["font_id"], [_animator("char")], width)
    assert (len(kerned.lines), len(lettered.lines)) == (1, 2)


@needs_fonts
def test_a_grapheme_stays_one_drawing(monkeypatch):
    """A combining mark is not a letter of its own: it stays on its base."""
    composed, raster_composed = _layout(monkeypatch, "\u00e9t\u00e9", "inter-extrabold", [_animator("char")])
    decomposed, raster_decomposed = _layout(monkeypatch, "e\u0301te\u0301", "inter-extrabold", [_animator("char")])
    assert decomposed.lines[0].width == pytest.approx(composed.lines[0].width, abs=0.01)
    assert np.array_equal(raster_composed.image.toarray(), raster_decomposed.image.toarray())
