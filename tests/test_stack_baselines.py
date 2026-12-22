"""The baseline of a stacked line is Chromium's, font by font and size by size.

A screenshot cannot hold this: a baseline one pixel low passes the 1 % of the pixel oracle.
`fixtures_baselines_css.json` is FROZEN (regenerate with `python -m tests.stack_css.baselines`).
"""

import json
import os
from pathlib import Path

import pytest

from spell.render.stack import stack_layout
from spell.scene import GlyphLayer, StackedTitleContent, TitleLine
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts

FIXTURE = json.loads((Path(__file__).parent / "fixtures_baselines_css.json").read_text("utf-8"))


@needs_fonts
@pytest.mark.parametrize("font", FIXTURE["baselines"])
def test_baseline_is_where_chrome_puts_it(font):
    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    got = []
    for size in FIXTURE["sizes"]:
        for height in FIXTURE["line_heights"]:
            line = TitleLine("H", font, [GlyphLayer(fills=["#000"])], line_height=height)
            [placed] = stack_layout(StackedTitleContent([line], size), 1000, 1000, 100)
            got.append(placed.baseline - placed.box.top())
    assert got == pytest.approx(FIXTURE["baselines"][font], abs=0.02)
