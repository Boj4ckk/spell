"""A font file named after a weight is drawn at that weight, variable fonts included.

`fixtures_font_widths_css.json` is FROZEN: widths of letter-by-letter text read from headless Chrome
with each face declared at the weight its file name carries.
"""

import json
import os
from pathlib import Path

import pytest

from spell.text.fonts import base_font
from spell.text.model import Run
from spell.text.registry import set_fonts_dir
from spell.text.shape import shape
from tests.font_guard import needs_fonts

FIXTURE = json.loads((Path(__file__).parent / "fixtures_font_widths_css.json").read_text("utf-8"))


@needs_fonts
@pytest.mark.parametrize("font_id", sorted(FIXTURE["letters_width"]))
def test_advances_match_chrome(font_id):
    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    font = base_font(font_id, FIXTURE["size_px"])
    runs = [shape(Run(font, c.replace(" ", "\xa0"))) for c in FIXTURE["text"]]
    # HarfBuzz places the glyphs and Skia draws them: both must open the same weight.
    drawn = sum(sum(font.skia.getWidths(run.glyphs)) for run in runs)
    for width in (sum(run.width for run in runs), drawn):
        assert width == pytest.approx(FIXTURE["letters_width"][font_id], abs=FIXTURE["threshold_px"])
