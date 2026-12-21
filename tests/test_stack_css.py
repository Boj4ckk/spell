"""Stacked titles must look like the CSS they stand for.

`fixtures_stack_css/` is FROZEN: screenshots and layout boxes of headless Chrome (regenerate with
`python -m tests.stack_css.generate`), with the thresholds written before the first measurement:
0.5 px on box positions and sizes, 2/255 inside flat colours and gradients, and at most 1 % of the
union of both inks differing by more than 32/255 once blurred by 1.5 px. A red case is fixed in the
engine, never here.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import skia

from spell.render.stack import stack_layout
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts
from tests.stack_css import render
from tests.stack_css.cases import CASES, HEIGHT, WIDTH

FIXTURES = Path(__file__).parent / "fixtures_stack_css"
BOXES = json.loads((FIXTURES / "boxes.json").read_text("utf-8"))
BOX_PX, COLOUR, SHARE = 0.5, 2, 0.01
# Chrome reports the box of a transformed element, not the one it laid out.
TRANSFORMED = {"glyph_clip_transform", "line_transform", "box_transform_opacity"}


def _chrome(name: str) -> np.ndarray:
    image = skia.Image.open(str(FIXTURES / f"{name}.png"))
    return image.toarray(colorType=render.RGBA)[..., :3].astype(int)


@needs_fonts
@pytest.mark.parametrize("name", CASES)
def test_looks_like_chrome(name):
    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    case = CASES[name]
    got, want = render.render(case), _chrome(name)
    share = render.mismatch(case, got, want)
    assert share <= SHARE, f"{share:.2%} of the ink differs"
    if case.interior:
        errors = render.interior_error(case, got, want)
        assert errors.size > 200 and errors.max() <= COLOUR, f"{(errors > COLOUR).sum()} of {errors.size} pixels"


@needs_fonts
@pytest.mark.parametrize("name", [n for n, c in CASES.items() if c.unit is None and n not in TRANSFORMED])
def test_boxes_are_where_chrome_lays_them_out(name):
    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    lines = stack_layout(render.content(CASES[name]), WIDTH, HEIGHT, HEIGHT)

    def xywh(rect):
        return [rect.x(), rect.y(), rect.width(), rect.height()]

    assert np.array([xywh(line.box) for line in lines]) == pytest.approx(np.array(BOXES[name]["lines"]), abs=BOX_PX)
    letters = [xywh(letter.box) for line in lines for letter in line.letters]
    assert np.array(letters) == pytest.approx(np.array(BOXES[name]["letters"]), abs=BOX_PX)
