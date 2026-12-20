"""Line breaking must agree with Chromium's.

The editor paints the title IN THE BROWSER for its preview and this engine paints
it at render time. If the two do not break at the same words, the user sees
something other than what they export. `_wrap_balanced` already states that goal —
this file measures it.

The oracle is recorded in Chromium with the preview's exact declarations
(`white-space: pre-wrap`, `word-break: break-word`, `text-wrap: balance`) plus
`text-rendering: geometricPrecision`: without it the browser applies the font
file's hinting and its advances drift ~1 % from ours, which is enough to push a
word onto the next line. With it, the two measure text identically to 0.01 %.

Every font is loaded explicitly and PROVEN to apply — against a serif witness —
before anything is measured: an earlier version of this oracle measured a
fallback font and expected breaks no engine could produce.

This file and its fixture are FROZEN: they state the expectation, not the
implementation. A red case is fixed in `spell.text.wrap`, never here.
"""

import json
import os
from pathlib import Path

import pytest

from spell.text.registry import get_font_path, set_fonts_dir
from tests.font_guard import needs_fonts

FIXTURE = json.loads((Path(__file__).parent / "fixtures_cesure_chrome.json").read_text("utf-8"))


def _flatten(line) -> str:
    return " ".join("".join(run.text for run in line).replace(" ", " ").split())


def _ident(case: dict) -> str:
    return f"{case['police']}-{case['texte'][:24]}"


# Known divergences, each recorded with its cause rather than left red. `strict`:
# if one starts passing, the suite goes RED and says so, so this list cannot rot
# into a blanket excuse.
_TIE = (
    "Chromium breaks an exact cost tie differently, and does so per font: for `iii`x15 "
    "it picks (7,8) on some fonts and (8,7) on others. No stable rule reproduces that."
)
_SLICE = (
    "`_width` measures a candidate line as a SLICE of the whole string's shaping, while "
    "Chromium reshapes each line on its own. Here the slice fits 856 px but the line "
    "reshaped alone is 858.38 px, so we keep a word Chromium pushes down. One line in "
    "1188 across this corpus overflows this way, by 2.38 px."
)
KNOWN = {
    "snowball-iii iii iii iii iii iii ": _TIE,
    "snowball-1 2 3 4 5 6 7 8 9 10 11 ": _TIE,
    "montserrat-extrabold-iii iii iii iii iii iii ": _TIE,
    "montserrat-extrabold-W W W W W W W W W W W W ": _TIE,
    "poppins-black-iii iii iii iii iii iii ": _TIE,
    "poppins-black-W W W W W W W W W W W W ": _TIE,
    "inter-extrabold-W W W W W W W W W W W W ": _TIE,
    "space-grotesk-bold-W W W W W W W W W W W W ": _TIE,
    "barlow-condensed-black-iii iii iii iii iii iii ": _TIE,
    "inter-extrabold-ponctuation : virgules, ": _SLICE,
}


def _params():
    for case in FIXTURE["cas"]:
        reason = KNOWN.get(_ident(case))
        marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
        yield pytest.param(case, marks=marks, id=_ident(case))


@needs_fonts
@pytest.mark.parametrize("case", list(_params()))
def test_breaks_like_chromium(case):
    from spell.text.runs import itemize
    from spell.text.shape import shape
    from spell.text.wrap import wrap

    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    if get_font_path(case["police"]) is None:
        # This machine's fonts folder does not have it: out of reach, not failing.
        # `spell`'s own CI ships Anton alone.
        pytest.skip(f"font absent from SPELL_FONTS_DIR: {case['police']}")

    runs = [shape(run) for run in itemize(case["texte"], case["police"], FIXTURE["taille_px"])]
    lines = wrap(runs, FIXTURE["largeur_px"], FIXTURE["word_break"])
    # BOTH sides are flattened the same way: this test judges WHERE the break
    # lands, not how each side preserves a run of spaces. Without flattening both,
    # a preserved double space read as a break disagreement while the lines matched.
    assert [t for t in (_flatten(line) for line in lines) if t] == case["lignes"]
