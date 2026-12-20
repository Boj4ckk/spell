"""The engine's easing curves must be CSS's, value for value.

This is the foundation of the whole title contract. If they match, the editor
can send its keyframes VERBATIM - time, value and CSS easing - instead of
baking one keyframe per frame or mirroring 113 effect functions on both sides.
Parity stops being something to test and becomes something structural: there is
only one implementation left.

`fixtures_easing_css.json` is FROZEN: progress read from Chromium through the
Web Animations API, the animation paused and `currentTime` set, then the
computed value read. Measured on `margin-left`, NOT on opacity: opacity is
clamped to [0, 1], which hides the overshoot of a curve whose control points
leave that range and makes a correct curve look like a divergence.
"""

import json
from pathlib import Path

import pytest

from spell.render.easing import ease

FIXTURE = json.loads((Path(__file__).parent / "fixtures_easing_css.json").read_text("utf-8"))


@pytest.mark.parametrize("cas", FIXTURE["cas"], ids=lambda c: c["css"])
def test_matches_the_css_curve(cas):
    easing = tuple(cas["easing"]) if isinstance(cas["easing"], list) else cas["easing"]
    got = [ease(easing, t) for t in FIXTURE["t"]]
    assert got == pytest.approx(cas["valeurs"], abs=FIXTURE["tolerance"]), (
        f"CSS `{cas['css']}` interpolates {cas['valeurs']}, the engine {got}"
    )
