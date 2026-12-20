"""`letter_spacing` must widen text exactly as CSS does.

Fourteen of the forty-eight title styles in the editor's catalogue set a
`letter-spacing`. Without it the engine draws them tighter than the preview,
and the difference lands where it hurts most: line breaking, which decides
where words fall.

What could be wrong silently is HOW the spacing is counted. Measured in
Chromium: it is added AFTER EVERY CHARACTER, the last one included, and spaces
count - n characters give n times the spacing. An implementation that puts it
only BETWEEN characters is short by exactly one unit, which is invisible on a
long word and decisive on a short one.

The value is in EM of the font size, like `Background.radius` and `pad_x`, so
it follows the title's size instead of drifting with it.

`fixtures_letter_spacing_css.json` is FROZEN: a red case is fixed in the
engine, never here.
"""

import json
import os
from pathlib import Path

import pytest

from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures_letter_spacing_css.json").read_text("utf-8")
)


def _largeur(texte: str, espacement: float) -> float:
    from spell.text.runs import itemize
    from spell.text.shape import shape

    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    runs = [
        shape(run)
        for run in itemize(texte, FIXTURE["font_id"], FIXTURE["taille_px"],
                           letter_spacing=espacement)
    ]
    return sum(run.width for run in runs)


@needs_fonts
@pytest.mark.parametrize(
    "cas", FIXTURE["cas"],
    ids=lambda c: f"{c['texte'][:14]}@{c['letter_spacing_em']}",
)
def test_width_matches_css(cas):
    obtenu = _largeur(cas["texte"], cas["letter_spacing_em"])
    assert obtenu == pytest.approx(cas["largeur"], abs=FIXTURE["tolerance"]), (
        f"{cas['texte']!r} at {cas['letter_spacing_em']}em: "
        f"{obtenu} instead of {cas['largeur']}"
    )


@needs_fonts
def test_spacing_counts_the_last_character_too():
    """The trap, stated on its own so a regression names itself."""
    sans = _largeur("AB", 0.0)
    avec = _largeur("AB", 0.1)
    unite = 0.1 * FIXTURE["taille_px"]
    assert avec - sans == pytest.approx(2 * unite, abs=FIXTURE["tolerance"]), (
        "two characters must gain TWO units of spacing, not one"
    )


@needs_fonts
def test_two_spacings_do_not_share_a_cache_entry():
    """Two titles that differ only by their spacing are two different images.

    `cache.py` states that the key is a CONTRACT and must be EXHAUSTIVE: if two
    distinct states can yield the same key, the wrong image is shown and nothing
    raises. The key freezes the whole `TitleContent`, so the field is covered the
    moment it exists - this test is what makes that silent guarantee audible.
    """
    from spell.render.cache import _token
    from spell.scene import Layer, SolidFill, Style, TitleContent

    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])

    def couche(espacement: float) -> Layer:
        return Layer(
            id="t", kind="title", z=0, start=0.0, end=2.0,
            x=10.0, y=40.0, width=80.0, height=14.0,
            content=TitleContent(
                text="VICTOIRE", font_id=FIXTURE["font_id"], font_size=5.0,
                style=Style(fill=SolidFill(color="#ffffff")),
                letter_spacing=espacement,
            ),
        )

    serre = _token(couche(0.0), 720.0, 1280.0, 0.0, 1.0)
    large = _token(couche(0.1), 720.0, 1280.0, 0.0, 1.0)
    assert serre is not None, "a static title must stay cacheable"
    assert serre != large, "the same key for two different images"
