"""Le garde des contrôles qui rendent du texte.

Ils ont besoin d'un dossier de polices, que `SPELL_FONTS_DIR` désigne. Sans lui,
le contrôle se SAUTE avec un message qui dit quoi faire : ce n'est ni un échec
(la machine n'est pas en faute) ni un faux vert (le saut est visible dans le
compte de `pytest`).
"""

import os

import pytest

needs_fonts = pytest.mark.skipif(
    not os.environ.get("SPELL_FONTS_DIR"),
    reason="SPELL_FONTS_DIR is not set: export the fonts folder to exercise text rendering",
)
