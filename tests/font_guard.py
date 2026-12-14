"""Skip guard for tests that render text.

They need a fonts folder, named by `SPELL_FONTS_DIR`. Without it the test SKIPS with
a message saying what to do: not a failure (the machine is not at fault), not a false
green (the skip shows in the `pytest` count).
"""

import os

import pytest

needs_fonts = pytest.mark.skipif(
    not os.environ.get("SPELL_FONTS_DIR"),
    reason="SPELL_FONTS_DIR is not set: export the fonts folder to exercise text rendering",
)
