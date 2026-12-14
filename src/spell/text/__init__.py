"""Text engine: run segmentation, HarfBuzz shaping, line wrapping, placement.

`set_fonts_dir` (or `SPELL_FONTS_DIR`) names the fonts directory: `spell` ships none.
"""

from .registry import set_fonts_dir

__all__ = ["set_fonts_dir"]
