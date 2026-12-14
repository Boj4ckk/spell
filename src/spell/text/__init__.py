"""Le moteur de texte : segmentation en runs, shaping HarfBuzz, retour à la ligne, placement.

`set_fonts_dir` désigne le dossier des polices (ou `SPELL_FONTS_DIR`) : `spell`
n'en embarque aucune.
"""

from .registry import set_fonts_dir

__all__ = ["set_fonts_dir"]
