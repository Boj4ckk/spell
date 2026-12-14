import os
from functools import cached_property, lru_cache

import skia
import uharfbuzz as hb

from spell.text.registry import get_font_path

# Polices de repli (emoji, glyphes absents de la police de base). HiLite codait
# ici un chemin relatif à son arbre ; `spell` n'embarque rien et ne devine rien :
# la liste vient de `SPELL_FALLBACK_FONTS` (chemins séparés par `os.pathsep`),
# vide par défaut — sans repli, un glyphe absent reste celui de la police de base.
FALLBACK_PATHS = [p for p in os.environ.get("SPELL_FALLBACK_FONTS", "").split(os.pathsep) if p]



@lru_cache(maxsize=None)
def _typeface(path:str) -> skia.Typeface:
    typeface =  skia.Typeface.MakeFromFile(path)
    if not typeface:
        raise ValueError(f'Typeface is none: {path}')
    return typeface


@lru_cache(maxsize=None)
def _hb_face(path: str) -> hb.Face:
    return hb.Face(hb.Blob.from_file_path(path))


def _build_font(tf:skia.Typeface, size:float) -> skia.Font:
    font = skia.Font(
        tf,
        size
    )


    font.setSubpixel(True)                       # positions et largeurs fractionnaires
    font.setHinting(skia.FontHinting.kNone)      # ne pas deformer les contours sur la grille
    font.setLinearMetrics(True)
    return font


class Font:
    """Le MÊME fichier de police vu par les deux moteurs, à une taille donnée.

    Aucune des deux vues ne couvre l'autre : HarfBuzz sait quels glyphes et où
    (il lit `GSUB`/`GPOS`) mais ne dessine rien ; Skia dessine et donne les
    métriques, mais ignore ces deux tables. Un seul objet, donc, avec une seule
    clé de cache `(chemin, taille)` : deux caches indexés pareil finiraient par
    se désaligner, et le bug serait invisible — du texte s'affiche, juste avec
    les mauvais glyphes.
    """

    def __init__(self, path: str, size: float) -> None:
        self.path = path
        self.size = size

    @cached_property
    def skia(self) -> skia.Font:
        return _build_font(_typeface(self.path), self.size)

    @cached_property
    def hb(self) -> hb.Font:
        # On ne touche pas à `scale` : les avances sortent donc en unités de
        # police, et la conversion `× size / upem` reste en flottant — l'échelle
        # en virgule fixe de HarfBuzz, elle, arrondirait.
        return hb.Font(_hb_face(self.path))

    @property
    def upem(self) -> int:
        return _hb_face(self.path).upem


@lru_cache(maxsize=512)
def _font(path: str, size: float) -> Font:
    return Font(path, size)


def _base_path(font_id:str) -> str:
    path = get_font_path(font_id)
    if path is None:
        raise ValueError(f"police inconnue : {font_id!r}")
    return path


def _base_typeface(font_id:str) -> skia.Typeface:
    return _typeface(_base_path(font_id))


def base_font(font_id:str, size:float) -> Font:
    return _font(_base_path(font_id), size)


@lru_cache(maxsize=4096)
def font_for(cp:int, font_id:str, size:float) -> Font:


    path = _base_path(font_id)
    if _typeface(path).unicharToGlyph(cp):
        return _font(path, size)
    else:
        for font_path_fallback in FALLBACK_PATHS:
            if _typeface(font_path_fallback).unicharToGlyph(cp):
                return _font(font_path_fallback, size)

    return base_font(font_id,size) # in the case where we do not find the cp in specified fonts
