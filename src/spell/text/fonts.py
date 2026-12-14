import os
from functools import cached_property, lru_cache

import skia
import uharfbuzz as hb

from spell.text.registry import get_font_path

# Fallback fonts (emoji, glyphs missing from the base font), from `SPELL_FALLBACK_FONTS`
# (paths separated by `os.pathsep`). Empty by default: a missing glyph then stays the base font's.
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


    font.setSubpixel(True)  # fractional positions and widths
    font.setHinting(skia.FontHinting.kNone)  # do not distort outlines to the pixel grid
    font.setLinearMetrics(True)
    return font


class Font:
    """The SAME font file seen by both engines, at one size.

    HarfBuzz knows which glyphs and where (it reads `GSUB`/`GPOS`) but draws nothing;
    Skia draws and gives metrics but ignores those tables. One object with one cache
    key `(path, size)`: two caches keyed alike would drift apart invisibly (text
    shows, with the wrong glyphs).
    """

    def __init__(self, path: str, size: float) -> None:
        self.path = path
        self.size = size

    @cached_property
    def skia(self) -> skia.Font:
        return _build_font(_typeface(self.path), self.size)

    @cached_property
    def hb(self) -> hb.Font:
        # `scale` is left alone: advances come out in font units and the `x size / upem` conversion stays in
        # float; HarfBuzz's fixed-point scale would round.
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
