"""Helpers that assemble scenes in a few lines.

A helper returns an object a user could have built by hand from `spell.scene`;
it has no capability the core lacks and knows nothing of rendering or encoding.
"""

from .clip import clip
from .effect import pulse, shake, shake_zoom, zoom_in, zoom_out, zoom_punch
from .image import image
from .solid import solid
from .stack import stack
from .title import title

__all__ = [
    "clip", "image", "pulse", "shake", "shake_zoom", "solid", "stack", "title",
    "zoom_in", "zoom_out", "zoom_punch",
]
