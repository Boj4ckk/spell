"""Le sucre : monter une scène en quelques lignes.

Règle qui gouverne ce paquet : un helper rend un objet de `spell.scene` que
l'utilisateur aurait pu monter à la main, et n'a aucune capacité que le cœur n'a
pas. Il ne connaît ni le rendu ni l'encodage — il fabrique des objets.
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
