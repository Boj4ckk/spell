"""La SCÈNE : ce que le compositeur rend — des calques, de l'audio, un format.

`Word` est défini dans `content` (voir son docstring) et ré-exporté ici.
"""

from dataclasses import dataclass, field
from typing import List

import skia

from .audio import AudioClip
from .content import Word  # noqa: F401  (ré-export)
from .layer import Layer


@dataclass
class Raster:
    image: skia.Image
    anchor_x: float
    anchor_y: float
    # Pixels d'image par pixel logique. Le rastériseur peut dessiner plus dense
    # que la sortie pour que le texte reste net après agrandissement ; c'est au
    # composite de rediviser, sinon le calque grossirait d'autant.
    scale: float = 1.0


@dataclass
class Scene:
    width: int
    height: int
    fps: float
    duration:float
    layers: List[Layer]
    # L'audio du montage — une liste à part des calques, et vide par défaut.
    # Deux raisons, dans cet ordre. D'abord le court-circuit bit-exact : une
    # scène sans son doit produire une vidéo identique au bit, or `[]` est un
    # test EXACT (`if not scene.audio`), pas une comparaison de flottants. La
    # liste vide par défaut fait donc passer tout appelant existant sans qu'il
    # change d'une ligne. Ensuite une vraie différence d'algèbre : les calques
    # se recouvrent dans un ordre `z`, les clips audio S'ADDITIONNENT, et
    # l'addition est commutative — nommer deux listes pour deux algèbres est
    # plus juste que de forcer l'audio dans un `Content` qui n'a pas de pixels.
    audio: List[AudioClip] = field(default_factory=list)
