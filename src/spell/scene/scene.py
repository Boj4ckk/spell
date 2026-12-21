"""The SCENE: layers, audio and a format.

`Word` is defined in `content` and re-exported here.
"""

from dataclasses import dataclass, field
from typing import List

import skia

from .audio import AudioClip
from .content import Word  # noqa: F401  (re-export)
from .layer import Layer


@dataclass
class Raster:
    image: skia.Image
    anchor_x: float
    anchor_y: float
    # Image pixels per logical pixel. The rasterizer may draw denser than the output so text stays
    # sharp after enlargement; the composite must divide it back or the layer would grow by that factor.
    scale: float = 1.0
    # `(path, sigma, alpha)` in image pixels: where the composite blurs what lies under the image.
    backdrops: tuple = ()


@dataclass
class Scene:
    width: int
    height: int
    fps: float
    duration:float
    layers: List[Layer]
    # Kept apart from layers and empty by default: a scene without sound must render bit-identical,
    # and `[]` is an EXACT test (`if not scene.audio`). Also layers overlap in `z` order while audio
    # clips ADD, so two lists for two algebras beats forcing audio into a pixel-less `Content`.
    audio: List[AudioClip] = field(default_factory=list)
