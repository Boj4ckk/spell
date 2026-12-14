"""The LAYER: a box, a content, an animation and a blend mode."""

from dataclasses import dataclass, field
from typing import Literal, Optional

from .anim import Animation, Transform
from .content import ColorKey, Content

# How a layer merges onto what is already painted.
# The 16 modes below are those of CSS `mix-blend-mode` and PDF `/BM`, all implemented natively by
# Skia (checked by introspecting `skia.BlendMode`). The front end sends only `screen` and `multiply`,
# but the model must not be limited to its client. `plus` is ADDITION, the physically correct model
# of an EMISSIVE element (flame, light leak): `screen` saturates softly and alpha compositing would
# DARKEN the background behind the flames.
Blend = Literal[
    'normal',
    # The 12 separable modes: each channel is computed independently.
    'multiply', 'screen', 'overlay', 'darken', 'lighten',
    'color-dodge', 'color-burn', 'hard-light', 'soft-light',
    'difference', 'exclusion', 'plus',
    # The 4 NON-separable modes work on hue, saturation and luminosity, so channels mix; `color` or
    # `luminosity` recolour a layer without touching its relief.
    'hue', 'saturation', 'color', 'luminosity',
]


@dataclass
class Layer:
    id: str
    kind: Literal['title','video','image','group','solid']
    z: int
    start: float
    end: float
    x: float
    y: float
    width: float
    height: float
    content: Content
    # The layer's keyframes, or None. Without them the layer is static and reads `transform` as is, so
    # the non-animated path stays bit-identical. Keyframe `time` is RELATIVE to the layer's `start`, so a
    # layer can slide along the timeline without rewriting its keyframes.
    animation: Optional[Animation] = None
    # Reference `Transform`: properties no track animates, and the base (e.g. anchor) interpolation copies.
    transform: Transform = field(default_factory=Transform)
    # How the layer's pixels MIX with what is already painted (see `Blend`). Set on the layer, not on a
    # content type: a `screen` title over video is legitimate. `'normal'` takes the plain path.
    blend: Blend = 'normal'
    # Colour-key (see `ColorKey`), or `None`. On the layer so a precomposed GROUP can be keyed too and it
    # is declared once. `None` is the bit-exact path: no filter and no paint are built.
    color_key: Optional[ColorKey] = None
