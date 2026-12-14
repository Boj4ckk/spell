"""spell — bibliothèque de montage vidéo extraite du compositeur de HiLite.

Façade publique : le modèle de scène, le rendu d'une frame, l'encodage. Pas de
`build/` : il n'existe pas encore.
"""

from .io import encode
from .render import render_frame
from .scene import (
    Animation,
    AudioClip,
    Background,
    Caret,
    ColorKey,
    Glow,
    GradientFill,
    GroupContent,
    ImageContent,
    Keyframe,
    Layer,
    RangeSelector,
    Raster,
    Scene,
    Shadow,
    SolidContent,
    SolidFill,
    SourceZone,
    Stroke,
    Style,
    TextAnimator,
    TitleContent,
    Transform,
    VideoContent,
    Word,
)

__all__ = [  # noqa: RUF022  (modèle de scène, puis rendu, puis encodage)
    "Animation", "AudioClip", "Background", "Caret", "ColorKey", "Glow",
    "GradientFill", "GroupContent", "ImageContent", "Keyframe", "Layer",
    "RangeSelector", "Raster", "Scene", "Shadow", "SolidContent", "SolidFill",
    "SourceZone", "Stroke", "Style", "TextAnimator", "TitleContent",
    "Transform", "VideoContent", "Word",
    "render_frame", "encode",
]
