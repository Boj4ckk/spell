"""Le modèle de scène : ce que le compositeur sait rendre, sans aucune logique de rendu.

Découpé par rôle (habillage, contenu, animation, calque, audio, scène) ; les 24
dataclasses sont ré-exportées ici pour que `from spell.scene import Layer`
fonctionne sans connaître le fichier qui l'héberge.
"""

from .anim import Animation, Keyframe, RangeSelector, TextAnimator, Transform
from .audio import AudioClip
from .content import (
    ColorKey,
    GroupContent,
    ImageContent,
    SolidContent,
    SourceZone,
    TitleContent,
    VideoContent,
)
from .layer import Layer
from .scene import Raster, Scene, Word
from .style import (
    Background,
    Caret,
    Glow,
    GradientFill,
    Shadow,
    SolidFill,
    Stroke,
    Style,
)

__all__ = [  # noqa: RUF022  (groupé par fichier, pas par ordre alphabétique)
    # style
    "SolidFill", "GradientFill", "Glow", "Stroke", "Shadow", "Style",
    "Background", "Caret",
    # content
    "SolidContent", "TitleContent", "SourceZone", "VideoContent",
    "ImageContent", "GroupContent", "ColorKey",
    # anim
    "Transform", "Keyframe", "Animation", "RangeSelector", "TextAnimator",
    # layer, audio, scene
    "Layer", "AudioClip", "Scene", "Raster", "Word",
]
