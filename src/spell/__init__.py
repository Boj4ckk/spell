"""spell — bibliothèque de montage vidéo extraite du compositeur de HiLite.

Façade publique : le modèle de scène, le sucre de `build/`, le rendu d'une frame,
l'encodage.
"""

from importlib.metadata import PackageNotFoundError, version

from .build import (
    clip,
    image,
    pulse,
    shake,
    shake_zoom,
    solid,
    stack,
    title,
    zoom_in,
    zoom_out,
    zoom_punch,
)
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

# Source unique : les métadonnées du paquet installé (`pyproject.toml`). Hors
# installation (sources lues sans `pip install`), l'import ne doit pas planter.
try:
    __version__ = version("spell")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [  # noqa: RUF022  (modèle de scène, puis rendu, puis encodage)
    "Animation", "AudioClip", "Background", "Caret", "ColorKey", "Glow",
    "GradientFill", "GroupContent", "ImageContent", "Keyframe", "Layer",
    "RangeSelector", "Raster", "Scene", "Shadow", "SolidContent", "SolidFill",
    "SourceZone", "Stroke", "Style", "TextAnimator", "TitleContent",
    "Transform", "VideoContent", "Word",
    "render_frame", "encode",
    "clip", "image", "pulse", "shake", "shake_zoom", "solid", "stack", "title",
    "zoom_in", "zoom_out", "zoom_punch",
    "__version__",
]
