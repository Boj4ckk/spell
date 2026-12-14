"""spell: declarative video compositing.

Public facade: the scene model, the `build` helpers, single-frame rendering and encoding.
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

# Single source of truth: installed package metadata. Importing from a bare source tree must not fail.
try:
    __version__ = version("spell")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [  # noqa: RUF022  (scene model, then render, then encode)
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
