"""The scene model: what the compositor can render, with no rendering logic.

Split by role (styling, content, animation, layer, audio, scene); the 24
dataclasses are re-exported here so `from spell.scene import Layer` works.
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
from .stack import (
    Blur,
    Border,
    BoxLayer,
    BoxShadow,
    Brightness,
    ConicGradient,
    DropShadow,
    GlyphLayer,
    HueRotate,
    ImageFill,
    Insets,
    Len,
    LinearGradient,
    Outline,
    Perspective,
    RadialGradient,
    Rotate,
    RotateX,
    RotateY,
    Saturate,
    Scale,
    Skew,
    StackedTitleContent,
    Stop,
    TextShadow,
    TitleLine,
    Translate,
)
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

__all__ = [  # noqa: RUF022  (grouped by file, not alphabetical)
    # style
    "SolidFill", "GradientFill", "Glow", "Stroke", "Shadow", "Style",
    "Background", "Caret",
    # content
    "SolidContent", "TitleContent", "SourceZone", "VideoContent",
    "ImageContent", "GroupContent", "ColorKey",
    # anim
    "Transform", "Keyframe", "Animation", "RangeSelector", "TextAnimator",
    # stacked title
    "Blur",
    "Border",
    "BoxLayer",
    "BoxShadow",
    "Brightness",
    "ConicGradient",
    "DropShadow",
    "GlyphLayer",
    "HueRotate",
    "ImageFill",
    "Insets",
    "Len",
    "LinearGradient",
    "Outline",
    "Perspective",
    "RadialGradient",
    "Rotate",
    "RotateX",
    "RotateY",
    "Saturate",
    "Scale",
    "Skew",
    "StackedTitleContent",
    "Stop",
    "TextShadow",
    "TitleLine",
    "Translate",
    # layer, audio, scene
    "Layer", "AudioClip", "Scene", "Raster", "Word",
]
