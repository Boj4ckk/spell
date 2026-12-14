"""Rendering: a `Scene` and an instant give a Skia image.

`render_frame` renders one frame; `frames` iterates the whole scene at its frame rate.
"""

from .compositor import frame_count, frames, render_frame

__all__ = ["frame_count", "frames", "render_frame"]
