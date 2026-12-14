"""Le rendu : une `Scene` et un instant -> une image Skia.

Déplacé du compositeur de HiLite sans réécriture ; seuls les chemins d'import ont
changé. `render_frame` est le point d'entrée d'une frame, `frames` itère toute la
scène à sa cadence.
"""

from .compositor import frame_count, frames, render_frame

__all__ = ["frame_count", "frames", "render_frame"]
