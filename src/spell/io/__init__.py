"""I/O: source decoding, mp4 encoding, audio plan.

Everything that talks to ffmpeg/ffprobe lives here, so the render core stays
pure computation. `encode` is the export entry point; `decodeur` and
`decodeur_image` open a video or image source.
"""

from .decoder import decodeur, decodeur_image, ferme_tout
from .encoder import encode, extract_frame, probe

__all__ = ["decodeur", "decodeur_image", "encode", "extract_frame", "ferme_tout", "probe"]
