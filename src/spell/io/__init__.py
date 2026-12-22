"""I/O: source decoding, mp4 encoding, audio plan.

Everything that talks to ffmpeg/ffprobe lives here, so the render core stays
pure computation. `encode` is the export entry point; `video_decoder` and
`image_decoder` open a video or image source.
"""

from .decoder import close_all, close_sources, image_decoder, video_decoder
from .encoder import encode, extract_frame, probe

__all__ = ["close_all", "close_sources", "encode", "extract_frame", "image_decoder", "probe", "video_decoder"]
