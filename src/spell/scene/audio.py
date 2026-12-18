"""A scene's AUDIO: clips placed on the timeline, in samples."""

from dataclasses import dataclass


@dataclass
class AudioClip:
    """A sound placed on the timeline, measured in SAMPLES.

    Bounds are integer samples, not seconds: a frame at 30 fps is exactly 1600
    samples at 48 kHz (48000/30, no remainder), so converting from frames is exact
    and nothing needs rounding.

    `source_start_sample` is the offset BETWEEN THE TWO CLOCKS, like
    `VideoContent.source_start`: the clip active on [start_sample, end_sample) reads
    the source from `source_start_sample`.
    """
    path: str
    start_sample: int
    end_sample: int
    source_start_sample: int = 0
    gain: float = 1.0
    speed: float = 1.0
