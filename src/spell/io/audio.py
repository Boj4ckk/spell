"""Audio plan: clips translated into ffmpeg arguments, without knowing `Scene`.

Imports nothing from the package (testable without skia); the encoder translates
`scene.audio` into `Clip`s. EVERYTHING IS IN SAMPLES: a frame at 30 fps is exactly
1600 samples at 48 kHz (`48000 / 30`, no remainder), so frame instants convert
WITHOUT rounding. `atrim=start_sample=:end_sample=` takes integers; the seconds
variant would reintroduce floats, and two adjacent cuts rounding the same way
lose or duplicate a sample.

ONE graph for every clip, contiguous segments and imported sounds alike. Per clip, in order:
  - `aformat` forces float planar / 48 kHz / stereo FIRST, so every sample count below is
              a timeline sample; `amix` needs identical inputs, and without it a mono
              44.1 kHz file can mix to total silence on some ffmpeg builds;
  - `atrim`   cuts the source window, in samples (`duration * speed` of SOURCE);
  - `asetpts` zeroes timestamps, or `adelay` would start from the source PTS;
  - `atempo`  changes the speed (chain of factors, each within 0.5..2.0), if `speed != 1`;
  - `apad`    pads to the EXACT clip length via `whole_len` (integer samples);
              without it a source shorter than the clip shifts everything after;
  - `adelay`  places the clip at `start_sample`, in SAMPLES (`NS`, not milliseconds);
  - `volume`  applies the gain, if `gain != 1`;
Then `amix normalize=0` sums them: contiguous clips never overlap, so their sum equals their
concatenation; without `normalize=0` the mix divides by the input count and the gain is lost.
"""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Union

StrPath = Union[str, Path]

SAMPLE_RATE = 48000
# Audio intermediate format: PCM, NEVER ADTS. ADTS has no field for the AAC encoder priming,
# so the muxer plays it as content and all the sound comes out 1024 samples late.
PCM = "pcm_s16le"
# Common format of every `amix` input. FIRST in each chain, not last: every later step counts
# in samples, which are only the timeline's 48 kHz samples once the source is resampled.
_CONFORM = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"


@dataclass(frozen=True)
class Clip:
    """A sound placed on the timeline, in SAMPLES.

    `start_sample`/`end_sample` are the TIMELINE window; `source_start_sample` is where
    the SOURCE is read from, for `(end_sample - start_sample) * speed` samples, which
    `atempo` recompresses to the timeline length.
    """

    path: str
    start_sample: int
    end_sample: int
    source_start_sample: int = 0
    gain: float = 1.0
    speed: float = 1.0

    @property
    def duration(self) -> int:
        """Timeline length of the clip, in samples."""
        return self.end_sample - self.start_sample


def is_audible(clip: Clip) -> bool:
    """Return False for a clip that is not audio: zero gain, or zero/negative duration.

    A scene whose clips are ALL inaudible must yield an EMPTY plan, or a muxing pass
    would be built for silence and the silent scene would lose bit-exactness.
    """
    return clip.gain != 0.0 and clip.end_sample > clip.start_sample


@dataclass(frozen=True)
class Plan:
    """The AUDIBLE clips of a scene, frozen, or nothing.

    An empty plan is equivalent to an empty list: the caller keeps the silent
    short-circuit (`-an`, no pass). The test is a tuple length, not a near-zero
    float comparison.
    """

    clips: tuple[Clip, ...]
    # Minimum track length in samples (the scene length); 0 = end of the last clip.
    total_samples: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.clips


def build_plan(clips: Iterable[Clip]) -> Plan:
    """Drop inaudible clips and clips whose file is missing; return the plan.

    A missing file skips its clip and the render goes on: a failed fetch must not kill
    an edit. An empty list gives an empty plan.
    """
    return Plan(
        tuple(clip for clip in clips if is_audible(clip) and os.path.isfile(clip.path))
    )


def _tempo_factors(speed: float) -> list[float]:
    """Split `speed` into successive `atempo` factors, each within 0.5..2.0."""
    factors = []
    while speed > 2.0:
        factors.append(2.0)
        speed /= 2.0
    while speed < 0.5:
        factors.append(0.5)
        speed *= 2.0
    if abs(speed - 1.0) > 1e-9:
        factors.append(speed)
    return factors


def _filters(clip: Clip) -> str:
    """Return the filter chain of one clip, see the module docstring for the order.

    The `atrim` end is `source_start_sample + duration * speed`: the window read in the
    SOURCE, not the timeline window; mixing them reads the wrong piece without raising.
    `apad=whole_len` sets a MINIMUM length: no-op if the source is long enough, else
    EXACT silence. Real sources can be short (928 ms seen).
    """
    start = clip.source_start_sample
    end = start + round(clip.duration * clip.speed)
    steps = [
        _CONFORM,
        f"atrim=start_sample={start}:end_sample={end}",
        "asetpts=PTS-STARTPTS",
    ]
    changes_speed = abs(clip.speed - 1.0) > 0.001
    if changes_speed:
        steps += [f"atempo={f!r}" for f in _tempo_factors(clip.speed)]
    steps.append(f"apad=whole_len={clip.duration}")
    if changes_speed:
        # atempo can overshoot by a few samples: cut back to the exact length.
        steps.append(f"atrim=end_sample={clip.duration}")
    if clip.start_sample > 0:
        steps.append(f"adelay={clip.start_sample}S:all=1")
    if abs(clip.gain - 1.0) > 0.001:
        steps.append(f"volume={clip.gain!r}")
    return ",".join(steps)


def build_command(plan: Plan, output: StrPath) -> list[str]:
    """Return the ffmpeg arguments that write the PCM audio track to `output`.

    No `shell=True`: a path with a space is never reinterpreted.

    Raises:
        ValueError: empty plan (no command; keep the silent short-circuit).
    """
    if plan.is_empty:
        raise ValueError("an empty plan has no command: keep the silent short-circuit")
    return [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *(arg for clip in plan.clips for arg in ("-i", str(clip.path))),
        "-filter_complex", _graph(plan),
        "-map", "[out]",
        "-c:a", PCM,
        str(output),
    ]


def _graph(plan: Plan) -> str:
    """Return the graph of N clips: one chain per clip, then `amix` (also for N = 1).

    `duration=longest` because clips are delayed: `first` would cut the mix at the end of
    the first clip. Every chain ends exactly at its `end_sample`, so the mix ends at the
    last one, extended by `apad` to `plan.total_samples` when the scene is longer. Each
    clip reads its own `-i`: sharing one would need an `asplit` for nothing.
    """
    n = len(plan.clips)
    chains = [f"[{k}:a]{_filters(clip)}[a{k}]" for k, clip in enumerate(plan.clips)]
    inputs = "".join(f"[a{k}]" for k in range(n))
    mix = f"{inputs}amix=inputs={n}:duration=longest:normalize=0"
    last = max(clip.end_sample for clip in plan.clips)
    if plan.total_samples > last:
        mix += f",apad=whole_len={plan.total_samples}"
    return ";".join([*chains, f"{mix}[out]"])


def write_audio(plan: Plan, output: StrPath) -> Path:
    """Run `build_command` and return the written path.

    Raises:
        RuntimeError: ffmpeg fails (stderr included, so a failed pass is never silent).
    """
    args = build_command(plan, output)
    completed = subprocess.run(args, capture_output=True, check=False)
    if completed.returncode:
        raise RuntimeError(
            f"{args[0]} returned {completed.returncode}\n"
            f"  command: {' '.join(args)}\n"
            f"{completed.stderr.decode(errors='replace').strip()}"
        )
    return Path(output)
