"""Audio plan: clips translated into ffmpeg arguments, without knowing `Scene`.

Imports nothing from the package (testable without skia); the encoder translates
`scene.audio` into `Clip`s. EVERYTHING IS IN SAMPLES: a frame at 30 fps is exactly
1600 samples at 48 kHz (`48000 / 30`, no remainder), so frame instants convert
WITHOUT rounding. `atrim=start_sample=:end_sample=` takes integers; the seconds
variant would reintroduce floats, and two adjacent cuts rounding the same way
lose or duplicate a sample.

Per clip, plus a hard `concat` when there are several (none PROCESSES the sound):
  - `atrim`   cuts the source window, in samples;
  - `apad`    pads to the EXACT segment length via `whole_len` (integer samples);
              without it a source shorter than the video leaves a gap that shifts
              everything after;
  - `asetpts` zeroes timestamps FOR THE MUXER. Omitting it breaks nothing visible:
              the audio stream then starts 378 ms after the video in the container,
              which a wav check cannot see (a wav has no start timestamp).
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Union

StrPath = Union[str, Path]

SAMPLE_RATE = 48000
# Audio intermediate format: PCM, NEVER ADTS. ADTS has no field for the AAC encoder priming,
# so the muxer plays it as content and all the sound comes out 1024 samples late.
PCM = "pcm_s16le"


@dataclass(frozen=True)
class Clip:
    """A sound placed on the timeline, in SAMPLES.

    `start_sample`/`end_sample` are the TIMELINE window; `source_start_sample` is where
    the SOURCE is read from, for `end_sample - start_sample` samples.
    """

    path: str
    start_sample: int
    end_sample: int
    source_start_sample: int = 0
    gain: float = 1.0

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

    @property
    def is_empty(self) -> bool:
        return not self.clips


def build_plan(clips: Iterable[Clip]) -> Plan:
    """Drop inaudible clips and return the plan; an empty list gives an empty plan."""
    return Plan(tuple(clip for clip in clips if is_audible(clip)))


def _filters(clip: Clip) -> str:
    """Return the `atrim` + `apad` + `asetpts` chain of one clip, in samples.

    The `atrim` end is `source_start_sample + duration`: the window read in the SOURCE,
    not the timeline window; mixing them reads the wrong piece without raising.
    `apad=whole_len` sets a MINIMUM length: no-op if the source is long enough, else
    EXACT silence. Real sources can be short (928 ms seen).
    """
    start = clip.source_start_sample
    end = start + clip.duration
    return (
        f"atrim=start_sample={start}:end_sample={end},"
        f"apad=whole_len={clip.duration},"
        f"asetpts=PTS-STARTPTS"
    )


def build_command(plan: Plan, output: StrPath) -> list[str]:
    """Return the ffmpeg arguments that write the PCM audio track to `output`.

    One clip never goes through `concat`; several clips do. No `shell=True`: a path
    with a space is never reinterpreted.

    Raises:
        ValueError: empty plan (no command; keep the silent short-circuit).
        NotImplementedError: any clip with `gain != 1.0`.
    """
    if plan.is_empty:
        raise ValueError("an empty plan has no command: keep the silent short-circuit")
    for clip in plan.clips:
        if clip.gain != 1.0:
            raise NotImplementedError(
                f"gain {clip.gain}: applying the gain is step 4"
            )
    base = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if len(plan.clips) == 1:
        clip = plan.clips[0]
        return [
            *base,
            "-i", str(clip.path),
            "-vn",  # a PCM output carries only audio: skip the video
            "-af", _filters(clip),
            "-c:a", PCM,
            str(output),
        ]
    return [
        *base,
        *(arg for clip in plan.clips for arg in ("-i", str(clip.path))),
        "-filter_complex", _graph(plan),
        "-map", "[out]",
        "-c:a", PCM,
        str(output),
    ]


def _graph(plan: Plan) -> str:
    """Return the graph of N clips: one chain per clip, then `concat n=N v=0 a=1`.

    The joint is HARD (no fade, no overlap): bounds are integer samples and the
    parser guarantees `end(k) == start(k+1)`, so no `adelay`, `amix` or rounding. Each
    branch is padded to its EXACT length so `concat` sees the announced lengths. Each
    clip reads its own `-i`: sharing one would need an `asplit` for nothing.
    """
    n = len(plan.clips)
    chains = [f"[{k}:a]{_filters(clip)}[a{k}]" for k, clip in enumerate(plan.clips)]
    inputs = "".join(f"[a{k}]" for k in range(n))
    return ";".join([*chains, f"{inputs}concat=n={n}:v=0:a=1[out]"])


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
