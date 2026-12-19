"""Encoding: frames from the compositor go to ffmpeg.

The compositor produces frames and ffmpeg encodes; this module knows the
compositor and audio, neither knows it. It is the only module that ENCODES (the
decoder also talks to ffmpeg, one process per source).
"""

import contextlib
import json
import shutil
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Sequence, Union

from spell.io import audio as plan_audio
from spell.render.compositor import frames
from spell.scene import Scene

StrPath = Union[str, Path]

# Format of the PIPE and of the encoded track: the SAME, so nothing converts between them.
# `skia.Image.tobytes()` returns the surface's native bytes, measured premultiplied `kBGRA_8888`, and is
# 20x cheaper than `toarray()` (0.54 ms versus 11.05 ms on a 1080x1920 frame): it shares the internal
# buffer instead of copying and swapping channels.
#
# `bgr0` declares those bytes with the 4th as PADDING, defusing two traps: BYTE ORDER (Skia's BGRA
# described as it is, not `rgba`: a red/blue swap is silent on greys) and PREMULTIPLIED ALPHA (a
# padding byte is no alpha, so nobody can unmultiply it wrongly).
#
# ffv1 accepts `bgr0` NATIVELY (`ffmpeg -h encoder=ffv1` lists it and offers no 8-bit `gbrp`), so nothing
# goes through swscale: no YUV conversion, no chroma subsampling; round-trip bit equality is structural.
#
# WARNING: this is the format DECLARED at the rawvideo input, not the OUTPUT's. A `bgr0` output default
# is refused by libx264, which silently falls back to `yuv444p`: an encode that "works" without being
# the one requested. Output has its own default, `yuv420p` (see `encode`).
PIXEL_FORMAT = "bgr0"
BYTES_PER_PIXEL = 4

# AAC bitrate is DECLARED: leaving it unset inherits the encoder default, which can change without a
# line of this repo moving. 192 kb/s is comfortable for 48 kHz stereo; the only place AAC is encoded.
AAC_BITRATE = "192k"


class EncoderError(RuntimeError):
    """An ffmpeg failure, CARRYING its stderr: a silent encoder failure leaves a truncated file nobody notices."""


def _failure(args: list[str], code: int, stderr: bytes) -> EncoderError:
    """Return the exception of a failed call: the command, then ffmpeg's complaint."""
    return EncoderError(
        f"{args[0]} returned {code}\n"
        f"  command: {' '.join(args)}\n"
        f"{stderr.decode(errors='replace').strip()}"
    )


def _capture(args: list[str]) -> bytes:
    """Run the tool and return its stdout.

    Raises:
        EncoderError: non-zero exit (stderr included). Never `shell=True`: arguments
            stay a list, so a path with a space or semicolon is never reinterpreted.
    """
    done = subprocess.run(args, capture_output=True, check=False)
    if done.returncode:
        raise _failure(args, done.returncode, done.stderr)
    return done.stdout


def _command(
    scene: Scene,
    path: StrPath,
    codec: str,
    pixel_format: str,
    extra_options: Sequence[str] = (),
) -> list[str]:
    """Return the encode command, isolated so an error message can show it.

    Frame rate and size are DECLARED at input: rawvideo has no header, ffmpeg cannot
    guess them, and a mistake would silently shift the whole sequence.

    `extra_options` go JUST BEFORE the path, after `-c:v` and `-pix_fmt`: ffmpeg lets the
    last occurrence of an option win, so a caller can override what precedes.
    """
    return [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", PIXEL_FORMAT,
        "-s", f"{scene.width}x{scene.height}",
        "-r", str(scene.fps),
        "-i", "-",
        "-an",  # audio is out of scope here: silent video
        "-c:v", codec,
        "-pix_fmt", pixel_format,
        *extra_options,
        str(path),
    ]


def _audio_plan(scene: Scene) -> plan_audio.Plan:
    """Translate `scene.audio` into an audio plan, one plan `Clip` per `AudioClip`.

    The encoder orchestrates both sides, so the `audio` module never knows `Scene`.
    Inaudible clips (zero gain or duration) are filtered by `build_plan`: a scene whose
    clips are all inaudible gives an EMPTY plan, treated as no audio (silent
    short-circuit included).
    """
    scene_samples = round(scene.duration * plan_audio.SAMPLE_RATE)
    plan = plan_audio.build_plan(
        plan_audio.Clip(
            path=c.path,
            start_sample=c.start_sample,
            # A sound longer than the edit must not stretch the export.
            end_sample=min(c.end_sample, scene_samples),
            source_start_sample=c.source_start_sample,
            gain=c.gain,
            speed=c.speed,
        )
        for c in scene.audio
    )
    return replace(plan, total_samples=scene_samples)


def _encode_video(
    scene: Scene,
    path: StrPath,
    codec: str,
    pixel_format: str,
    extra_options: Sequence[str] = (),
) -> Path:
    """Encode the WHOLE scene, silent, into `path`.

    Frames go down the pipe one by one and are dropped at once: memory does not
    depend on duration. No PNG sequence on disk: compressing then decompressing each
    frame would cost minutes per edit for nothing.
    """
    args = _command(scene, path, codec, pixel_format, extra_options)
    # `-loglevel error` is silent when all goes well: the error pipe cannot fill while frames are
    # written, so it can be read afterwards without deadlock risk.
    with subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    ) as proc:
        try:
            for image in frames(scene):
                proc.stdin.write(image.tobytes())
        except BrokenPipeError:
            # ffmpeg is already dead. Do not re-raise HERE: its stderr names the real cause, the broken pipe
            # is only the symptom, and the cause is what the exception should carry.
            pass
        finally:
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()
        stderr = proc.stderr.read()
    if proc.returncode:
        raise _failure(args, proc.returncode, stderr)
    return Path(path)


def _mux_command(
    video: StrPath,
    audio: StrPath,
    path: StrPath,
    extra_options: Sequence[str] = (),
) -> list[str]:
    """Return the mux command: the silent video and its audio track joined.

    `-c:v copy` re-encodes nothing, so the video track bytes equal the silent render
    (measured). The guarantee is on the STREAM: the container duration changes with
    audio, so constant-rate re-extraction duplicates a frame AT THE START. Audio
    (PCM) is encoded to AAC here, ONCE, never ADTS.

    `extra_options` go JUST BEFORE the path (container options, e.g. `-movflags`).
    """
    return [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video),
        "-i", str(audio),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", AAC_BITRATE,
        *extra_options,
        str(path),
    ]


def encode(
    scene: Scene,
    path: StrPath,
    *,
    codec: str = "ffv1",
    pixel_format: str = "yuv420p",
    video_options: Sequence[str] = (),
    mux_options: Sequence[str] = (),
) -> Path:
    """Encode the whole scene into `path` and return the path.

    Args:
        codec: ffmpeg video codec; default `ffv1` (lossless).
        pixel_format: OUTPUT format, default `yuv420p`, NOT the pipe format
            (`PIXEL_FORMAT`, `bgr0`): libx264 refuses `bgr0` and silently falls back to
            `yuv444p`. Pass `bgr0` explicitly for bit equality on output.
        video_options: extra output arguments for the pass that ENCODES the video
            (e.g. `("-crf", "20", "-preset", "fast")`). They go last, so they override
            the defaults before them. Passed as-is to ffmpeg, never through a shell.
        mux_options: extra output arguments for the pass that writes the final CONTAINER
            (e.g. `("-movflags", "+faststart")`). That pass copies the video, so encoder
            options belong in `video_options`. Without audio there is a single pass that
            writes the deliverable: it gets `video_options` then `mux_options`.

    No audio (empty, or emptied by the inaudible-clip filter): plain command with
    `-an` and no mux pass. With audio: silent video, then audio track, then `-c:v copy`
    mux; an audio failure does not recompute frames, which cost 12x the audio.
    """
    plan = _audio_plan(scene)
    if plan.is_empty:
        return _encode_video(
            scene, path, codec, pixel_format, (*video_options, *mux_options)
        )
    return _encode_with_audio(
        scene, path, codec, pixel_format, plan, video_options, mux_options
    )


def _encode_with_audio(
    scene: Scene,
    path: StrPath,
    codec: str,
    pixel_format: str,
    plan: plan_audio.Plan,
    video_options: Sequence[str] = (),
    mux_options: Sequence[str] = (),
) -> Path:
    """Silent video, audio track, then `-c:v copy` mux, via work files in a temp dir removed on exit.

    The work video has the SAME extension as the deliverable: `-c:v copy` into `path`
    can only copy what `path`'s container can carry.
    """
    path = Path(path)
    work_dir = Path(tempfile.mkdtemp(prefix="spell-audio-"))
    try:
        video = work_dir / f"video{path.suffix}"
        audio = work_dir / "audio.wav"
        _encode_video(scene, video, codec, pixel_format, video_options)
        plan_audio.write_audio(plan, audio)
        _capture(_mux_command(video, audio, path, mux_options))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return path


def extract_frame(path: StrPath, scene: Scene, index: int) -> bytes:
    """Return the `bgr0` bytes of frame `index`, RE-EXTRACTED from the container.

    Re-reading the video rather than trusting what was written is the point of the
    check: it is the only path through the encoder, container and decoder.
    `trim` rather than `select=eq(n,k)`: its parameters separate by `:`, so no comma
    needs escaping for the filter parser.

    Raises:
        EncoderError: byte count differs from `width * height * 4` (a short decode
            does not raise by itself and a truncated comparison would pass).
    """
    raw_bytes = _capture([
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(path),
        "-vf", f"trim=start_frame={index}:end_frame={index + 1}",
        "-frames:v", "1",
        "-f", "rawvideo",
        "-pix_fmt", PIXEL_FORMAT,
        "-",
    ])
    expected = scene.width * scene.height * BYTES_PER_PIXEL
    if len(raw_bytes) != expected:
        raise EncoderError(
            f"frame {index}: {len(raw_bytes)} bytes re-extracted, {expected} expected"
        )
    return raw_bytes


def probe(path: StrPath) -> dict:
    """Return what the CONTAINER announces: `frames`, `fps`, `duration` (seconds), `pix_fmt`, `width`, `height`.

    `-count_frames` decodes to count rather than read the header (a header count
    does not prove the frames are there). Duration comes from the container: an ffv1
    stream in Matroska does not always carry its own.
    """
    probed = json.loads(_capture([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames,r_frame_rate,pix_fmt,width,height:format=duration",
        "-of", "json",
        str(path),
    ]))
    stream = probed["streams"][0]
    num, den = (int(n) for n in stream["r_frame_rate"].split("/"))
    return {
        "frames": int(stream["nb_read_frames"]),
        "fps": num / den,
        "duration": float(probed["format"]["duration"]),
        "pix_fmt": stream["pix_fmt"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
    }
