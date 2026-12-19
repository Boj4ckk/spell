"""Encoder output options: what the caller asks for must reach the written file.

    uv run pytest tests/oracles/test_encoder_options.py -s

Two layers. The argument lists are compared element by element (cheap, name the argument
that moved), and the written FILE is measured: atom order read from the bytes, colour
metadata read by `ffprobe`. Reading an argument list proves what was ASKED, not what was
WRITTEN, so every positive file check has its falsification (same file without the option).
"""

import json
import struct
import subprocess
import tempfile
from pathlib import Path

import pytest

from spell.io import encoder
from spell.io.encoder import _command, _mux_command, encode
from spell.scene import AudioClip, Scene

OUT = Path(tempfile.mkdtemp(prefix="spell_encoder_options_"))

VIDEO_OPTIONS = ("-crf", "20", "-preset", "fast")
MUX_OPTIONS = ("-movflags", "+faststart")
COLOR_OPTIONS = (
    "-colorspace", "bt709", "-color_primaries", "bt709",
    "-color_trc", "bt709", "-color_range", "tv",
)

SILENT_COMMAND = [
    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
    "-f", "rawvideo", "-pix_fmt", "bgr0", "-s", "64x48", "-r", "30.0", "-i", "-",
    "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "x.mp4",
]
MUX_COMMAND = [
    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
    "-i", "v.mp4", "-i", "a.wav", "-map", "0:v:0", "-map", "1:a:0",
    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "o.mp4",
]


def _scene(with_audio: bool) -> Scene:
    """A few empty frames: the options concern the container, not the picture."""
    scene = Scene(width=64, height=48, fps=30.0, duration=0.5, layers=[])
    if with_audio:
        wav = OUT / "tone.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "0.5", str(wav)],
            check=True,
        )
        scene.audio = [AudioClip(path=str(wav), start_sample=0, end_sample=24000)]
    return scene


def _same(actual: list[str], expected: list[str]) -> None:
    """Element by element: the message names the argument that moved."""
    assert len(actual) == len(expected), f"got {actual}, expected {expected}"
    for i, (got, want) in enumerate(zip(actual, expected)):
        assert got == want, f"argument {i}: {got!r} instead of {want!r}"


def _recorded_commands(scene: Scene, **options) -> list[list[str]]:
    """Run `encode` for real and return every ffmpeg argument list it launched.

    `subprocess.run` goes through `Popen` too, so one spy sees both kinds of call.
    """
    seen: list[list[str]] = []
    real_popen = subprocess.Popen

    class SpyPopen(real_popen):
        def __init__(self, args, *a, **kw):
            seen.append(list(args))
            super().__init__(args, *a, **kw)

    mp = pytest.MonkeyPatch()
    mp.setattr(encoder.subprocess, "Popen", SpyPopen)
    try:
        encode(scene, OUT / "spy.mp4", codec="libx264", **options)
    finally:
        mp.undo()
    # The audio render also runs ffmpeg: keep the video pass and the mux pass only.
    return [
        a for a in seen
        if a[0] == "ffmpeg" and ("rawvideo" in a or "-c:v" in a)
    ]


# ── S1: defaults change nothing ─────────────────────────────────────────────


def test_defaults_leave_commands_unchanged() -> None:
    scene = Scene(width=64, height=48, fps=30.0, duration=0.5, layers=[])
    _same(_command(scene, "x.mp4", "libx264", "yuv420p"), SILENT_COMMAND)
    _same(_command(scene, "x.mp4", "libx264", "yuv420p", ()), SILENT_COMMAND)
    _same(_mux_command("v.mp4", "a.wav", "o.mp4"), MUX_COMMAND)
    _same(_mux_command("v.mp4", "a.wav", "o.mp4", ()), MUX_COMMAND)


def test_encode_defaults_launch_the_original_commands() -> None:
    silent = _recorded_commands(_scene(False))
    assert len(silent) == 1
    assert "-crf" not in silent[0] and "-movflags" not in silent[0]
    assert silent[0][-1] == str(OUT / "spy.mp4")
    assert silent[0][:-1] == _command(_scene(False), "x", "libx264", "yuv420p")[:-1]


# ── S2: options land in the right pass ──────────────────────────────────────


def test_options_reach_the_right_pass() -> None:
    options = {"video_options": VIDEO_OPTIONS, "mux_options": MUX_OPTIONS}

    video, mux = _recorded_commands(_scene(True), **options)
    print(f"  video pass : {video}\n  mux pass   : {mux}")
    assert video[-5:-1] == list(VIDEO_OPTIONS)
    assert "-movflags" not in video and "+faststart" not in video
    assert mux[-3:-1] == list(MUX_OPTIONS)
    assert "-crf" not in mux and "-preset" not in mux

    (single,) = _recorded_commands(_scene(False), **options)
    print(f"  single pass: {single}")
    assert single[-7:-1] == [*VIDEO_OPTIONS, *MUX_OPTIONS]


# ── S3 / S4: measured on the written file ───────────────────────────────────


def _atoms(path: Path) -> dict[str, int]:
    """Offset of each top-level MP4 box, read from the bytes."""
    data = path.read_bytes()
    found: dict[str, int] = {}
    pos = 0
    while pos + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        found.setdefault(kind.decode("latin-1"), pos)
        if size == 1:
            size = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
        if size < 8:
            break
        pos += size
    return found


def _color(path: Path) -> dict[str, str]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=color_space,color_primaries,color_transfer,color_range",
         "-of", "json", str(path)],
        capture_output=True, check=True,
    ).stdout
    return json.loads(out)["streams"][0]


def _render(name: str, with_audio: bool, video: bool, mux: bool) -> Path:
    return encode(
        _scene(with_audio), OUT / name, codec="libx264", pixel_format="yuv420p",
        video_options=(*VIDEO_OPTIONS, *COLOR_OPTIONS) if video else (),
        mux_options=MUX_OPTIONS if mux else (),
    )


@pytest.mark.parametrize("with_audio", [True, False], ids=["audio", "silent"])
def test_written_file_carries_the_options(with_audio: bool) -> None:
    tag = "audio" if with_audio else "silent"
    full = _render(f"full_{tag}.mp4", with_audio, video=True, mux=True)
    atoms, color = _atoms(full), _color(full)
    print(f"  {tag} complete : moov@{atoms['moov']} mdat@{atoms['mdat']} {color}")
    assert atoms["moov"] < atoms["mdat"]
    assert color == {
        "color_space": "bt709", "color_primaries": "bt709",
        "color_transfer": "bt709", "color_range": "tv",
    }

    # Falsification: the same file without the option must lose the property.
    no_mux = _atoms(_render(f"nomux_{tag}.mp4", with_audio, video=True, mux=False))
    print(f"  {tag} no mux   : moov@{no_mux['moov']} mdat@{no_mux['mdat']}")
    assert no_mux["moov"] > no_mux["mdat"]

    no_video = _color(_render(f"novideo_{tag}.mp4", with_audio, video=False, mux=True))
    print(f"  {tag} no video : {no_video}")
    assert no_video.get("color_space") != "bt709"
