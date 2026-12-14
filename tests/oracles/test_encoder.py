"""Encoder checks: the round trip is verified to the BIT, not by eye.

    uv run pytest tests/oracles/test_encoder.py -s

The check that matters: frame `k` re-extracted from the video is STRICTLY identical to
`render_frame(scene, k / fps)`. Equality, not resemblance: `bgr0` end to end, natively
accepted by ffv1, so no YUV and no chroma subsampling.

The NATURE of a mismatch names the bug: errors on saturated colors = YUV conversion; red and
blue swapped = byte order; only semi-transparent pixels = misdeclared premultiplied alpha; a
wholly different frame = indexing offset; all right but the last = count error. Hence the
numbers printed on every run, even when green.
"""

import inspect
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np

from spell.io.encoder import (
    BYTES_PER_PIXEL,
    PIXEL_FORMAT,
    EncoderError,
    _command,
    encode,
    extract_frame,
    probe,
)
from spell.io.measures import probe_audio
from spell.render.compositor import (
    frame_count,
    frames,
    render_frame,
)
from spell.scene import (
    AudioClip,
    Background,
    Layer,
    Scene,
    Shadow,
    SolidFill,
    Stroke,
    Style,
    TitleContent,
    Transform,
)
from tests.font_guard import needs_fonts

# Session-private temp folder: outputs never go into the repo.
OUT = Path(tempfile.mkdtemp(prefix="spell_encoder_checks_"))

# ODD width, deliberately: `tobytes()` returns the surface's native buffer, and row padding
# for alignment would add bytes the pipe would read as pixels. Measured with no padding
# (1081x33: 142,692 bytes = exactly 1081x33x4), but a round width would never prove it.
SCENE_WIDTH, SCENE_HEIGHT = 541, 961
FPS = 30.0

# 2 s at 30 fps = 60 frames, indices 0 to 59. The ephemeral layer lives on [1.0, 2.0), so it
# fills frames 30 to 59: its OUT bound lands on the last frame, putting both indexing traps
# (off by one, one too many or few) in the same place.
DURATION = 2.0
FLASH_START, FLASH_END = 1.0, 2.0

# Rows (as a fraction of height) that ONLY the ephemeral layer can reach. Detecting by pixels,
# not by model, is the point: asking `active_layers` would let the suspect testify.
FLASH_BAND = (0.72, 0.99)
INK_THRESHOLD = 128

# SATURATED colors, ASYMMETRIC in red/blue. Saturation betrays a YUV conversion (it cannot
# represent full primaries); asymmetry betrays a byte swap that magenta (#FF00FF, invariant
# under R<->B) would let through silently.
RED = Style(fill=SolidFill(color="#FF2A00"))
BLUE = Style(fill=SolidFill(color="#0A5CFF"))
WHITE = Style(
    fill=SolidFill(color="#FFFFFF"),
    strokes=[Stroke(width=0.3, fill=SolidFill(color="#101010"))],
    shadows=[Shadow(dx=0.06, dy=0.06, blur=0.12, fill=SolidFill(color="#000000"))],
)


# ── the test scene ──────────────────────────────────────────────────────────


def _title(
    text: str, style: Style, background_style: Optional[Style] = None
) -> TitleContent:
    return TitleContent(
        text=text, font_id="anton", font_size=6.0, style=style,
        background=Background(style=background_style) if background_style is not None else None,
    )


def _scene(
    width: int = SCENE_WIDTH,
    height: int = SCENE_HEIGHT,
    duration: float = DURATION,
    fps: float = FPS,
) -> Scene:
    """Three layers, one trap each; the same scene serves every check.

    Parametrized, not copied: twin scenes drifting apart would make verdicts incomparable.
    """
    return Scene(
        width=width, height=height, fps=fps, duration=duration,
        layers=[
            # Permanent, styled: stroke and shadow overflow the box, so the composite takes the
            # overflow path for the whole sequence.
            Layer(
                id="permanent", kind="title", z=1,
                start=0.0, end=duration,
                x=6.0, y=8.0, width=88.0, height=12.0,
                content=_title("HILITE", WHITE, background_style=BLUE),
            ),
            # Rotated, enlarged, SEMI-OPAQUE: opacity goes through the paint and yields half-way
            # pixels, exactly where a misdeclared premultiplied alpha would show.
            Layer(
                id="rotated", kind="title", z=2,
                start=0.0, end=duration,
                x=20.0, y=42.0, width=60.0, height=12.0,
                content=_title("TOURNE", RED),
                transform=Transform(rotation=15.0, scale_x=1.25, scale_y=1.25,
                                    opacity=0.6),
            ),
            # Ephemeral, in its own band of rows.
            Layer(
                id="flash", kind="title", z=3,
                start=FLASH_START, end=FLASH_END,
                x=6.0, y=78.0, width=88.0, height=12.0,
                content=_title("FLASH", RED, background_style=BLUE),
            ),
        ],
    )


# ── measurement helpers ─────────────────────────────────────────────────────


def _bgra(raw_bytes: bytes, scene: Scene) -> np.ndarray:
    """Pipe bytes as an (H, W, 4) array, in native B, G, R, X order."""
    return np.frombuffer(raw_bytes, np.uint8).reshape(
        scene.height, scene.width, BYTES_PER_PIXEL
    )


def _diff_report(rendered: bytes, reread: bytes, scene: Scene) -> dict:
    """Everything needed to NAME a mismatch, not just detect it.

    Only the three color channels are compared: the fourth byte is declared padding (Skia leaves
    255, the decoder 0) and carries no information; `test_opacity` checks that assumption.
    """
    a = _bgra(rendered, scene).astype(np.int16)
    b = _bgra(reread, scene).astype(np.int16)
    d = np.abs(a[:, :, :3] - b[:, :, :3])
    touched = d.max(axis=2) > 0
    blue, green, red = (int(v) for v in d.max(axis=(0, 1)))
    details = {"max_B": blue, "max_G": green, "max_R": red,
              "pixels": int(touched.sum())}
    if details["pixels"]:
        ys, xs = np.nonzero(touched)
        y, x = int(ys[0]), int(xs[0])
        details["bbox"] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        details["rows"] = len(np.unique(ys))
        details["first"] = (x, y, tuple(int(v) for v in a[y, x]),
                             tuple(int(v) for v in b[y, x]))
    return details


def _band_ink(image) -> int:
    """Number of inked pixels in the band reserved for the ephemeral layer."""
    raw_bytes = np.frombuffer(image.tobytes(), np.uint8).reshape(
        image.height(), image.width(), BYTES_PER_PIXEL
    )
    top = int(FLASH_BAND[0] * image.height())
    bottom = int(FLASH_BAND[1] * image.height())
    band = raw_bytes[top:bottom, :, :3]
    return int((band.max(axis=2) >= INK_THRESHOLD).sum())


def _rss_ko() -> int:
    """Resident memory of the process in KB, read from /proc (no dependency)."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError("VmRSS not found: the measurement cannot be asserted")


# ── THE SIGNAL ──────────────────────────────────────────────────────────────


@needs_fonts
def test_round_trip_bit_exact() -> None:
    """The re-extracted frame is IDENTICAL to the rendered one, on several frames.

    First, last, and the ephemeral layer's entry boundary: each failure mode hits a different
    place, so one right frame proves nothing.
    """
    scene = _scene()
    # EXPLICIT `pixel_format`: bit equality is a property of the (ffv1, bgr0) pair, not of the
    # encoder default (`yuv420p`), which would not have preserved it.
    out_path = encode(scene, OUT / "encoder_signal.mkv", pixel_format=PIXEL_FORMAT)
    last = frame_count(scene) - 1
    boundary = round(FLASH_START * scene.fps)
    for k in (0, boundary, boundary - 1, last):
        rendered = render_frame(scene, k / scene.fps).tobytes()
        details = _diff_report(rendered, extract_frame(out_path, scene, k), scene)
        print(f"  frame {k:>2} : écart max B/V/R {details['max_B']}/"
              f"{details['max_G']}/{details['max_R']}  "
              f"pixels touchés {details['pixels']}  {details.get('first', '')}")
        assert details["pixels"] == 0, (
            f"frame {k}: round trip is not bit-exact — {details}"
        )


# ── the seven checks ────────────────────────────────────────────────────────


@needs_fonts
def test_frame_count() -> None:
    """The container reports exactly `round(duration * fps)` frames.

    Read by `ffprobe -count_frames`, which DECODES to count; a header count would prove only intent.
    """
    for duration, expected in ((2.0, 60), (2.49, 75), (2.51, 75)):
        scene = _scene(duration=duration)
        # 2.49 s and 2.51 s bracket 75.0 frames: round-to-nearest gives 75 on both sides, where a
        # ceiling would give 76 on the left. Duration rules, not the grid.
        assert frame_count(scene) == expected, "model frame count changed"
        probed = probe(encode(scene, OUT / "encoder_compte.mkv"))
        print(f"  durée {duration} s → modèle {expected}, conteneur {probed['frames']}")
        assert probed["frames"] == expected, (
            f"duration {duration} s: {probed['frames']} frames in the container, "
            f"{expected} expected"
        )


@needs_fonts
def test_frame_rate_and_duration() -> None:
    """`fps` is exactly the scene's; duration within one period."""
    scene = _scene()
    # Explicit `pixel_format=PIXEL_FORMAT`: the output default is `yuv420p`, and this check
    # proves there is NO conversion, so it must request the pipe's format to mean anything.
    probed = probe(encode(scene, OUT / "encoder_cadence.mkv", pixel_format=PIXEL_FORMAT))
    period = 1.0 / scene.fps
    print(f"  fps {probed['fps']} (scène {scene.fps})  durée {probed['duration']:.4f} s "
          f"(scène {scene.duration})  pix_fmt {probed['pix_fmt']}  "
          f"{probed['width']}×{probed['height']}")
    assert probed["fps"] == scene.fps, f"frame rate {probed['fps']} instead of {scene.fps}"
    assert abs(probed["duration"] - scene.duration) < period, (
        f"duration {probed['duration']} s, off by more than one frame"
    )
    assert (probed["width"], probed["height"]) == (scene.width, scene.height), (
        "the odd width was trimmed on the way"
    )
    assert probed["pix_fmt"] == PIXEL_FORMAT, (
        f"the track is {probed['pix_fmt']}: something converted, and "
        f"bit equality was then only luck"
    )


@needs_fonts
def test_layer_bounds() -> None:
    """A layer on [1.0, 2.0) at 30 fps occupies EXACTLY frames 30 to 59.

    Measured on PIXELS: a full sweep on `frames()`, then the three decisive frames (last before,
    first after, last) on the DECODED video, so the whole chain is judged.
    """
    scene = _scene()
    present = [_band_ink(image) > 0 for image in frames(scene)]
    seen_frames = [k for k, p in enumerate(present) if p]
    expected_frames = list(range(round(FLASH_START * scene.fps),
                          round(FLASH_END * scene.fps)))
    print(f"  rendu : frames {seen_frames[0]} à {seen_frames[-1]} ({len(seen_frames)} frames), "
          f"attendu {expected_frames[0]} à {expected_frames[-1]} ({len(expected_frames)})")
    assert seen_frames == expected_frames, (
        f"the ephemeral layer occupies {seen_frames[0]}–{seen_frames[-1]} instead of "
        f"{expected_frames[0]}–{expected_frames[-1]}"
    )

    out_path = encode(scene, OUT / "encoder_bornes.mkv")
    for k, should_show in ((expected_frames[0] - 1, False), (expected_frames[0], True),
                    (expected_frames[-1], True)):
        raw_bytes = extract_frame(out_path, scene, k)
        band = _bgra(raw_bytes, scene)[
            int(FLASH_BAND[0] * scene.height):int(FLASH_BAND[1] * scene.height),
            :, :3,
        ]
        ink = int((band.max(axis=2) >= INK_THRESHOLD).sum())
        print(f"  décodé : frame {k} → {ink} pixels d'encre, attendu "
              f"{'du' if should_show else 'rien'}")
        assert (ink > 0) is should_show, (
            f"decoded frame {k}: {ink} ink pixels, the layer should be "
            f"{'present' if should_show else 'absent'}"
        )


@needs_fonts
def test_opacity() -> None:
    """Every produced frame has alpha 255 EVERYWHERE.

    This justifies declaring the fourth byte as padding, so Skia's alpha is never divided back out. It holds
    because `blank_surface()` clears to OPAQUE black; the semi-opaque layer tests it.
    """
    scene = _scene()
    worst = 255
    for k, image in enumerate(frames(scene)):
        alpha = _bgra(image.tobytes(), scene)[:, :, 3]
        minimum = int(alpha.min())
        worst = min(worst, minimum)
        assert minimum == 255, (
            f"frame {k}: alpha drops to {minimum} on "
            f"{int((alpha < 255).sum())} pixels — alpha-free export is "
            f"no longer legitimate"
        )
    print(f"  {frame_count(scene)} frames, alpha minimal observé {worst}")


def _weight_kb(scene: Scene, retained_frames: int) -> int:
    """Cost in KB of `retained_frames` frames of this scene."""
    frame_bytes = scene.width * scene.height * BYTES_PER_PIXEL
    return retained_frames * frame_bytes // 1024


@needs_fonts
def test_constant_memory() -> None:
    """Memory does not grow with duration, proved by MEASUREMENT.

    Two encodes at the same frame size, durations 10:1. The threshold is a number of LIVE FRAMES,
    not a fraction of what a list would cost: a fraction loosens as the sequence lengthens.

    It ends with CALIBRATION: a probe reading "+0 KB" proves nothing until shown able to see
    something, so the sequence is deliberately retained in a list and the probe must notice. Done
    AFTER the encodes: freeing 120 MiB first would hide a materializing encoder in a reserve the
    allocator already conceded.
    """
    assert inspect.isgenerator(frames(_scene())), (
        "frames() is not a generator: the whole sequence is in memory"
    )
    # A first encode to warm up: fonts, Skia and the allocator reserve on first use, and that
    # reserve is not growth.
    encode(_scene(width=540, height=960, duration=0.5), OUT / "encoder_chauffe.mkv")
    growth_by_duration = {}
    for duration in (2.0, 20.0):
        scene = _scene(width=540, height=960, duration=duration)
        n = frame_count(scene)
        before = _rss_ko()
        encode(scene, OUT / "encoder_memoire.mkv")
        growth_by_duration[duration] = growth = _rss_ko() - before
        print(f"  {duration:>4} s / {n:>3} frames : RSS {before} → "
              f"{before + growth} Ko (+{growth}) ; la séquence retenue "
              f"pèserait {_weight_kb(scene, n)} Ko")
        assert growth < _weight_kb(scene, 3), (
            f"{duration} s: memory grew by {growth} KB, more than "
            f"three live frames — the encoder retains them"
        )
    assert growth_by_duration[20.0] <= max(growth_by_duration[2.0], 0) + 2048, (
        f"ten times the frames cost {growth_by_duration[20.0]} KB against "
        f"{growth_by_duration[2.0]} KB: memory follows duration"
    )

    scene = _scene(width=540, height=960, duration=2.0)
    before = _rss_ko()
    retained = list(frames(scene))
    seen = _rss_ko() - before
    expected = _weight_kb(scene, len(retained))
    del retained
    print(f"  étalonnage : {frame_count(scene)} frames RETENUES dans une liste "
          f"→ RSS +{seen} Ko pour {expected} Ko de pixels")
    assert seen > expected / 2, (
        f"the probe saw only {seen} KB while retaining {expected} KB of frames: "
        f"it measures nothing, and the verdicts above are worthless"
    )


@needs_fonts
def test_ffmpeg_failure_raises() -> None:
    """An invalid invocation RAISES, carrying ffmpeg's complaint (no silent truncated file).

    Two failures: an unknown codec, refused BEFORE the pipe opens (the first frame write goes
    nowhere yet must surface the real cause), and a container that cannot carry ffv1.
    """
    scene = _scene(duration=1 / FPS)
    for label, kwargs, path in (
        ("codec inconnu", {"codec": "pas_un_codec"}, OUT / "encoder_rate.mkv"),
        ("conteneur incompatible", {}, OUT / "encoder_rate.wav"),
    ):
        try:
            encode(scene, path, **kwargs)
        except EncoderError as e:
            first_line = str(e).strip().splitlines()[-1]
            print(f"  {label} → EncoderError : {first_line[:96]}")
            assert "ffmpeg" in str(e), "the faulty command is not in the exception"
            assert first_line, "the exception does not carry ffmpeg's stderr"
            continue
        raise AssertionError(f"{label}: no exception, the failure is silent")


@needs_fonts
def test_render_non_regression() -> None:
    """`render_frame` is intact: frame `k` of `frames()` is EXACTLY `render_frame(scene, k / fps)`.

    Otherwise the generator introduced sampling of its own.
    """
    scene = _scene()
    for k, image in enumerate(frames(scene)):
        expected = render_frame(scene, k / scene.fps).tobytes()
        assert image.tobytes() == expected, (
            f"frame {k}: sequence diverges from render_frame(scene, {k}/fps)"
        )
    print(f"  {frame_count(scene)} frames identiques à render_frame(scene, k/fps)")


# ── measurements, no threshold ──────────────────────────────────────────────


def measure_time() -> None:
    """Time per frame and total for 10 s at 1080x1920.

    No threshold: the figure decides whether the rasterization cache moves up the roadmap.
    Rendering is timed apart from encoding, to know which one costs.
    """
    scene = _scene(width=1080, height=1920, duration=10.0)
    render_frame(scene, 0.0)  # warm-up: the first frame pays for fonts
    origin = time.perf_counter()
    raw_bytes = sum(len(image.tobytes()) for image in frames(scene))
    rendered = time.perf_counter() - origin
    origin = time.perf_counter()
    out_path = encode(scene, OUT / "encoder_temps.mkv")
    total = time.perf_counter() - origin
    n = frame_count(scene)
    print(f"  1080×1920, {scene.duration} s, {n} frames, {raw_bytes / 2**20:.0f} Mio bruts")
    print(f"  rendu seul      : {rendered:.2f} s  ({rendered / n * 1000:.1f} ms/frame)")
    print(f"  rendu + encodage: {total:.2f} s  ({total / n * 1000:.1f} ms/frame)")
    print(f"  encodage seul   : {total - rendered:.2f} s  "
          f"({(total - rendered) / n * 1000:.1f} ms/frame)")
    print(f"  -> {out_path}  ({out_path.stat().st_size / 2**20:.1f} Mio)")


def demo() -> None:
    """The video to watch: one layer appearing and disappearing, one transformed.

    ffv1 stays the contract output; H.264 alongside because an ffv1 .mkv does not open in a
    browser (same scene, different destination).
    """
    scene = _scene(width=1080, height=1920, duration=4.0)
    for name, kwargs in (
        ("encoder_demo.mkv", {}),
        ("encoder_demo.mp4", {"codec": "libx264", "pixel_format": "yuv420p"}),
    ):
        out_path = encode(scene, OUT / name, **kwargs)
        print(f"  -> {out_path.resolve()}  "
              f"({out_path.stat().st_size / 2**20:.2f} Mio, "
              f"{frame_count(scene)} frames, {scene.duration} s)")


# ── audio short circuit ─────────────────────────────────────────────────────


# Expected command for a scene WITHOUT audio, written LITERALLY: it is the short circuit's
# oracle and must be independent of the code it judges (comparing `_command` to `_command`
# proves nothing). `-an` is the point: a silent scene comes out exactly as before audio
# existed. Values come from `_scene()`: 541x961, 30.0 fps, ffv1 output in yuv420p.
SILENT_COMMAND = [
    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
    "-f", "rawvideo",
    "-pix_fmt", "bgr0",
    "-s", "541x961",
    "-r", "30.0",
    "-i", "-",
    "-an",
    "-c:v", "ffv1",
    "-pix_fmt", "yuv420p",
    "x.mkv",
]


def test_command_short_circuit() -> None:
    """`_command` returns EXACTLY the literal list, `-an` included, without audio.

    Fails in milliseconds with no ffmpeg or file, and the message names the element that moved.
    The discipline is "the path is the same", not "the result looks alike".
    """
    actual = _command(_scene(), "x.mkv", "ffv1", "yuv420p")
    # Element by element rather than list equality: the message must say WHICH one changed.
    assert len(actual) == len(SILENT_COMMAND), (
        f"{len(actual)} arguments instead of {len(SILENT_COMMAND)}:\n"
        f"  got      : {actual}\n  expected : {SILENT_COMMAND}"
    )
    for i, (a, b) in enumerate(zip(SILENT_COMMAND, actual)):
        assert a == b, (
            f"argument {i}: {b!r} instead of {a!r} — the bit-exact "
            f"short circuit for a scene without audio moved"
        )
    print(f"  {len(actual)} arguments, identiques à la liste littérale (\"-an\" compris)")


def test_scene_empty_audio() -> None:
    """A `Scene` with no `audio` argument has an empty LIST, not a near-zero float.

    The empty default lets every existing caller through unchanged. `if not scene.audio` is an
    EXACT test, which a float comparison never is.
    """
    scene = _scene()
    assert isinstance(scene.audio, list), (
        f"`Scene.audio` is a {type(scene.audio).__name__}, not a list"
    )
    assert scene.audio == [], f"`Scene().audio` is {scene.audio!r}, not []"
    assert not scene.audio, "the empty list must not be considered truthy"
    print(f"  scene.audio == {scene.audio!r}, de type {type(scene.audio).__name__}")


@needs_fonts
def test_audio_produces_track() -> None:
    """A scene that CARRIES audio produces a deliverable WITH an audio track.

    AAC is encoded ONCE, at the `-c:v copy` mux, so the track is read on the CONTAINER: `ffprobe`
    must find an audio stream as long as the edit.
    """
    scene = _scene(width=540, height=960)
    wav = OUT / "encoder_audio_src.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
         "-t", str(scene.duration), str(wav)],
        check=True,
    )
    scene.audio = [AudioClip(path=str(wav), start_sample=0,
                             end_sample=round(scene.duration * 48000))]
    out_path = encode(scene, OUT / "encoder_audio.mp4",
                    codec="libx264", pixel_format="yuv420p")
    probed = probe_audio(out_path)
    print(f"  encode(scène sonore) → piste {probed['codec']} {probed['sample_rate']} Hz "
          f"{probed['channels']} canaux, duration_ts={probed['duration_ts']}, "
          f"start_pts={probed['start_pts']}")
    assert probed["codec"] == "aac", f"the audio track is {probed['codec']}, not AAC"
    assert probed["duration_ts"] == round(scene.duration * 48000), (
        f"duration_ts={probed['duration_ts']}: the audio track is not the edit's length"
    )
    assert probed["start_pts"] == 0, (
        f"start_pts={probed['start_pts']}: the audio does not start with the video"
    )


CHECKS = (
    test_round_trip_bit_exact,
    test_frame_count,
    test_frame_rate_and_duration,
    test_layer_bounds,
    test_opacity,
    test_constant_memory,
    test_ffmpeg_failure_raises,
    test_render_non_regression,
    test_command_short_circuit,
    test_scene_empty_audio,
    test_audio_produces_track,
    measure_time,
    demo,
)


if __name__ == "__main__":
    for check in CHECKS:
        print(check.__name__)
        check()
    print(f"OK — {len(CHECKS) - 2} contrôles, 2 mesures")
