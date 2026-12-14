"""Video layer checks: time is verified EXACTLY.

    uv run pytest tests/oracles/test_video.py -s

Central check: the COLOR-CODED PATTERN, a lossless ffv1 source where frame `k` is a solid color encoding
`k` (blue = `k & 255`, green = `k >> 8`), so "the right frame at the right instant" is an EXACT color
equality. Red is a CONSTANT witness of channel order: a red/blue swap would move it and be mistaken for a
time shift. Second: SEQUENTIAL VS SHUFFLED, the only oracle that catches decoder STATE errors.
"""

import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import skia

from spell.io import decoder
from spell.io.decoder import PIXEL_FORMAT, video_decoder
from spell.render.compositor import frames, render_frame
from spell.render.rasterizer import rasterize
from spell.scene import (
    Layer,
    Scene,
    Shadow,
    SolidFill,
    Stroke,
    Style,
    TitleContent,
    Transform,
    VideoContent,
)
from tests.font_guard import needs_fonts

# Test sources live in a temp folder PRIVATE to the session: never in the repo tree, never
# a fixed name shared between runs.
_TMP = Path(tempfile.mkdtemp(prefix="spell_video_checks_"))

# A "realistic" H.264 source (High, B-frames, 1920x1080, 1380 frames at 30 fps), built by
# ffmpeg (`testsrc2`): no user clip enters `spell`. It carries what the check needs, a stream that
# really REORDERS.
REALISTIC = _TMP / "synthetique_h264.mp4"
REALISTIC_N = 1380

PATTERN = str(_TMP / "video_checks_mire.mkv")
PATTERN_W, PATTERN_H, PATTERN_N = 64, 64, 300
# Red encodes nothing: it is the channel-order witness (see top).
RED_CONTROL = 77

# FRAMING pattern: 16:9, one frame, markers at the left and right edges. They tell `cover`
# from `stretch`: both fill the box, but `cover` CROPPED the edges so the markers vanish.
# A 24 fps pattern for a 30 fps scene: the SOURCE rate must convert instant to index; relying on
# the scene's would pass everything above and break on the first imported rush.
PATTERN_24 = str(_TMP / "video_checks_mire24.mkv")
PATTERN_24_FPS, PATTERN_24_N = 24.0, 120

# VARIABLE frame-rate pattern: the frames the source keeps over one second at 30 fps, and the
# `select` filter that retains them. Both say the SAME thing (one for ffmpeg, one for the oracle);
# `test_pattern_vfr` checks the frame count rather than assuming agreement.
PATTERN_VFR = str(_TMP / "video_checks_mire_vfr.mkv")
VFR_FULL = str(_TMP / "video_checks_mire_vfr_plein.mkv")
VFR_SOURCE_N = 30
VFR_SELECT = "lt(n,5)+between(n,12,14)+gte(n,25)"
VFR_KEPT = (0, 1, 2, 3, 4, 12, 13, 14, 25, 26, 27, 28, 29)
# Matroska timestamp step, in seconds (checked: `time_base` 1/1000). The stored timestamp is
# the real instant rounded, so a nominal instant can sit up to HALF a step below its own frame's
# timestamp: frame 14 of a 30 fps source is stamped 0.467 s while 14/30 is 0.466667. A property of
# the CONTAINER: the oracle must allow for it or it would blame the decoder for being right.
VFR_TICK = 0.001

FRAMING = str(_TMP / "video_checks_cadrage.mkv")
FRAMING_W, FRAMING_H = 320, 180
MARKER = 16  # marker band width, in source pixels
FPS = 30.0


# ── building the test sources ───────────────────────────────────────────────


def _encode_bgr0(
    path: str, width: int, height: int, images, fps: float = FPS
) -> None:
    """Pushes raw `bgr0` frames into a LOSSLESS ffv1.

    `bgr0` in, `bgr0` out, so the color written is the color reread; H.264 chroma subsampling would
    shift values and break exact equality.
    """
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", PIXEL_FORMAT,
            "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "-", "-an", "-c:v", "ffv1", "-pix_fmt", PIXEL_FORMAT, path,
        ],
        stdin=subprocess.PIPE,
    )
    for raw_bytes in images:
        proc.stdin.write(raw_bytes)
    proc.stdin.close()
    assert proc.wait() == 0, f"building {path} failed"


def _pattern_color(k: int) -> tuple[int, int, int]:
    """Color of frame `k`: `(blue, green, red)` in `bgr0` order."""
    return (k & 255, (k >> 8) & 255, RED_CONTROL)


def _pattern_frames(count: int):
    """The first `count` pattern frames, as raw `bgr0` bytes."""
    return (
        bytes([*_pattern_color(k), 255]) * (PATTERN_W * PATTERN_H)
        for k in range(count)
    )


def _make_pattern() -> None:
    _encode_bgr0(PATTERN, PATTERN_W, PATTERN_H, _pattern_frames(PATTERN_N))


def _make_pattern_24() -> None:
    _encode_bgr0(
        PATTERN_24, PATTERN_W, PATTERN_H, _pattern_frames(PATTERN_24_N), fps=PATTERN_24_FPS
    )


def _make_pattern_vfr() -> None:
    """The color-coded pattern at VARIABLE frame rate, still lossless.

    Rawvideo has no timestamps: write one second of regular pattern, then DROP frames keeping the survivors'
    timestamps (`-fps_mode passthrough`). The container still announces 30 fps (checked) with 13 frames in one
    second: the lie the old computation believed.
    """
    _encode_bgr0(VFR_FULL, PATTERN_W, PATTERN_H, _pattern_frames(VFR_SOURCE_N))
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", VFR_FULL,
            "-vf", f"select='{VFR_SELECT}'",
            "-fps_mode", "passthrough",
            "-an", "-c:v", "ffv1", "-pix_fmt", PIXEL_FORMAT, PATTERN_VFR,
        ],
        check=True,
    )


def _make_framing() -> None:
    """One 16:9 frame: green marker left, red right, gray middle."""
    line = (
        bytes([0, 255, 0, 255]) * MARKER
        + bytes([128, 128, 128, 255]) * (FRAMING_W - 2 * MARKER)
        + bytes([0, 0, 255, 255]) * MARKER
    )
    _encode_bgr0(FRAMING, FRAMING_W, FRAMING_H, [line * FRAMING_H])


# ── measurement helpers ─────────────────────────────────────────────────────


def _pixels(image: skia.Image) -> np.ndarray:
    return image.toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.int16)


def _video_layer(
    path: str = PATTERN,
    source_start: float = 0.0,
    start: float = 0.0,
    end: float = 10.0,
    fit: str = "stretch",
    x: float = 0.0,
    y: float = 0.0,
    w: float = 100.0,
    h: float = 100.0,
    **kw,
) -> Layer:
    return Layer(
        id="v", kind="video", z=0, start=start, end=end,
        x=x, y=y, width=w, height=h,
        content=VideoContent(path=path, source_start=source_start, fit=fit),
        **kw,
    )


def _scene(layers: list[Layer], w: int = PATTERN_W, h: int = PATTERN_H,
           duration: float = 10.0) -> Scene:
    return Scene(width=w, height=h, fps=FPS, duration=duration, layers=layers)


def _read_k(frame: np.ndarray, x: int = PATTERN_W // 2, y: int = PATTERN_H // 2) -> int:
    """The `k` encoded by the center pixel's color, with the witness verified.

    The red witness is checked HERE so a red/blue swap names its real cause instead of showing as
    an absurd `k` (a time shift).
    """
    r, g, b = (int(v) for v in frame[y, x, :3])
    assert r == RED_CONTROL, (
        f"red witness read as {r} instead of {RED_CONTROL} — "
        f"wrong channel order (rgb0 instead of bgr0?), pixel RGB=({r},{g},{b})"
    )
    return b + (g << 8)


def _ffmpeg_extract(path: str, index: int, width: int, height: int) -> bytes:
    """`bgr0` bytes of frame `index`, from a DIRECT ffmpeg command.

    A reference cannot come from the code it judges: nothing borrowed from the decoder. `trim` counts frames
    from the stream start: slow but unquestionable.
    """
    raw_bytes = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", path,
            "-vf", f"trim=start_frame={index}:end_frame={index + 1}",
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", PIXEL_FORMAT, "-",
        ],
        capture_output=True, check=True,
    ).stdout
    expected = width * height * 4
    assert len(raw_bytes) == expected, (
        f"frame {index}: {len(raw_bytes)} bytes extracted, {expected} expected"
    )
    return raw_bytes


def _ffmpeg_children() -> list[str]:
    """PIDs of ffmpeg processes still children of this one."""
    found = subprocess.run(
        ["pgrep", "-P", str(os.getpid()), "ffmpeg"],
        capture_output=True, text=True, check=False,
    )
    return [pid for pid in found.stdout.split() if pid]


def _rss_ko() -> int:
    """Resident memory of the process in KB, read from `/proc`."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError("VmRSS not found")


# ── the pattern: time verified EXACTLY ──────────────────────────────────────


def test_pattern_time() -> None:
    """At time `t`, the layer shows EXACTLY the expected frame.

    Covers aligned source, shifted source (`source_start`), a layer not starting at `t = 0`, and both clip
    ends; the first three coincide when the edit starts at zero, so do not lean on that case.
    """
    # (label, source_start, layer.start, t, expected k)
    cases = [
        ("source_start=0, calque à 0", 0.0, 0.0, 0.0, 0),
        ("source_start=0, calque à 0", 0.0, 0.0, 1.0, 30),
        ("source_start=0, calque à 0", 0.0, 0.0, 3.0, 90),
        ("source_start non nul", 1.0, 0.0, 0.0, 30),
        ("source_start non nul", 1.0, 0.0, 2.0, 90),
        ("source_start fractionnaire", 0.5, 0.0, 0.0, 15),
        ("calque décalé", 0.0, 1.0, 1.0, 0),
        ("calque décalé", 0.0, 1.0, 2.5, 45),
        ("calque ET source décalés", 2.0, 1.0, 1.0, 60),
        ("calque ET source décalés", 2.0, 1.0, 3.0, 120),
        ("première frame de l'extrait", 0.0, 0.0, 0.0, 0),
        ("dernière frame de l'extrait", 0.0, 0.0, (PATTERN_N - 1) / FPS, PATTERN_N - 1),
    ]
    for label, source_start, start, t, expected in cases:
        layer = _video_layer(source_start=source_start, start=start, end=99.0)
        seen = _read_k(_pixels(render_frame(_scene([layer], duration=99.0), t)))
        print(
            f"  {label:<30} t={t:<7.4f} source={source_start:<4} "
            f"calque={start:<4} → frame {seen} (attendu {expected})"
        )
        assert seen == expected, (
            f"{label}: t={t} shows frame {seen}, {expected} expected — "
            f"off by {seen - expected} frame(s)"
        )

    # Freeze at the end of the source: past the last index the source has nothing and its last
    # frame stays, not black (which would look like a render bug).
    after = _read_k(_pixels(render_frame(
        _scene([_video_layer(end=99.0)], duration=99.0), (PATTERN_N + 50) / FPS
    )))
    print(f"  au-delà de la source           → frame {after} (gel sur {PATTERN_N - 1})")
    assert after == PATTERN_N - 1, f"past the end: frame {after}"


def test_different_frame_rate() -> None:
    """A 24 fps source in a 30 fps scene still shows the right frame.

    The SOURCE rate converts an instant to an index, never the scene's; the other checks use 30 in 30,
    where the two coincide.
    """
    dec = video_decoder(PATTERN_24)
    print(f"  source sondée à {dec.fps} i/s, {dec.frames} frames")
    assert dec.fps == PATTERN_24_FPS, f"probed frame rate {dec.fps}"
    scene = _scene([_video_layer(path=PATTERN_24, end=99.0)], duration=99.0)
    for frame_scene in (0, 15, 30, 45, 75):
        t = frame_scene / FPS
        expected = int(t * PATTERN_24_FPS + 1e-9)
        seen = _read_k(_pixels(render_frame(scene, t)))
        print(f"  frame de scène {frame_scene:3d} (t={t:.4f}) → frame source "
              f"{seen:3d} (attendu {expected})")
        assert seen == expected, (
            f"t={t}: source frame {seen}, {expected} expected — is the scene's rate "
            "used instead of the source's?"
        )
    decoder.close_all()


# ── the index is in PRESENTATION order ──────────────────────────────────────


def _demuxed_pts(path: str) -> list[float]:
    """Presentation timestamps IN THE ORDER THE CONTAINER RETURNS THEM.

    A bare ffprobe demux, nothing borrowed from the decoder. A `pts_time` of `N/A` is ignored (the
    decoder's business).
    """
    output = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "packet=pts_time", "-of", "csv=p=0", path,
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    return [
        float(line) for line in output.split()
        if line and line != "N/A"
    ]


def test_sorted_index() -> None:
    """The index is sorted by presentation time; the source is NOT.

    SILENT trap: a demuxer returns packets in DECODE order (a B-frame decodes after the frame it precedes on
    screen). On an intra-only stream (our ffv1 patterns) decode order is already presentation order, so at
    least one source must really REORDER, else this check is always green.
    """
    sources = [("mire", PATTERN), ("mire VFR", PATTERN_VFR), ("mire 24 i/s", PATTERN_24)]
    if REALISTIC.exists():
        sources.append(("source H.264 réaliste", str(REALISTIC)))

    reordered = []
    for label, path in sources:
        raw = _demuxed_pts(path)
        index = video_decoder(path).instants
        sorted_values = sorted(raw)
        disorder = sum(a != b for a, b in zip(raw, sorted_values))
        reordered.append(disorder > 0)
        print(f"  {label:<22} {len(index):5d} frames │ "
              f"{disorder:4d} paquets hors ordre de présentation à la sortie "
              f"du démultiplexeur")
        assert index == sorted(index), (
            f"{label}: index is not sorted — was the sort by presentation "
            "timestamp forgotten?"
        )
        assert len(index) == len(raw) and all(
            abs(a - b) <= 1e-6 for a, b in zip(index, sorted_values)
        ), (
            f"{label}: index does not match the demuxed timestamps "
            "put back in order"
        )

    print(f"  {sum(reordered)} source(s) sur {len(sources)} réordonnent vraiment")
    assert any(reordered), (
        "no control source comes out of order: nothing guards the sort here, and "
        "forgetting it would only be caught by the bit-exact round trip on the "
        "realistic H.264 source (absent?)"
    )
    decoder.close_all()


# ── variable frame rate: before/after ───────────────────────────────────────


def _instant_vfr(rank: int) -> float:
    """Presentation instant of the frame of rank `rank` in the VFR pattern.

    By CONSTRUCTION, not by querying the file: it is the `VFR_KEPT[rank]`-th frame of a 30 fps source, with
    its timestamp rounded to the millisecond by Matroska.
    """
    return round(VFR_KEPT[rank] / FPS / VFR_TICK) * VFR_TICK


def _correct_vfr_rank(t: float) -> int:
    """Rank of the frame VISIBLE at time `t`: the expected truth.

    The LAST frame whose presentation instant does not exceed `t`. `pts + duration` cannot be used: packet
    durations are all 0.033 s (checked) while real gaps reach 0.367 s, leaving HOLES.
    """
    visible = [
        rank for rank in range(len(VFR_KEPT))
        if _instant_vfr(rank) <= t + VFR_TICK / 2
    ]
    return visible[-1] if visible else 0


def _old_vfr_rank(t: float, dec) -> int:
    """The rank the OLD computation requested: `floor(t x fps)`, clamped.

    Reproduced exactly, epsilon included, so the "before" column is what really ran.
    """
    return max(0, min(math.floor(t * dec.fps + 1e-6), dec.frames - 1))


def test_pattern_vfr() -> None:
    """On a VARIABLE frame-rate source, the index shows the right frame.

    The before/after of the fix, in colors: frame rank `r` is the color encoding `VFR_KEPT[r]`. The old
    computation drifted silently (container says 30 fps, file has 13 frames per second). BOTH directions are
    checked: the new index is right everywhere and the old computation was wrong somewhere.
    """
    dec = video_decoder(PATTERN_VFR)
    print(f"  source annoncée à {dec.fps} i/s, index de {dec.frames} frames "
          f"pour {VFR_SOURCE_N / FPS:.3f} s")
    assert dec.frames == len(VFR_KEPT), (
        f"index of {dec.frames} frames, {len(VFR_KEPT)} expected — the "
        "VFR pattern does not have the expected shape"
    )

    scene = _scene([_video_layer(path=PATTERN_VFR, end=99.0)], duration=99.0)
    instants = (0.0, 0.100, 4 / FPS, 0.200, 0.300, 0.400, 14 / FPS,
                0.500, 0.700, 0.850, 0.900, 29 / FPS)
    drifted = 0
    for t in instants:
        correct = _correct_vfr_rank(t)
        old_rank = _old_vfr_rank(t, dec)
        new_rank = VFR_KEPT.index(_read_k(_pixels(render_frame(scene, t))))
        diff = _instant_vfr(old_rank) - _instant_vfr(correct)
        drifted += diff != 0.0
        print(
            f"  t={t:.4f} s │ avant rang {old_rank:2d} à {_instant_vfr(old_rank):.3f} s"
            f" │ après rang {new_rank:2d} à {_instant_vfr(new_rank):.3f} s"
            f" │ correct rang {correct:2d} à {_instant_vfr(correct):.3f} s"
            f" │ dérive d'avant {diff:+.3f} s"
        )
        assert new_rank == correct, (
            f"t={t}: the index shows rank {new_rank} "
            f"({_instant_vfr(new_rank):.3f} s), rank {correct} "
            f"({_instant_vfr(correct):.3f} s) is visible at that instant"
        )
    print(f"  {drifted} des {len(instants)} instants dérivaient avant la correction")
    assert drifted >= len(instants) // 2, (
        f"the old computation drifted on only {drifted} instants — the VFR "
        "pattern no longer exposes the defect, the check proves nothing"
    )
    decoder.close_all()


# ── sequential vs direct access: decoder state ──────────────────────────────


def test_sequential_vs_direct() -> None:
    """The same frames, in order then shuffled, are identical to the PIXEL.

    The shuffle holds duplicates on purpose: they exercise the last-frame memo, the one optimization able to
    serve a stale image silently.
    """
    scene = _scene([_video_layer(end=99.0)], duration=99.0)
    indices = list(range(120))

    decoder.close_all()
    ordered = {k: _pixels(render_frame(scene, k / FPS)) for k in indices}

    mixed = indices + indices[:30]
    random.Random(1234).shuffle(mixed)
    decoder.close_all()

    diffs = 0
    for k in mixed:
        frame = _pixels(render_frame(scene, k / FPS))
        if not (frame == ordered[k]).all():
            diffs += 1
            seen, ordered_k = _read_k(frame), _read_k(ordered[k])
            print(f"    frame {k} : désordre montre {seen}, l'ordre montrait {ordered_k}")
    print(
        f"  {len(indices)} frames dans l'ordre, {len(mixed)} en désordre "
        f"(dont {len(mixed) - len(indices)} doublons) → {diffs} divergence(s)"
    )
    assert diffs == 0, f"{diffs} frames differ between ordered and shuffled"

    # The shuffle must also show the RIGHT frame: both paths could be wrong together, so the
    # pattern settles it in absolute terms.
    wrong = [k for k in mixed if _read_k(ordered[k]) != k]
    assert not wrong, f"frames whose color does not match the index: {wrong[:5]}"
    print("  et chacune encode bien son propre index (mire absolue)")


# ── bit-exact round trip on a realistic H.264 source ────────────────────────


def test_round_trip_exact() -> None:
    """Without resizing, the layer lays down EXACTLY ffmpeg's bytes.

    1920x1080 scene, full-frame `stretch` layer: the box is the source pixel for pixel, so bit
    equality is structural, not luck, and proves `bgr0` hides no channel permutation.
    """
    if not REALISTIC.exists():
        print(f"  source H.264 réaliste absente ({REALISTIC}) — contrôle SAUTÉ")
        return

    dec = video_decoder(str(REALISTIC))
    src_w, src_h = dec.width, dec.height
    scene = _scene(
        [_video_layer(path=str(REALISTIC), end=99.0, fit="stretch")],
        w=src_w, h=src_h, duration=99.0,
    )
    for index in (0, 1, 37, 400, 1379):
        expected = _ffmpeg_extract(str(REALISTIC), index, src_w, src_h)
        raster = rasterize(scene.layers[0], src_w, src_h, index / FPS)
        seen = raster.image.tobytes()
        if seen == expected:
            print(f"  frame {index:5d} : {len(seen)} octets IDENTIQUES au bit")
            continue
        a = np.frombuffer(expected, dtype=np.uint8).astype(np.int16)
        b = np.frombuffer(seen, dtype=np.uint8).astype(np.int16)
        diff = np.abs(b - a)
        touched_count = int((diff.reshape(-1, 4).max(axis=1) > 0).sum())
        per_channel = diff.reshape(-1, 4).max(axis=0)
        raise AssertionError(
            f"frame {index} not bit-exact: max diff per channel "
            f"B={per_channel[0]} G={per_channel[1]} R={per_channel[2]} "
            f"filler={per_channel[3]}, {touched_count} pixels touched out of "
            f"{src_w * src_h} ({touched_count / (src_w * src_h):.4%})"
        )
    decoder.close_all()


# ── the decoded image is REALLY opaque ──────────────────────────────────────


def test_opaque_fill() -> None:
    """A decoded frame covers what it overlays, whatever its filler byte.

    The 4th byte of `bgr0` is filler and ffmpeg does not guarantee it: 0xFF from H.264, 0x00 from ffv1. A zero
    filler makes Skia read the image as transparent, SILENT unscaled, so BOTH placements are tested over a
    magenta background a truly opaque image must hide.
    """
    for label, box_rect in (("pose directe", (FRAMING_W, FRAMING_H)),
                           ("pose redimensionnée", (FRAMING_W // 2, FRAMING_H * 2))):
        box_w, box_h = box_rect
        raster = rasterize(
            _video_layer(path=FRAMING, end=99.0, fit="stretch"),
            box_w, box_h, 0.0,
        )
        surface = skia.Surface(box_w, box_h)
        canvas = surface.getCanvas()
        canvas.clear(skia.ColorMAGENTA)
        canvas.drawImage(raster.image, 0, 0)
        frame = _pixels(surface.makeImageSnapshot())
        # Magenta is the only place where red and blue are high and green is zero: the pattern has
        # none, so it can only come from the background.
        show_through = int((
            (frame[:, :, 0] > 200) & (frame[:, :, 1] < 60) & (frame[:, :, 2] > 200)
        ).sum())
        print(f"  {label:<22} boîte {box_w}×{box_h} : "
              f"{show_through} px de fond visibles à travers l'image")
        assert show_through == 0, (
            f"{label}: {show_through} px show the background through — the bgr0 "
            "filler byte is taken for a transparent alpha"
        )
    decoder.close_all()


# ── the three fits, measured on pixels ──────────────────────────────────────


def _fit_geometry(fit: str, box_w: int, box_h: int) -> dict:
    """What the PIXELS say about a fit, never what the model says."""
    scene = _scene(
        [_video_layer(path=FRAMING, end=99.0, fit=fit)],
        w=box_w, h=box_h, duration=99.0,
    )
    frame = _pixels(render_frame(scene, 0.0))
    painted = frame[:, :, :3].max(axis=2) > 0
    ys, xs = np.nonzero(painted)
    # The markers are the SOURCE's edges: pure green left, pure red right. Their presence says
    # whether the sides survived framing.
    green = (frame[:, :, 1] > 200) & (frame[:, :, 0] < 60) & (frame[:, :, 2] < 60)
    red = (frame[:, :, 0] > 200) & (frame[:, :, 1] < 60) & (frame[:, :, 2] < 60)
    return {
        "fill_ratio": painted.sum() / (box_w * box_h),
        "height": int(ys.max() - ys.min() + 1),
        "width": int(xs.max() - xs.min() + 1),
        "markers": bool(green.any()) and bool(red.any()),
    }


def _check_cover(measure: dict, box_w: int, box_h: int) -> None:
    """Fills the whole box, and CROPPED the sides (what separates `cover` from `stretch`)."""
    assert measure["fill_ratio"] == 1.0, "cover leaves holes"
    assert not measure["markers"], (
        "cover cropped nothing: the source edges are still there"
    )


def _check_contain(measure: dict, box_w: int, box_h: int) -> None:
    """Leaves bands, and keeps the source's full WIDTH."""
    expected = round(box_w * FRAMING_H / FRAMING_W)
    assert measure["fill_ratio"] < 1.0, "contain leaves no bands"
    assert measure["width"] == box_w, (
        f"contain: painted width {measure['width']}, box {box_w}"
    )
    assert abs(measure["height"] - expected) <= 1, (
        f"contain: painted height {measure['height']}, {expected} expected"
    )
    assert measure["markers"], "contain cropped the edges, it must not"


def _check_stretch(measure: dict, box_w: int, box_h: int) -> None:
    """Fills the whole box KEEPING the edges: it distorts instead of cropping."""
    assert measure["fill_ratio"] == 1.0, "stretch leaves holes"
    assert measure["markers"], "stretch cropped instead of distorting"


def test_fits() -> None:
    """A 16:9 source in a 9:16 box: `cover` crops, `contain` bands, `stretch` distorts."""
    box_w, box_h = 180, 320  # 9:16, and the framing source is 16:9
    checkers = {
        "cover": _check_cover,
        "contain": _check_contain,
        "stretch": _check_stretch,
    }
    for fit, fit_check in checkers.items():
        measure = _fit_geometry(fit, box_w, box_h)
        print(
            f"  {fit:<8} remplissage {measure['fill_ratio']:7.2%}  "
            f"zone peinte {measure['width']}×{measure['height']}  "
            f"marqueurs de bord {'présents' if measure['markers'] else 'rognés'}"
        )
        fit_check(measure, box_w, box_h)


# ── time bounds ─────────────────────────────────────────────────────────────


def test_time_bounds() -> None:
    """A video layer on `[1.0, 2.0)` at 30 fps occupies exactly frames 30 to 59."""
    scene = _scene([_video_layer(start=1.0, end=2.0)], duration=3.0)
    occupied = [
        k for k in range(round(scene.duration * FPS))
        if _pixels(render_frame(scene, k / FPS))[:, :, :3].max() > 0
    ]
    print(f"  frames non noires : {occupied[0]} à {occupied[-1]} ({len(occupied)} frames)")
    assert occupied == list(range(30, 60)), (
        f"occupied {occupied[0]}..{occupied[-1]}, 30..59 expected "
        "— half-open bound [start, end) not respected"
    )


# ── no orphan ffmpeg process ────────────────────────────────────────────────


def test_no_orphan_process() -> None:
    """One process open DURING the pass, none AFTER.

    Zero after proves no leak; one during proves we do not launch one per frame.
    """
    decoder.close_all()
    before = _ffmpeg_children()
    assert not before, f"ffmpeg processes were already lingering: {before}"

    scene = _scene([_video_layer(end=2.0)], duration=2.0)
    sequence = frames(scene)
    next(sequence)
    during = _ffmpeg_children()
    for _ in range(20):
        next(sequence)
    after_end = _ffmpeg_children()
    print(f"  pendant le parcours : {len(during)} ffmpeg, après 21 frames : "
          f"{len(after_end)} — et les mêmes PID : {during == after_end}")
    assert len(during) == 1, f"{len(during)} processes for one source"
    assert during == after_end, (
        f"the process changed between frame 1 and 21 ({during} → {after_end}) "
        "— one ffmpeg invocation per frame?"
    )

    list(sequence)  # exhaust the sequence: `frames` must close on exit
    after = _ffmpeg_children()
    print(f"  après épuisement de `frames()` : {len(after)} ffmpeg")
    assert not after, f"orphan processes after render: {after}"


# ── memory does not grow with duration ──────────────────────────────────────


def test_constant_memory() -> None:
    """Rendering 600 frames must not inflate resident memory."""
    scene = _scene([_video_layer(end=99.0)], duration=20.0)
    sequence = frames(scene)
    for _ in range(100):  # warm-up: initial allocations do not count
        next(sequence)
    baseline_kb = _rss_ko()
    milestones = []
    for k in range(500):
        next(sequence)
        if (k + 1) % 125 == 0:
            milestones.append((k + 101, _rss_ko()))
    decoder.close_all()
    for rendered_count, rss in milestones:
        print(f"  {rendered_count:4d} frames rendues : RSS {rss / 1024:8.1f} Mo "
              f"({(rss - baseline_kb) / 1024:+.1f} Mo)")
    growth = (milestones[-1][1] - baseline_kb) / 1024
    assert growth < 20.0, (
        f"memory grew by {growth:.1f} MB over 500 frames — "
        "something retains the frames"
    )


# ── Transform carries through video ─────────────────────────────────────────


def _centroid(frame: np.ndarray) -> tuple[float, float]:
    weights = frame[:, :, :3].max(axis=2).astype(np.float64)
    ys, xs = np.nonzero(weights)
    mass = weights[ys, xs]
    total = mass.sum()
    return (
        float((xs * mass).sum() / total + 0.5),
        float((ys * mass).sum() / total + 0.5),
    )


def test_transform_video() -> None:
    """Rotation, scale and opacity on a VIDEO layer, verified in numbers.

    `Transform` applies to the `Raster`, not the content, so video must inherit it with no extra line.
    """
    box_rect = dict(path=FRAMING, end=99.0, fit="stretch", x=30.0, y=35.0, w=40.0, h=30.0)
    scene_w = scene_h = 400

    def frame(transform: Transform) -> np.ndarray:
        layer = _video_layer(transform=transform, **box_rect)
        return _pixels(render_frame(_scene([layer], w=scene_w, h=scene_h), 0.0))

    rest = frame(Transform())
    rest_painted = int((rest[:, :, :3].max(axis=2) > 0).sum())
    expected = round(scene_w * 0.40) * round(scene_h * 0.30)
    print(f"  repos : {rest_painted} px peints (boîte {expected})")
    assert abs(rest_painted - expected) <= max(scene_w, scene_h), (
        f"at rest the video covers {rest_painted} px, {expected} expected"
    )

    # Rotation: a pure rotation PRESERVES the painted area.
    for angle in (15.0, 45.0, 90.0):
        seen = int((frame(Transform(rotation=angle))[:, :, :3].max(axis=2) > 0).sum())
        diff = (seen - rest_painted) / rest_painted
        print(f"  rotation {angle:5.1f}° : {seen} px peints ({diff:+.4%})")
        assert abs(diff) < 0.02, f"rotation {angle}°: area at {diff:+.4%}"

    # Scale: `scale_x = 2` doubles the painted width.
    ys, xs = np.nonzero(rest[:, :, :3].max(axis=2) > 0)
    rest_width = xs.max() - xs.min() + 1
    for factor in (2.0, 1.5):
        f = frame(Transform(scale_x=factor))
        _, xs2 = np.nonzero(f[:, :, :3].max(axis=2) > 0)
        rotated_width = xs2.max() - xs2.min() + 1
        ratio = rotated_width / rest_width
        print(f"  scale_x={factor} : largeur {rest_width} → {rotated_width} (×{ratio:.4f})")
        assert abs(ratio - factor) < 0.05, f"scale_x={factor} rendered ×{ratio:.4f}"

    # Translation: `dx`/`dy` move the centroid by exactly `dx`/`dy`.
    base = _centroid(rest)
    seen = _centroid(frame(Transform(dx=40.0, dy=-25.0)))
    print(f"  dx=+40 dy=-25 : barycentre {base[0]:.2f},{base[1]:.2f} → "
          f"{seen[0]:.2f},{seen[1]:.2f}")
    assert abs((seen[0] - base[0]) - 40.0) < 0.5, f"dx rendered {seen[0] - base[0]:+.3f}"
    assert abs((seen[1] - base[1]) - -25.0) < 0.5, f"dy rendered {seen[1] - base[1]:+.3f}"

    # Opacity: the pattern's middle gray is 128; at 0.4 opacity on black it must be 51. The
    # measurement, not the look, decides.
    center = (int(scene_h * 0.50), int(scene_w * 0.50))
    full = int(rest[center][0])
    translucent = int(frame(Transform(opacity=0.4))[center][0])
    print(f"  opacité 0,4 : canal R {full} → {translucent} "
          f"(attendu {round(full * 0.4)})")
    assert abs(translucent - full * 0.4) <= 2, (
        f"opacity: {translucent} instead of {round(full * 0.4)} — "
        "the paint does not carry through the video"
    )
    decoder.close_all()


# ── the two per-frame time figures ──────────────────────────────────────────


def _demo_scene(duration: float) -> Scene:
    """Reference scene for the measurements: 1080x1920 portrait, `cover`, one title."""
    title = Layer(
        id="t", kind="title", z=10, start=0.0, end=99.0,
        x=8.0, y=70.0, width=84.0, height=14.0,
        content=TitleContent(
            text="LE TEXTE SE DETACHE",
            font_id="anton", font_size=6.5,
            style=Style(
                fill=SolidFill(color="#FFFFFF"),
                strokes=[Stroke(width=0.5, fill=SolidFill(color="#000000"))],
                shadows=[Shadow(dx=0.3, dy=0.4, blur=0.6,
                                fill=SolidFill(color="#000000"))],
            ),
        ),
    )
    video = _video_layer(path=str(REALISTIC), end=99.0, fit="cover")
    return _scene([video, title], w=1080, h=1920, duration=duration)


@needs_fonts
def test_timing_figures() -> None:
    """Time per frame, sequential pass then shuffled direct access.

    No threshold: FIGURES to report. The one invariant asserted: shuffled access pays for repositioning so
    it must cost MORE (else the sequential pass was repositioning every frame).
    """
    if not REALISTIC.exists():
        print(f"  source H.264 réaliste absente ({REALISTIC}) — contrôle SAUTÉ")
        return

    count = 90
    scene = _demo_scene(count / FPS)

    decoder.close_all()
    t_start = time.perf_counter()
    for _ in frames(scene):
        pass
    sequential = (time.perf_counter() - t_start) / count * 1000

    indices = list(range(count))
    random.Random(7).shuffle(indices)
    decoder.close_all()
    t_start = time.perf_counter()
    for k in indices:
        render_frame(scene, k / FPS)
    shuffled_ms = (time.perf_counter() - t_start) / count * 1000
    decoder.close_all()

    print(f"  séquentiel 1080×1920 cover + titre : {sequential:7.2f} ms/frame")
    print(f"  accès direct désordonné            : {shuffled_ms:7.2f} ms/frame")
    print(f"  surcoût du repositionnement        : ×{shuffled_ms / sequential:.1f}")
    assert shuffled_ms > sequential, (
        "shuffled access costs no more than ordered — "
        "does the sequential pass reposition on every frame?"
    )


# Reads all source frames in a child process and prints how many it read before the first
# error (or the end).
_STDIN_READER = """
import sys
from spell.io.decoder import video_decoder, DecoderError
d = video_decoder(sys.argv[1])
n = len(d.instants)
read_count = 0
try:
    for i in range(n):
        d.image(i)
        read_count += 1
except DecoderError:
    pass
print(read_count, n)
"""


def _frames_read_with_stdin_q(path: str) -> tuple[int, int]:
    """(read, expected) by a child whose stdin carries a `q`."""
    env = {**os.environ, "PYTHONPATH": str(Path(decoder.__file__).parents[2])}
    output = subprocess.run(
        [sys.executable, "-c", _STDIN_READER, path],
        input=b"q\n" * 64, capture_output=True, env=env,
    ).stdout.split()
    return int(output[0]), int(output[1])


def test_stdin_ignored() -> None:
    """A `q` on the process's stdin must not truncate the read.

    ffmpeg reads stdin for keyboard commands and quits on `q`; without `-nostdin` the stream is cut
    silently. Falsified: without the option, this check sees fewer frames than expected.
    """
    read_count, expected_frames = _frames_read_with_stdin_q(PATTERN)
    print(f"  stdin « q » : {read_count}/{expected_frames} frames lues")
    assert expected_frames >= 200, f"source too short ({expected_frames}) to measure"
    assert read_count == expected_frames, (
        f"truncated read: {read_count}/{expected_frames} frames with a `q` on stdin"
    )


CHECKS = (
    test_stdin_ignored,
    test_pattern_time,
    test_sorted_index,
    test_pattern_vfr,
    test_different_frame_rate,
    test_sequential_vs_direct,
    test_round_trip_exact,
    test_opaque_fill,
    test_fits,
    test_time_bounds,
    test_no_orphan_process,
    test_constant_memory,
    test_transform_video,
    test_timing_figures,
)


def _make_realistic() -> None:
    """The synthetic H.264 source: `testsrc2` encoded High with B-frames."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "lavfi", "-i", f"testsrc2=size=1920x1080:rate=30:duration={REALISTIC_N / 30}",
            "-frames:v", str(REALISTIC_N), "-an", "-c:v", "libx264", "-profile:v", "high",
            "-preset", "veryfast", "-bf", "2", "-g", "60", "-pix_fmt", "yuv420p",
            str(REALISTIC),
        ],
        check=True,
    )


def setup_module(module=None) -> None:
    """Builds the sources once, before the first check (`pytest`)."""
    _make_pattern()
    _make_pattern_24()
    _make_pattern_vfr()
    _make_framing()
    _make_realistic()


if __name__ == "__main__":
    _make_pattern()
    _make_pattern_24()
    _make_pattern_vfr()
    _make_framing()
    _make_realistic()
    print(f"mire {PATTERN_N} frames {PATTERN_W}×{PATTERN_H} -> {PATTERN}")
    print(f"mire VFR {len(VFR_KEPT)} frames pour {VFR_SOURCE_N / FPS:.3f} s "
          f"-> {PATTERN_VFR}")
    print(f"mire de cadrage {FRAMING_W}×{FRAMING_H} (16:9) -> {FRAMING}\n")
    for check in CHECKS:
        print(check.__name__)
        check()
    decoder.close_all()
    print(f"OK — {len(CHECKS)} contrôles")
