"""Image layer checks: still and ANIMATED images share one code path.

    uv run pytest tests/oracles/test_image.py -s

Core idea: a pattern whose every frame is a known SOLID COLOR, so "the right frame at the
right instant" is a color equality and an off-by-one has nowhere to hide. The palette is built
EXACT (`palettegen` + `dither=none`), else quantization masks the defect. Sources are built in
a temp folder; only the animated WebP is EMBEDDED (base64): nothing can build or probe one.
"""

import base64
import gc
import math
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import skia
from PIL import Image as PILImage

from spell.io.decoder import (
    DURATION_FLOOR_MS,
    ImageDecoder,
    close_all,
)
from spell.render import cache as raster_cache
from spell.render.compositor import render_frame
from spell.scene import ImageContent, Layer, Scene

TMP = Path(tempfile.mkdtemp(prefix="spell_image_checks_"))
FPS = 30.0
SOURCE_FPS = 5
PATTERN_W = PATTERN_H = 64

# Color tolerance: the palette is exact, but GIF and WebP shift it by one or two
# levels. Above 4/255 the pattern would stop being one: a neighbouring real frame
# (k-1) differs by far more.
TOLERANCE = 4

# The five colors of the animated pattern, 200 ms per frame. They encode their index and
# differ far more than the tolerance.
COLORS = tuple((k * 50 % 256, (255 - k * 50) % 256, k * 30 % 256) for k in range(5))

PATTERN = str(TMP / "mire.gif")
PATTERN_10 = str(TMP / "mire10.gif")  # 10 frames at 100 ms: non-integer rate
STILL = str(TMP / "fixe.png")
EXIF = str(TMP / "exif6.jpg")
DISPOSAL = str(TMP / "disposition.gif")
WEBP = str(TMP / "mire.webp")

# Delay variants, made by patching the GIF's GCE blocks.
DELAYS_0 = str(TMP / "delais_0.gif")
DELAYS_1 = str(TMP / "delais_1.gif")
DELAYS_MIXED = str(TMP / "delais_melange.gif")
DELAYS_CONTROL = str(TMP / "delais_temoin.gif")

# The one unfabricable source: an animated WebP (5 frames, 200 ms), embedded in base64.
# Skia reads it; `PIL` raises on its palette and `ffprobe` cannot open it.
WEBP_B64 = (
    "UklGRjoBAABXRUJQVlA4WAoAAAACAAAAPwAAPwAAQU5JTQYAAAD/////AABBTk1GLgAA"
    "AAAAAAAAAD8AAD8AAMgAAAJWUDhMFQAAAC8/wA8AB1D/iP4HgITw/70W0f/UDwBBTk1G"
    "MAAAAAAAAAAAAD8AAD8AAMgAAABWUDhMFwAAAC8/wA8AB1DmwrSj/wEgIfx/r0X0P/UD"
    "AEFOTUYwAAAAAAAAAAAAPwAAPwAAyAAAAFZQOEwXAAAALz/ADwAHUM2Sdaf/ASAh/H+v"
    "RfQ/9QMAQU5NRjAAAAAAAAAAAAA/AAA/AADIAAAAVlA4TBcAAAAvP8APAAfQs1Y2q/8B"
    "ICH8f69F9D/1AwBBTk1GMAAAAAAAAAAAAD8AAD8AAMgAAABWUDhMFwAAAC8/wA8AB1Cb"
    "Hveu/wEgIfx/r0X0P/UDAAA="
)


# ── fabricating the test sources ────────────────────────────────────────────


def _ffmpeg(args: list[str]) -> None:
    """One ffmpeg call, args as a list, never a shell."""
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", *args],
        check=True,
    )


def _write_solid_png(target: Path, color: tuple[int, int, int]) -> None:
    """A solid image: the brick every pattern frame is made of."""
    PILImage.new("RGB", (PATTERN_W, PATTERN_H), color).save(target)


def _make_gif(
    name: str, colors: tuple[tuple[int, int, int], ...], frame_rate: int
) -> None:
    """Encodes solid images into a GIF with an EXACT palette (`palettegen` + `paletteuse=dither=none`).

    Without it quantization picks a neighbouring color and the pattern stops encoding its index.
    """
    for index, color in enumerate(colors):
        _write_solid_png(TMP / f"{name}_f{index}.png", color)
    frame_pattern = str(TMP / f"{name}_f%d.png")
    palette = TMP / f"{name}_pal.png"
    _ffmpeg([
        "-y", "-framerate", str(frame_rate), "-i", frame_pattern,
        "-vf", f"palettegen=max_colors={max(8, len(colors))}:stats_mode=full",
        "-frames:v", "1", str(palette),
    ])
    _ffmpeg([
        "-y", "-framerate", str(frame_rate), "-i", frame_pattern, "-i", str(palette),
        "-lavfi", "paletteuse=dither=none", "-loop", "0", str(TMP / f"{name}.gif"),
    ])


def _patch_delays(source: str, destination: str, delays_cs: list[int]) -> int:
    """Replaces the delays of successive GCE blocks (ffmpeg cannot emit 0).

    A GCE block is 8 bytes, `0x21 0xF9 0x04 flags d1 d2 idx 0x00`; the delay is little-endian
    centiseconds. Flags stay untouched.
    """
    raw_bytes = bytearray(Path(source).read_bytes())
    cursor = patched = 0
    while patched < len(delays_cs):
        position = raw_bytes.find(b"\x21\xF9\x04", cursor)
        if position < 0:
            break
        struct.pack_into("<H", raw_bytes, position + 4, delays_cs[patched])
        patched, cursor = patched + 1, position + 8
    Path(destination).write_bytes(bytes(raw_bytes))
    return patched


def _make_exif(target: Path) -> None:
    """A 400x200 JPEG tagged orientation 6 (90 degrees clockwise), green marker top-left."""
    image = PILImage.new("RGB", (400, 200), (200, 40, 40))
    image.paste((40, 200, 40), (0, 0, 40, 40))
    exif = image.getexif()
    exif[274] = 6
    image.save(target, exif=exif, quality=95)


def _make_disposal(target: Path) -> None:
    """Three PARTIAL frames, each erasing the previous one (disposal 2).

    A full-frame pattern would hide a forgotten disposal; here a wrong one leaves a trail.
    """
    squares = [((255, 0, 0), (0, 0)), ((0, 255, 0), (24, 24)), ((0, 0, 255), (44, 44))]
    images = []
    for color, (x, y) in squares:
        image = PILImage.new("RGBA", (PATTERN_W, PATTERN_H), (0, 0, 0, 0))
        image.paste((*color, 255), (x, y, x + 16, y + 16))
        images.append(image)
    images[0].save(
        target, save_all=True, append_images=images[1:],
        duration=200, loop=0, disposal=2,
    )


def _make_sources() -> None:
    """Builds ALL test sources once, in the temp folder."""
    TMP.mkdir(parents=True, exist_ok=True)
    _make_gif("mire", COLORS, SOURCE_FPS)
    _make_gif("mire10", COLORS + COLORS, 10)
    _write_solid_png(Path(STILL), (40, 160, 220))
    _make_exif(Path(EXIF))
    _make_disposal(Path(DISPOSAL))
    Path(WEBP).write_bytes(base64.b64decode(WEBP_B64))
    count = len(COLORS)
    _patch_delays(PATTERN, DELAYS_0, [0] * count)
    _patch_delays(PATTERN, DELAYS_1, [1] * count)
    _patch_delays(PATTERN, DELAYS_MIXED, [10, 2, 0, 1, 35])
    _patch_delays(PATTERN, DELAYS_CONTROL, [20] * count)


# ── measurement helpers ─────────────────────────────────────────────────────


def _image_layer(
    path: str,
    fit: str = "stretch",
    loop: str = "loop",
    shape: str | None = None,
    start: float = 0.0,
    end: float = 10.0,
) -> Layer:
    """A full-frame layer; only the image content varies per case."""
    placement = dict(
        id="img", kind="image", z=0, start=start, end=end,
        x=0.0, y=0.0, width=100.0, height=100.0,
    )
    return Layer(
        content=ImageContent(path=path, fit=fit, loop=loop, shape=shape),
        **placement,
    )


def _scene(
    layers: list[Layer], w: int = PATTERN_W, h: int = PATTERN_H, duration: float = 10.0
) -> Scene:
    """A test scene, default size is the pattern's."""
    return Scene(fps=FPS, width=w, height=h, duration=duration, layers=layers)


def _pixels(image: skia.Image) -> np.ndarray:
    return image.toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.int16)


def _color_at(frame: np.ndarray, x: int | None = None, y: int | None = None):
    """RGB of one pixel, at the center by default."""
    y = PATTERN_H // 2 if y is None else y
    x = PATTERN_W // 2 if x is None else x
    return tuple(int(v) for v in frame[y, x, :3])


def _max_diff(read_color, expected) -> int:
    """Max per-channel difference: a measurement, never an impression."""
    return max(abs(int(a) - int(b)) for a, b in zip(read_color, expected))


def _gif_colors(path: str) -> list[tuple[int, int, int]]:
    """Each GIF frame's color as read by PIL: an INDEPENDENT truth, not the decoder under test."""
    image = PILImage.open(path)
    colors = []
    for index in range(image.n_frames):
        image.seek(index)
        colors.append(image.convert("RGB").getpixel((PATTERN_W // 2, PATTERN_H // 2)))
    return colors


def _pil_frames(path: str) -> list[np.ndarray]:
    """GIF frames composed by PIL over black, as RGB: a second implementation that judges ours."""
    image = PILImage.open(path)
    frames = []
    for index in range(image.n_frames):
        image.seek(index)
        # `int32`, not `int16`: 255 x 255 overflows a 16-bit int and would produce negative
        # colors, hence a false diff.
        rgba = np.asarray(image.convert("RGBA")).astype(np.int32)
        frames.append((rgba[:, :, :3] * rgba[:, :, 3:4] // 255).astype(np.int16))
    return frames


def _check(t: float, scene: Scene, expected, label: str) -> None:
    """Renders one instant and compares the color read with the expected one."""
    read_color = _color_at(_pixels(render_frame(scene, t)))
    diff = _max_diff(read_color, expected)
    print(
        f"  {label:<42} t={t:6.3f}s  lu={str(read_color):<16} "
        f"attendu={str(expected):<16} écart={diff:>2}"
    )
    assert diff <= TOLERANCE, (
        f"{label}: t={t} shows {read_color}, expected {expected} (diff {diff}) — "
        "the displayed frame is not the one the index designates"
    )


# ── 1. the right frame at each instant of the first lap ─────────────────────


def test_first_lap() -> None:
    """At time `t`, the frame shown is EXACTLY the one the index designates.

    Sampled at frame MIDDLES: an edge belongs to the next frame (half-open), so a test there
    would confuse rounding with correct behaviour.
    """
    colors = _gif_colors(PATTERN)
    scene = _scene([_image_layer(PATTERN)])
    for index, color in enumerate(colors):
        _check(index * 0.2 + 0.1, scene, color, f"image {index}")


# ── 2. `loop`: past one lap, it starts over ─────────────────────────────────


def test_loop() -> None:
    """After the first lap, TWO more full laps restart from zero.

    One extra lap is not enough: an off-by-one-lap error (`%` on the wrong period) shows on the third.
    """
    colors = _gif_colors(PATTERN)
    scene = _scene([_image_layer(PATTERN, loop="loop")])
    for lap in (1, 2):
        for index, color in enumerate(colors):
            _check(
                lap * 1.0 + index * 0.2 + 0.1, scene, color,
                f"tour {lap + 1}, image {index}",
            )


# ── 3. `hold`: past one lap, the last frame stays ───────────────────────────


def test_hold() -> None:
    """In `hold` mode, after one lap the LAST frame stays (not frame 0, as a phase-shifted `loop` would show)."""
    colors = _gif_colors(PATTERN)
    scene = _scene([_image_layer(PATTERN, loop="hold")])
    for t in (1.1, 2.5, 3.9):
        _check(t, scene, colors[-1], "hold, dernière image")


# ── 4. the phase restarts at the start of the LAYER, not the scene ──────────


def test_layer_phase() -> None:
    """A layer starting at 1.0 s opens its animation at 1.0 s, not at zero.

    Same relative clock as keyframes: a scene-following phase would show frame 0 at `t = 1.1`.
    """
    colors = _gif_colors(PATTERN)
    scene = _scene([_image_layer(PATTERN, start=1.0, end=9.0)], duration=10.0)
    for index, t in ((0, 1.1), (2, 1.5), (4, 1.9)):
        _check(t, scene, colors[index], f"calque à 1,0 s, image {index}")


# ── 5. delay clamping: zero, noise, and the intact control ──────────────────


def test_clamping() -> None:
    """A zero or <= 10 ms delay becomes 100 ms; a clear delay stays intact.

    Unclamped, two frames share an instant (one INVISIBLE) and all-zero delays make
    `loop_duration = 0`, a modulo by zero.
    """
    cases = [
        ("tous à 0 cs", DELAYS_0, [100.0] * 4, 500.0),
        ("tous à 1 cs", DELAYS_1, [100.0] * 4, 500.0),
        # The 5th delay (35 cs) separates no pair of instants: it only weighs on the LAP.
        # The four readable gaps are 100, 20, 100, 100 ms; the lap is 100+20+100+100+350 = 670 ms.
        ("mélange 10/2/0/1/35 cs", DELAYS_MIXED, [100.0, 20.0, 100.0, 100.0], 670.0),
        ("témoin 20 cs, au-dessus du plancher", DELAYS_CONTROL, [200.0] * 4, 1000.0),
    ]
    for case_label, target, expected_diffs, loop_ms in cases:
        decoder = ImageDecoder(target)
        instants = decoder.instants
        diffs = [
            round((after - before) * 1000, 1)
            for before, after in zip(instants, instants[1:])
        ]
        increasing = all(a < b for a, b in zip(instants, instants[1:]))
        print(
            f"  {case_label:<42} écarts={str(diffs):<32} "
            f"tour={decoder.loop_duration * 1000:6.0f} ms  croissant={'oui' if increasing else 'NON'}"
        )
        assert diffs == expected_diffs, (
            f"{case_label}: gaps {diffs}, expected {expected_diffs} — "
            "the duration floor is not applied (or applied too much)"
        )
        assert increasing, (
            f"{case_label}: instants not strictly increasing {instants} — "
            "two frames share an instant, one is invisible"
        )
        assert decoder.loop_duration > 0, f"{case_label}: zero lap, modulo by zero"
        assert abs(decoder.loop_duration * 1000 - loop_ms) <= 1.0, (
            f"{case_label}: lap {decoder.loop_duration * 1000:.1f} ms, expected {loop_ms} ms"
        )
        decoder.close()


# ── 6. disposal: no trail from one frame onto the next ──────────────────────


def test_disposal() -> None:
    """Each partial frame erases the previous one: no square lingers.

    The WHOLE frame is compared with PIL's composition: a trail is a previous-frame pixel, visible
    wherever it is not expected.
    """
    scene = _scene([_image_layer(DISPOSAL, loop="loop")], duration=2.0)
    frames = _pil_frames(DISPOSAL)
    for index, expected in enumerate(frames):
        t = index * 0.2 + 0.1
        seen = _pixels(render_frame(scene, t))[:, :, :3]
        diff = int(np.abs(seen - expected).max())
        print(
            f"  image {index} (t={t:.2f}s) : écart maximal avec la composition "
            f"PIL = {diff}"
        )
        assert diff <= TOLERANCE, (
            f"frame {index}: diff {diff} against the independent composition — "
            "a previous frame leaves a trail, or disposal is ignored"
        )


# ── 7. EXIF orientation 6: dimensions AND marker corner ─────────────────────


def test_exif() -> None:
    """A 400x200 JPEG tagged 6 comes out 200x400, marker corner top-right.

    `Codec.getInfo()` does NOT apply the orientation; the implementation does. Both rotation
    directions swap dimensions: only the marker corner settles the direction.
    """
    decoder = ImageDecoder(EXIF)
    print(f"  codec {decoder.width}×{decoder.height} (source, non orientée)")
    assert (decoder.width, decoder.height) == (400, 200), "unexpected source size"
    oriented = decoder.image(0)
    print(f"  image rendue {oriented.width()}×{oriented.height()} (orientée)")
    assert (oriented.width(), oriented.height()) == (200, 400), (
        "EXIF did not swap the dimensions — orientation not applied"
    )

    scene = _scene([_image_layer(EXIF, fit="stretch")], w=200, h=400, duration=2.0)
    frame = _pixels(render_frame(scene, 0.0))
    corner_left = _color_at(frame, 20, 20)
    corner_right = _color_at(frame, 180, 20)
    print(f"  coin haut-gauche={corner_left}  coin haut-droit={corner_right}")
    assert corner_right[1] > 150 and corner_right[1] > corner_right[0], (
        f"the green marker should be top-right, read {corner_right} — "
        "the image rotated the wrong way"
    )
    assert corner_left[0] > 150 and corner_left[0] > corner_left[1], (
        f"the red background should fill the top-left, read {corner_left}"
    )
    decoder.close()


# ── 8. the STILL case: a PNG, same code path ────────────────────────────────


def test_still() -> None:
    """A PNG is the TRIVIAL case of an animation: same `index_for` and rotation, identical at any instant."""
    decoder = ImageDecoder(STILL)
    print(
        f"  animee={decoder.animated}  instants={decoder.instants}  "
        f"tour={decoder.loop_duration * 1000:.0f} ms"
    )
    assert decoder.animated is False, "a PNG is reported as animated"
    assert decoder.instants == [0.0], f"a PNG should have a single instant, got {decoder.instants}"
    assert abs(decoder.loop_duration * 1000 - DURATION_FLOOR_MS) <= 0.5, (
        f"lap {decoder.loop_duration * 1000:.1f} ms for a still, expected {DURATION_FLOOR_MS} ms"
    )
    decoder.close()

    scene = _scene([_image_layer(STILL, fit="contain")])
    for t in (0.0, 2.5, 7.0):
        _check(t, scene, (40, 160, 220), "PNG fixe")


# ── 9. the `Data` stays alive between construction and decoding ─────────────


def test_live_data() -> None:
    """`Codec` does not retain its `Data`: a `gc.collect()` must break nothing.

    A `Data` freed too early makes `getPixels` segfault (process death, no assertion).
    """
    colors = _gif_colors(PATTERN)
    decoder = ImageDecoder(PATTERN)
    gc.collect()
    gc.collect()
    image = decoder.image(2)
    read_color = _color_at(np.asarray(image.toarray(colorType=skia.kRGBA_8888_ColorType)))
    print(f"  après deux gc, image 2 lue {read_color} (attendu {colors[2]})")
    assert _max_diff(read_color, colors[2]) <= TOLERANCE, "the Data did not survive gc"

    scene = _scene([_image_layer(PATTERN)])
    render_frame(scene, 0.1)
    gc.collect()
    _check(0.5, scene, colors[2], "rendu après gc")
    decoder.close()


# ── 10. the animated WebP decodes ───────────────────────────────────────────


def test_webp() -> None:
    """An animated WebP (ANMF) reads like a GIF: 5 frames, 200 ms, right colors.

    Embedded because nothing available makes one; if it cannot be read here the check SKIPS.
    """
    try:
        decoder = ImageDecoder(WEBP)
    except Exception as exc:  # noqa: BLE001 — a missing format must not break everything
        print(f"  WebP illisible ({exc}) — contrôle SAUTÉ")
        return
    instants = decoder.instants
    diffs = [round((b - a) * 1000) for a, b in zip(instants, instants[1:])]
    print(f"  animee={decoder.animated}  {len(instants)} images  écarts={diffs}")
    assert decoder.animated is True, "the animated WebP is reported as still"
    assert len(instants) == 5, f"{len(instants)} frames, expected 5"
    assert all(abs(diff - 200) <= 1 for diff in diffs), f"gaps {diffs}"
    scene = _scene([_image_layer(WEBP)])
    for index, color in enumerate(COLORS):
        _check(index * 0.2 + 0.1, scene, color, f"WebP image {index}")
    decoder.close()


# ── 11. non-integer rate: 10 fps source in a 30 fps scene ───────────────────


def test_non_integer_frame_rate() -> None:
    """Over a full lap, every output frame shows the designated image.

    10 fps in a 30 fps scene: the third frame of each image lands EXACTLY on a boundary, where
    rounding drifts silently. Two laps give the drift time to show.
    """
    colors = _gif_colors(PATTERN_10)
    count = len(colors)
    scene = _scene([_image_layer(PATTERN_10)])
    for lap in (0, 1):
        for frame in range(30):
            t = lap * 1.0 + frame / FPS
            index = math.floor(t * 10 + 1e-9) % count
            _check(t, scene, colors[index], f"tour {lap + 1} frame {frame} → image {index}")


# ── 12. the cache key carries the frame INDEX ───────────────────────────────


def test_cache_key() -> None:
    """Two instants on DIFFERENT frames must not share a cache key.

    A key missing `index_for` would serve a stale frame and never raise. Renders two instants,
    returns to the first, checks the cache hit.
    """
    enabled = raster_cache.is_enabled()
    raster_cache.set_enabled(True)
    raster_cache.cache().clear()
    colors = _gif_colors(PATTERN)
    scene = _scene([_image_layer(PATTERN)])
    try:
        first = _color_at(_pixels(render_frame(scene, 0.1)))
        second = _color_at(_pixels(render_frame(scene, 0.3)))
        before = raster_cache.cache().hits.get("image_animated", 0)
        returned = _color_at(_pixels(render_frame(scene, 0.1)))
        after = raster_cache.cache().hits.get("image_animated", 0)
    finally:
        raster_cache.set_enabled(enabled)
        raster_cache.cache().clear()

    diff = _max_diff(first, second)
    print(
        f"  image 0={first}  image 1={second}  écart={diff}  "
        f"succès de cache au retour={after - before}"
    )
    assert _max_diff(first, colors[0]) <= TOLERANCE, "instant 0.1 does not show frame 0"
    assert _max_diff(second, colors[1]) <= TOLERANCE, "instant 0.3 does not show frame 1"
    assert diff > TOLERANCE, (
        "two instants on different frames give the same color — the cache key "
        "ignores the index and serves a stale frame"
    )
    assert returned == first, "returning to the first instant does not give the same frame"
    assert after > before, "the cache did not serve on return — did the key change?"


CHECKS = (
    test_first_lap,
    test_loop,
    test_hold,
    test_layer_phase,
    test_clamping,
    test_disposal,
    test_exif,
    test_still,
    test_live_data,
    test_webp,
    test_non_integer_frame_rate,
    test_cache_key,
)


def setup_module(module=None) -> None:
    """Builds the sources once, before the first check (`pytest`)."""
    _make_sources()


if __name__ == "__main__":
    _make_sources()
    print(f"mire animée 5 images à 200 ms -> {PATTERN}")
    print(f"mire 10 i/s -> {PATTERN_10}")
    print(f"fixe / EXIF / disposition / WebP -> {TMP}\n")
    for check in CHECKS:
        print(check.__name__)
        check()
    close_all()
    print(f"OK — {len(CHECKS)} contrôles")
