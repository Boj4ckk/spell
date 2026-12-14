"""Checks of the four DRAWING primitives: blend, color key, solid, caret.

    uv run pytest tests/oracles/test_primitive.py -s

No external source: each primitive is judged on colors and geometry the suite builds. Each check prints its
NUMBERS even when passing, so a break names the culprit (composite 128 instead of 192 = blend mode
replaced; a gray dying under one key and not another = threshold absolute again; caret at column 0 =
boundary never computed).

`test_blend_arithmetic` verifies an EQUALITY; it holds to the quantization level because Skia composes in
gamma-encoded RGB (measured: `screen(0.5, 0.5)` renders 192, i.e. 191.7 rounded, not the ~218 of a linear
composition).
"""

import math

import numpy as np
import skia

from spell.render import cache as raster_cache
from spell.render.color_key import chroma, distance_relative
from spell.render.compositor import BLEND_MODES, render_frame
from spell.render.rasterizer import LINE_HEIGHT, _align
from spell.scene import (
    Animation,
    Caret,
    ColorKey,
    GradientFill,
    GroupContent,
    Keyframe,
    Layer,
    Scene,
    SolidContent,
    SolidFill,
    Stroke,
    Style,
    TitleContent,
)
from spell.scene.layer import Blend
from spell.text.place import layout as text_layout
from tests.font_guard import needs_fonts

WIDTH, HEIGHT = 540, 960
FPS = 30.0

# Color tolerance, in levels out of 255. 1, not 0: Skia rounds to the nearest level
# (`screen(128, 128)` gives 192 for an exact 191.7), so strict equality would fail correct
# arithmetic on the last bit. Above 1 it stops being an equality: neighbouring blend modes
# differ by tens of levels.
TOLERANCE = 1

# GRADIENT tolerance, wider: ends are interpolated and anti-aliased at the shape edge, so
# the first pixel is never quite the declared color.
GRADIENT_TOLERANCE = 3

FONT_ID = "anton"


# ── measurement helpers ─────────────────────────────────────────────────────


def _pixels(image: skia.Image) -> np.ndarray:
    """Frame pixels as (H, W, 3), R, G, B channels.

    The compositor surface is `kBGRA_8888` (checked by introspection), so channels are reversed;
    otherwise red/blue-asymmetric checks would judge the opposite of what they think.
    """
    raw_bytes = np.frombuffer(image.tobytes(), np.uint8).reshape(
        image.height(), image.width(), 4
    )
    return raw_bytes[:, :, [2, 1, 0]]


def _at(image: skia.Image, x: int, y: int) -> tuple[int, int, int]:
    """(R, G, B) color of ONE pixel: the witness of an arithmetic equality."""
    return tuple(int(v) for v in _pixels(image)[y, x])


def _rgb(hex_color: str) -> tuple[int, int, int]:
    d = hex_color.lstrip("#")
    return tuple(int(d[i:i + 2], 16) for i in (0, 2, 4))


def _max_diff(a, b) -> int:
    return max(abs(int(x) - int(y)) for x, y in zip(a, b))


def _scene(layers: list[Layer], duration: float = 1.0) -> Scene:
    return Scene(
        width=WIDTH, height=HEIGHT, fps=FPS, duration=duration, layers=layers
    )


def _solid_layer(
    layer_id: str, z: int, color: str, x: float, y: float,
    w: float, h: float, **settings,
) -> Layer:
    """A plain solid layer: the brick of every blend check, with no text path involved."""
    return Layer(
        id=layer_id, kind="solid", z=z, start=0.0, end=99.0,
        x=x, y=y, width=w, height=h,
        content=SolidContent(style=Style(fill=SolidFill(color=color))),
        **settings,
    )


def _pair(backdrop: str, top: str, blend: str) -> skia.Image:
    """Two full-box solids, the second blended onto the first.

    Full BOX, not full frame: the bare-backdrop margin gives both the composed color and the
    backdrop alone in one render, catching a blend that spills over.
    """
    return render_frame(
        _scene([
            _solid_layer("backdrop", 0, backdrop, 0.0, 0.0, 100.0, 100.0),
            _solid_layer("upper", 1, top, 20.0, 20.0, 60.0, 60.0, blend=blend),
        ]),
        0.0,
    )


# Center of the composed area, and a bare-backdrop point, in pixels.
CENTER = (WIDTH // 2, HEIGHT // 2)
OFF_CENTER = (WIDTH // 20, HEIGHT // 20)


# ── 1. blend: an arithmetic equality ────────────────────────────────────────


def _separable(mode: str, a: float, b: float) -> float:
    """CSS/PDF formula of a separable mode, on one channel in [0, 1].

    `a` is the BACKDROP, `b` the source. `overlay` and `hard-light` are the same calculation with
    roles swapped, a mix-up invisible when only `a == b` is tested (this suite's colors avoid it).
    """
    formulas = {
        'multiply': lambda: a * b,
        'screen': lambda: 1 - (1 - a) * (1 - b),
        'plus': lambda: min(1.0, a + b),
        'darken': lambda: min(a, b),
        'lighten': lambda: max(a, b),
        'difference': lambda: abs(a - b),
        'exclusion': lambda: a + b - 2 * a * b,
        'overlay': lambda: _separable('hard-light', b, a),
        'hard-light': lambda: (
            2 * a * b if b <= 0.5 else 1 - 2 * (1 - a) * (1 - b)
        ),
        'color-dodge': lambda: 1.0 if b >= 1.0 else min(1.0, a / (1 - b)),
        'color-burn': lambda: 0.0 if b <= 0.0 else 1 - min(1.0, (1 - a) / b),
    }
    return formulas[mode]()


def _expected_composite(mode: str, backdrop: str, top: str) -> tuple[int, int, int]:
    """Predicted composite color, channel by channel, 8-bit."""
    return tuple(
        round(255 * _separable(mode, f / 255, d / 255))
        for f, d in zip(_rgb(backdrop), _rgb(top))
    )


# Two clearly ASYMMETRIC colors, distinct on all three channels. `a == b` would make
# `multiply`, `darken` and `color-burn` indistinguishable from several neighbours, and a gray
# would let an R<->B swap through.
BACKDROP_TRIAL = "#4080C0"
TOP_TRIAL = "#C06020"


def test_blend_arithmetic() -> None:
    """The composite MUST equal the formula, to the quantization level.

    The best oracle of the four primitives: no judgment, reference image or chosen threshold. Covers the
    eleven separable modes with closed formulas; the five others (`soft-light`, four non-separable) are in
    `test_blend_catalog`.
    """
    for mode in (
        'multiply', 'screen', 'plus', 'darken', 'lighten',
        'difference', 'exclusion', 'overlay', 'hard-light',
        'color-dodge', 'color-burn',
    ):
        expected = _expected_composite(mode, BACKDROP_TRIAL, TOP_TRIAL)
        actual = _at(_pair(BACKDROP_TRIAL, TOP_TRIAL, mode), *CENTER)
        print(f"  {mode:<12} attendu {expected}  obtenu {actual}")
        assert _max_diff(expected, actual) <= TOLERANCE, (
            f"{mode}: composite is {actual} instead of {expected} — "
            "blend mode miswired, or composed in LINEAR instead of gamma "
            "(a linear composition would render noticeably lighter)"
        )


def test_blend_catalog() -> None:
    """All sixteen model modes exist and none is a synonym of another.

    Two failures no formula catches: a `Literal` name missing from the table (`KeyError` at first
    use) and two names on one `skia.BlendMode` (`color-burn` silently rendered for `color-dodge`).
    """
    names = [n for n in Blend.__args__ if n != 'normal']
    assert set(names) == set(BLEND_MODES), (
        f"model and table diverge: {set(names) ^ set(BLEND_MODES)}"
    )
    assert len(set(BLEND_MODES.values())) == len(BLEND_MODES), (
        "two model modes map to the SAME Skia mode"
    )
    renders = {
        mode: _at(_pair(BACKDROP_TRIAL, TOP_TRIAL, mode), *CENTER) for mode in names
    }
    bare = _at(_pair(BACKDROP_TRIAL, TOP_TRIAL, 'normal'), *CENTER)
    print(f"  {len(names)} modes, 'normal' rend {bare}")
    print("  non séparables : " + "  ".join(
        f"{m}={renders[m]}" for m in ('hue', 'saturation', 'color', 'luminosity')
    ))
    assert bare == _rgb(TOP_TRIAL), (
        f"'normal' renders {bare} instead of the source {_rgb(TOP_TRIAL)} — an "
        "unblended opaque layer must cover, not mix"
    )
    for mode, value in renders.items():
        assert _max_diff(value, bare) > TOLERANCE, (
            f"{mode} renders the same as 'normal' — it is not applied"
        )


def test_blend_outside_area() -> None:
    """Blending touches ONLY the layer box: the bare backdrop stays EXACTLY unchanged under all sixteen modes."""
    expected = _rgb(BACKDROP_TRIAL)
    for mode in BLEND_MODES:
        actual = _at(_pair(BACKDROP_TRIAL, TOP_TRIAL, mode), *OFF_CENTER)
        assert actual == expected, (
            f"{mode}: bare backdrop is {actual} instead of {expected} — the "
            "blend spills outside the layer box"
        )
    print(f"  fond nu intact sous les {len(BLEND_MODES)} modes : {expected}")


def test_blend_group() -> None:
    """A group blends its COMPOSITION, not each child.

    Visible only where two children overlap. Two OPAQUE grays each at `plus` add TWICE to the backdrop; in a
    `plus` group they compose first (the top covers the lower), then add ONCE. The one-gray difference is read.
    """
    gray = "#303030"
    children = [
        _solid_layer("a", 1, gray, 20.0, 20.0, 50.0, 50.0),
        _solid_layer("b", 2, gray, 30.0, 30.0, 50.0, 50.0),
    ]
    group = Layer(
        id="g", kind="group", z=1, start=0.0, end=99.0,
        x=0.0, y=0.0, width=100.0, height=100.0,
        content=GroupContent(children=children),
        blend='plus',
    )
    backdrop = _solid_layer("backdrop", 0, BACKDROP_TRIAL, 0.0, 0.0, 100.0, 100.0)
    per_group = _at(render_frame(_scene([backdrop, group]), 0.0), *CENTER)

    separate = [
        _solid_layer("a", 1, gray, 20.0, 20.0, 50.0, 50.0, blend='plus'),
        _solid_layer("b", 2, gray, 30.0, 30.0, 50.0, 50.0, blend='plus'),
    ]
    per_layer = _at(render_frame(_scene([backdrop, *separate]), 0.0), *CENTER)

    base = _rgb(BACKDROP_TRIAL)
    g = _rgb(gray)
    expected_group = tuple(min(255, b + v) for b, v in zip(base, g))
    expected_layer = tuple(min(255, b + v + v) for b, v in zip(base, g))
    print(f"  groupe {per_group} (attendu {expected_group})  "
          f"calques séparés {per_layer} (attendu {expected_layer})")
    assert _max_diff(per_group, expected_group) <= TOLERANCE, (
        f"the group renders {per_group} instead of {expected_group} — is the mode "
        "applied to each child rather than to their composition?"
    )
    assert _max_diff(per_layer, expected_layer) <= TOLERANCE, (
        f"separate layers render {per_layer} instead of {expected_layer}"
    )
    assert per_group != per_layer, (
        "the group and two separate layers render the same — the mode is "
        "applied child by child, and precomposition is useless"
    )


def test_blend_short_circuit() -> None:
    """`normal` without keying takes EXACTLY the old path: the paint is `None`, not an empty `Paint`.

    A bare `skia.Paint()` engages its own render path and breaks bit-identity.
    """
    from spell.render.compositor import _is_neutral, _layer_paint

    layer = _solid_layer("x", 0, "#FFFFFF", 0.0, 0.0, 10.0, 10.0)
    assert _is_neutral(layer), "a layer without blend or key is not neutral"
    assert _layer_paint(layer, 1.0) is None, (
        "a plain neutral layer builds a paint — the bit-exact path "
        "is broken"
    )
    assert _layer_paint(layer, 0.5) is not None, "opacity must still count"
    layer.blend = 'screen'
    assert not _is_neutral(layer)
    assert _layer_paint(layer, 1.0) is not None
    print("  pinceau None sans fusion ni clef, non-None dès qu'il y a de quoi")


# ── 2. color keying ─────────────────────────────────────────────────────────


KEY_SATURATED = "#00FF00"
KEY_MEDIUM = "#00A000"


def _keyed(color: str, key: ColorKey) -> tuple[int, int, int]:
    """Color of a keyed solid placed on BLACK, where the result is `source x coverage` and coverage reads directly."""
    return _at(
        render_frame(
            _scene([
                _solid_layer("patch", 1, color, 20.0, 20.0, 60.0, 60.0, color_key=key)
            ]),
            0.0,
        ),
        *CENTER,
    )


def _expected_coverage(color: str, key_color: str, tol: float, soft: float) -> float:
    """Coverage predicted by the model, from the RELATIVE distance."""
    d = distance_relative(color, key_color)
    return max(0.0, min(1.0, (d - tol) / max(soft, 1e-6)))


def test_keying_curve() -> None:
    """Alpha after keying follows the announced curve, patch by patch.

    `despill = 0` on purpose: it isolates the RAMP; despill would blur the coverage reading.
    """
    tol, soft = 0.2, 0.4
    key = lambda c: ColorKey(color=c, tolerance=tol, softness=soft, despill=0.0)
    cases = [
        (KEY_SATURATED, "la clef elle-même : tout part"),
        ("#00A000", "même teinte, moins saturée : à mi-rampe"),
        ("#00D000", "même teinte, presque la clef"),
        ("#808080", "neutre : distance 1,0, tout reste"),
        ("#FF0000", "teinte opposée : tout reste"),
    ]
    for color, remark in cases:
        expected_cov = _expected_coverage(color, KEY_SATURATED, tol, soft)
        actual_color = _keyed(color, key(KEY_SATURATED))
        predicted = tuple(round(v * expected_cov) for v in _rgb(color))
        print(f"  {color}  d={distance_relative(color, KEY_SATURATED):.3f}  "
              f"couverture attendue {expected_cov:.3f}  {predicted} vs {actual_color}  "
              f"— {remark}")
        assert _max_diff(predicted, actual_color) <= TOLERANCE + 1, (
            f"{color}: {actual_color} instead of {predicted} — the ramp "
            f"(tolerance={tol}, softness={soft}) is not the model's"
        )


def test_saturated_or_not_key() -> None:
    """The same setting behaves the same under two keys of different saturation.

    Contains ffmpeg's flaw: `vf_chromakey` uses an ABSOLUTE radius and a neutral pixel sits at the chroma-plane
    center, so its distance to the key IS the key's SATURATION (smoke eaten under a medium key, spared under a
    vivid one). Same gray and tolerance, keys differing only in saturation: relative thresholds spare the gray
    identically, absolute ones kill it on one.
    """
    gray = "#808080"
    key = lambda c: ColorKey(color=c, tolerance=0.4, softness=0.4, despill=0.0)
    under_saturated = _keyed(gray, key(KEY_SATURATED))
    under_medium = _keyed(gray, key(KEY_MEDIUM))

    absolute = [
        math.hypot(*(p - k for p, k in zip(chroma(gray), chroma(key_color))))
        for key_color in (KEY_SATURATED, KEY_MEDIUM)
    ]
    relative = [distance_relative(gray, c) for c in (KEY_SATURATED, KEY_MEDIUM)]
    print(f"  distances ABSOLUES du gris : {absolute[0]:.3f} (clef saturée) vs "
          f"{absolute[1]:.3f} (clef moyenne) — rapport {absolute[0]/absolute[1]:.2f}")
    print(f"  distances RELATIVES        : {relative[0]:.3f} vs {relative[1]:.3f}")
    print(f"  gris rendu : {under_saturated} vs {under_medium}")

    assert abs(relative[0] - relative[1]) < 1e-6, (
        "relative distances differ — normalization by the key's chroma "
        "norm is not applied"
    )
    assert absolute[0] / absolute[1] > 1.4, (
        "absolute distances do not differ enough: the test case no longer "
        "demonstrates anything, pick two more contrasted keys"
    )
    assert under_saturated == under_medium, (
        f"gray renders {under_saturated} under the saturated key and {under_medium} "
        "under the medium key — thresholds are ABSOLUTE again"
    )
    assert _max_diff(under_saturated, _rgb(gray)) <= TOLERANCE, (
        f"gray is eaten into ({under_saturated}) though its distance is 1.0 and "
        "tolerance + softness = 0.8"
    )


def _luma(color) -> float:
    """BT.601 luminance of a color: what despill must preserve."""
    r, v, b = color
    return 0.299 * r + 0.587 * v + 0.114 * b


def test_despill() -> None:
    """The residual cast goes, the pixel's lightness stays.

    Despill removes the chroma part ALIGNED with the key, in the chrominance plane, so at CONSTANT luminance.
    Double oracle, since a darkening despill also "works": NEUTRALITY (R ~ G ~ B) and luminance conservation.
    """
    greenish = "#C0FFC0"
    without_despill = _keyed(greenish, ColorKey(
        color=KEY_SATURATED, tolerance=0.2, softness=0.3, despill=0.0))
    with_despill = _keyed(greenish, ColorKey(
        color=KEY_SATURATED, tolerance=0.2, softness=0.3, despill=1.0))
    print(f"  {greenish} : sans despill {without_despill} (écart canaux "
          f"{max(without_despill) - min(without_despill)})  avec despill {with_despill} (écart "
          f"{max(with_despill) - min(with_despill)})")
    print(f"  luminance {_luma(without_despill):.1f} → {_luma(with_despill):.1f}")
    assert max(without_despill) - min(without_despill) > 40, (
        "the test patch is no longer tinted enough to demonstrate anything"
    )
    assert max(with_despill) - min(with_despill) <= 2, (
        f"after despill the pixel is still {with_despill} — the cast aligned with "
        "the key is not removed"
    )
    assert abs(_luma(with_despill) - _luma(without_despill)) <= 2.0, (
        f"luminance goes from {_luma(without_despill):.1f} to {_luma(with_despill):.1f} — "
        "despill touches luma instead of chrominance alone"
    )


def test_keying_opposite() -> None:
    """A hue OPPOSITE to the key is neither cut nor despilled.

    The chroma projection on the key direction is NEGATIVE for an opposite hue (magenta under green); without
    the shader's clamp to zero despill would REINFORCE it: invisible on a green set, glaring on a red subject.
    """
    magenta = "#FF00FF"
    key = ColorKey(color=KEY_SATURATED, tolerance=0.2, softness=0.3, despill=1.0)
    actual = _keyed(magenta, key)
    print(f"  {magenta} sous une clef verte, despill plein → {actual}")
    assert _max_diff(actual, _rgb(magenta)) <= TOLERANCE, (
        f"{actual} instead of {_rgb(magenta)} — the projection on the key "
        "direction is not clamped to zero"
    )


def test_neutral_key_rejected() -> None:
    """A gray key is refused with a MESSAGE, not a division by zero.

    Key-to-neutral distance is the relative model's denominator, so a chroma-less key has no meaningful
    threshold; letting it through would put `inf`/`NaN` in the shader.
    """
    from spell.render.color_key import color_filter

    for neutral in ("#808080", "#FFFFFF", "#000000"):
        try:
            color_filter(ColorKey(color=neutral))
        except ValueError as error:
            assert "NEUTRAL" in str(error)
        else:
            raise AssertionError(f"neutral key {neutral} was accepted")
    print("  #808080, #FFFFFF et #000000 refusées avec un message")


# ── 3. the solid ────────────────────────────────────────────────────────────


# Percentages chosen to land on INTEGERS: 20 % of 540 = 108, 30 % of 960 = 288. A
# fractional edge would be anti-aliased and the exact pixel count would stop being exact.
SOLID_X, SOLID_Y, SOLID_W, SOLID_H = 20.0, 30.0, 40.0, 25.0


def test_solid_geometry() -> None:
    """A solid of known size: EXACT pixel count and EXACT color.

    A one-pixel offset (edge once too many, origin taken from the rasterized surface, not the box) slips past
    "there is white": hence a count against `width x height`, no margin.
    """
    color = "#FFD60A"
    frame = render_frame(
        _scene([_solid_layer("a", 1, color, SOLID_X, SOLID_Y, SOLID_W, SOLID_H)]), 0.0
    )
    pixels = _pixels(frame)
    expected_w = round(SOLID_W / 100 * WIDTH)
    expected_h = round(SOLID_H / 100 * HEIGHT)
    mask = np.all(pixels == np.array(_rgb(color), np.uint8), axis=2)
    ys, xs = np.nonzero(mask)
    box_rect = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    expected_cov = (
        round(SOLID_X / 100 * WIDTH), round(SOLID_Y / 100 * HEIGHT),
        round(SOLID_X / 100 * WIDTH) + expected_w,
        round(SOLID_Y / 100 * HEIGHT) + expected_h,
    )
    print(f"  {int(mask.sum())} pixels exacts (attendu "
          f"{expected_w * expected_h})  boîte {box_rect} (attendue {expected_cov})")
    assert int(mask.sum()) == expected_w * expected_h, (
        f"{int(mask.sum())} pixels of the exact color instead of "
        f"{expected_w * expected_h} — edge clipped, overflowing, or color altered"
    )
    assert box_rect == expected_cov, f"the solid is placed at {box_rect} instead of {expected_cov}"


def test_solid_gradient() -> None:
    """A gradient: both ENDS equal the declared colors.

    At 0 degrees it runs left to right: the first and last pixels of the middle row are the only
    places the declared color appears as is.
    """
    start_color, end_color = "#FF2A00", "#0A5CFF"
    layer = Layer(
        id="d", kind="solid", z=1, start=0.0, end=99.0,
        x=SOLID_X, y=SOLID_Y, width=SOLID_W, height=SOLID_H,
        content=SolidContent(style=Style(fill=GradientFill(
            stops=[(0.0, start_color), (1.0, end_color)], angle=0.0
        ))),
    )
    frame = render_frame(_scene([layer]), 0.0)
    x0 = round(SOLID_X / 100 * WIDTH)
    x1 = x0 + round(SOLID_W / 100 * WIDTH) - 1
    y = round((SOLID_Y + SOLID_H / 2) / 100 * HEIGHT)
    left_color, right_color = _at(frame, x0, y), _at(frame, x1, y)
    print(f"  gauche {left_color} (attendu {_rgb(start_color)})  "
          f"droite {right_color} (attendu {_rgb(end_color)})")
    assert _max_diff(left_color, _rgb(start_color)) <= GRADIENT_TOLERANCE, (
        f"the left end is {left_color} instead of {_rgb(start_color)}"
    )
    assert _max_diff(right_color, _rgb(end_color)) <= GRADIENT_TOLERANCE, (
        f"the right end is {right_color} instead of {_rgb(end_color)}"
    )


def test_solid_circle() -> None:
    """`shape='circle'` inscribes the ELLIPSE in the box, corners included.

    Proved by AREA and corners: a forgotten `drawOval` leaves a rectangle (area 1.0 instead of
    π/4 = 0.785); a mask applied after drawing leaves full corners.
    """
    color = "#FFFFFF"
    layer = Layer(
        id="r", kind="solid", z=1, start=0.0, end=99.0,
        x=SOLID_X, y=SOLID_Y, width=SOLID_W, height=SOLID_H,
        content=SolidContent(
            style=Style(fill=SolidFill(color=color)), shape="circle"
        ),
    )
    pixels = _pixels(render_frame(_scene([layer]), 0.0))
    x0, y0 = round(SOLID_X / 100 * WIDTH), round(SOLID_Y / 100 * HEIGHT)
    w, h = round(SOLID_W / 100 * WIDTH), round(SOLID_H / 100 * HEIGHT)
    painted_px = int((pixels.max(axis=2) > 127).sum())
    share = painted_px / (w * h)
    corner = tuple(int(v) for v in pixels[y0 + 1, x0 + 1])
    center = tuple(int(v) for v in pixels[y0 + h // 2, x0 + w // 2])
    print(f"  aire {painted_px}/{w * h} = {share:.3f} (π/4 = {math.pi / 4:.3f})  "
          f"coin {corner}  centre {center}")
    assert abs(share - math.pi / 4) < 0.01, (
        f"painted area is {share:.3f} of the box instead of π/4 — the shape "
        "is not the inscribed ellipse"
    )
    assert corner == (0, 0, 0), f"corner is {corner}: the shape spills outside the ellipse"
    assert center == _rgb(color), f"center is {center}"


def test_solid_styled() -> None:
    """The solid inherits the WHOLE effect pipeline of `Style`.

    Asserts a stroke really OVERFLOWS the box, proving the rasterized surface margin is computed.
    """
    layer = Layer(
        id="h", kind="solid", z=1, start=0.0, end=99.0,
        x=SOLID_X, y=SOLID_Y, width=SOLID_W, height=SOLID_H,
        content=SolidContent(style=Style(
            fill=SolidFill(color="#101010"),
            strokes=[Stroke(width=1.0, fill=SolidFill(color="#FF00FF"))],
        )),
    )
    pixels = _pixels(render_frame(_scene([layer]), 0.0))
    x0, y0 = round(SOLID_X / 100 * WIDTH), round(SOLID_Y / 100 * HEIGHT)
    thickness = 1.0 / 100 * HEIGHT
    outside = tuple(int(v) for v in pixels[y0 + 10, x0 - round(thickness / 3)])
    print(f"  contour d'épaisseur {thickness:.1f} px : pixel hors boîte {outside}")
    assert outside[0] > 100 and outside[2] > 100, (
        f"nothing painted outside the box ({outside}) — the stroke is clipped, "
        "so the surface margin was not computed"
    )


# ── 4. the caret ────────────────────────────────────────────────────────────


CARET_TEXT = "ABCDEF"
CARET_COLOR = "#FF00FF"
CARET_X, CARET_Y, CARET_W, CARET_H = 5.0, 40.0, 90.0, 12.0
CARET_SIZE = 5.0


def _caret_title(position: float, animation=None) -> Layer:
    """A white title, left- and top-aligned, with its magenta caret.

    Left/top because the oracle compares a PIXEL COLUMN to a text-engine advance: centering would
    make the expected value depend on the typed letters.
    """
    return Layer(
        id="t", kind="title", z=1, start=0.0, end=99.0,
        x=CARET_X, y=CARET_Y, width=CARET_W, height=CARET_H,
        content=TitleContent(
            text=CARET_TEXT, font_id=FONT_ID, font_size=CARET_SIZE,
            style=Style(fill=SolidFill(color="#FFFFFF")),
            horizontal_align="left", vertical_align="top",
            caret=Caret(
                style=Style(fill=SolidFill(color=CARET_COLOR)),
                width=0.06,
                position=[Keyframe(0.0, position)],
                animation=animation,
            ),
        ),
    )


def _measure_advances() -> list[float]:
    """Pen advance before EACH character, measured by the text engine.

    The check's independent instrument: redoes the layout with the rasterizer's parameters and
    rereads HarfBuzz's pen positions. The last value is the whole line's advance.
    """
    font_px = CARET_SIZE / 100 * HEIGHT
    box_w = round(CARET_W / 100 * WIDTH)
    box_h = round(CARET_H / 100 * HEIGHT)
    layout = text_layout(
        CARET_TEXT, FONT_ID, font_px, box_w, LINE_HEIGHT * font_px, "break_word"
    )
    _align(_caret_title(0.0).content, layout, box_w, box_h)
    per_source = {}
    for line in layout.lines:
        for run in line.runs:
            for px, cluster in zip(run.positions, run.clusters):
                per_source.setdefault(run.source + cluster, line.x + run.dx + px)
    layout_line = layout.lines[-1]
    return [per_source[i] for i in range(len(CARET_TEXT))] + [
        layout_line.x + layout_line.width
    ]


def _caret_mask(frame: skia.Image) -> np.ndarray:
    """Boolean mask of caret pixels, recognized by their COLOR.

    The caret is the only magenta in the scene: found by hue, not position, so PIXELS measure what the model
    computed. All caret measures start here, so their thresholds cannot drift apart.
    """
    pixels = _pixels(frame).astype(np.int16)
    return (
        (pixels[:, :, 0] > 120) & (pixels[:, :, 1] < 90) & (pixels[:, :, 2] > 120)
    )


def _caret_column(frame: skia.Image) -> int | None:
    """Leftmost column where the caret is painted, or `None`."""
    xs = np.nonzero(_caret_mask(frame).any(axis=0))[0]
    return int(xs.min()) if len(xs) else None


@needs_fonts
def test_caret_advance() -> None:
    """Caret position EQUALS the advance of the text crossed.

    Two independent measures: the frame's magenta pixels and the text engine's pen advances. A caret
    stuck at the origin would measure the box's column for every fraction.
    """
    advances = _measure_advances()
    base = CARET_X / 100 * WIDTH
    count = len(CARET_TEXT)
    for units_crossed in range(count + 1):
        # Mid-cell fraction, so the rounding of `caret_unit` is not exercised here:
        # `test_caret_unit` does that.
        position = units_crossed / count + 0.5 / count if units_crossed < count else 1.0
        expected = round(base + advances[units_crossed])
        measure = _caret_column(render_frame(_scene([_caret_title(position)]), 0.0))
        print(f"  unité {units_crossed}  position {position:.3f}  "
              f"colonne {measure} (attendue {expected})")
        assert measure is not None, f"no caret drawn at position {position}"
        assert abs(measure - expected) <= 1, (
            f"caret is at column {measure} instead of {expected} — the crossed-text boundary "
            "is not the text engine's"
        )


@needs_fonts
def test_caret_unit() -> None:
    """When the boundary advances ONE unit, the caret advances that unit's advance.

    The differential property catches what absolute position lets through: a caret keyed to the next or
    previous unit is right at one end only.
    """
    advances = _measure_advances()
    count = len(CARET_TEXT)
    columns = [
        _caret_column(render_frame(
            _scene([_caret_title(units_crossed / count + 0.5 / count)]), 0.0
        ))
        for units_crossed in range(count)
    ]
    for units_crossed in range(count - 1):
        measured_step = columns[units_crossed + 1] - columns[units_crossed]
        expected_step = advances[units_crossed + 1] - advances[units_crossed]
        print(f"  « {CARET_TEXT[units_crossed]} » : pas de {measured_step} px "
              f"(avance du glyphe {expected_step:.2f} px)")
        assert abs(measured_step - expected_step) <= 1, (
            f"caret advances {measured_step} px for '{CARET_TEXT[units_crossed]}' "
            f"while this glyph advances {expected_step:.2f} px"
        )


def _magenta_band(frame: skia.Image) -> tuple[int, int]:
    """Extreme columns where the caret is painted, widened by an anti-aliasing margin.

    Two columns: the anti-aliased stroke edge faintly tints its neighbours, and counting them in the
    band avoids mistaking an edge gradient for moved text.
    """
    xs = np.nonzero(_caret_mask(frame).any(axis=0))[0]
    return int(xs.min()) - 2, int(xs.max()) + 3


def _caret_pixels(frame: skia.Image) -> int:
    """Number of clearly magenta pixels: the caret's ink."""
    return int(_caret_mask(frame).sum())


@needs_fonts
def test_caret_blink() -> None:
    """The caret blinks WITHOUT the text blinking.

    `Transform.opacity` belongs to the WHOLE layer: animating it would blank the title with its cursor, so the
    caret carries its OWN `Animation` (a 2 Hz blink is a series of `hold` keyframes). Outside the caret's
    COLUMN BAND the lit and unlit frames must be bit-identical: any leak of the blink into the text moves a
    pixel there.
    """
    blink = Animation(tracks={'opacity': [
        Keyframe(0.0, 1.0, 'hold'), Keyframe(0.25, 0.0, 'hold'),
        Keyframe(0.50, 1.0, 'hold'),
    ]})
    scene = _scene([_caret_title(0.5, animation=blink)])
    lit, unlit = render_frame(scene, 0.0), render_frame(scene, 0.3)
    left_color, right_color = _magenta_band(lit)
    a, b = _pixels(lit), _pixels(unlit)
    outside_mask = np.ones(WIDTH, bool)
    outside_mask[left_color:right_color] = False
    different = int((a[:, outside_mask] != b[:, outside_mask]).any(axis=1).sum())
    print(f"  caret : {_caret_pixels(lit)} px allumé → "
          f"{_caret_pixels(unlit)} px éteint")
    print(f"  bande du caret : colonnes {left_color}–{right_color - 1} ; "
          f"{different} pixels changés hors de cette bande")
    assert _caret_pixels(lit) > 0, "the caret is not drawn at the lit instant"
    assert _caret_pixels(unlit) == 0, (
        f"{_caret_pixels(unlit)} caret pixels remain at the unlit instant"
    )
    assert different == 0, (
        f"{different} pixels change outside the caret band — the "
        "blink takes the title down with the cursor"
    )
    assert int((a.min(axis=2) > 200).sum()) > 0, "the test text is not drawn"


@needs_fonts
def test_caret_cache_key() -> None:
    """Two different caret positions must NOT share a cache key.

    A stale image never raises, it looks like a render. Renders two instants, returns to the first, demands
    DIFFERENT images and a cache hit on return (else the key is too fine and never hits).
    """
    enabled = raster_cache.is_enabled()
    raster_cache.set_enabled(True)
    raster_cache.cache().clear()
    moved = [Keyframe(0.0, 0.0), Keyframe(1.0, 1.0)]
    layer = _caret_title(0.0)
    layer.content.caret.position = moved
    scene = _scene([layer])
    try:
        first = _caret_column(render_frame(scene, 0.0))
        second = _caret_column(render_frame(scene, 0.9))
        before = raster_cache.cache().hits.get("title_static", 0)
        returned = _caret_column(render_frame(scene, 0.0))
        after = raster_cache.cache().hits.get("title_static", 0)
    finally:
        raster_cache.set_enabled(enabled)
        raster_cache.cache().clear()
    print(f"  colonnes {first} → {second}, retour {returned}  "
          f"succès de cache au retour = {after - before}")
    assert first != second, (
        "the caret is in the same place at both instants — either it does "
        "not move, or the cache serves a stale image"
    )
    assert returned == first, "returning to the first instant does not give the same image"
    assert after > before, (
        "the cache did not serve on return — is the caret state in the key "
        "finer than the pixels it describes?"
    )


@needs_fonts
def test_caret_short_circuit() -> None:
    """Without a caret the title changes NEITHER pixels NOR cache key.

    `caret is None` must add no margin (no anchor shift) and no key component that would stop
    identical frames sharing an entry.
    """
    bare = _caret_title(0.5)
    bare.content.caret = None
    scene = _scene([bare])
    a, b = render_frame(scene, 0.0), render_frame(scene, 0.7)
    assert a.tobytes() == b.tobytes(), (
        "a title WITHOUT caret renders two different frames — some of the "
        "caret path runs anyway"
    )
    token = raster_cache._token(bare, WIDTH, HEIGHT, 0.0, 1.0)
    assert token is not None and token[1] is None, (
        f"the key of a title without caret carries caret state: {token[1]!r}"
    )
    print("  frames identiques au bit, composante de caret nulle dans la clé")


CHECKS = (
    test_blend_arithmetic,
    test_blend_catalog,
    test_blend_outside_area,
    test_blend_group,
    test_blend_short_circuit,
    test_keying_curve,
    test_saturated_or_not_key,
    test_despill,
    test_keying_opposite,
    test_neutral_key_rejected,
    test_solid_geometry,
    test_solid_gradient,
    test_solid_circle,
    test_solid_styled,
    test_caret_advance,
    test_caret_unit,
    test_caret_blink,
    test_caret_cache_key,
    test_caret_short_circuit,
)


if __name__ == "__main__":
    for check in CHECKS:
        print(check.__name__)
        check()
    print(f"OK — {len(CHECKS)} contrôles")
