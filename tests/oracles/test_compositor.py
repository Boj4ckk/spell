"""Composite checks: transforms are verified in NUMBERS.

    uv run pytest tests/oracles/test_compositor.py -s

Geometry is proved by pixel measurements, not by eye. The check that matters is IDENTITY: a default
`Transform()` leaves the frame pixel-identical to the bare pose, catching any operation-order error. Second
is the ANCHOR, on a layer that CARRIES a shadow: without effect overflow, a pivot taken on the rasterized
image coincides with one taken on the box and the check proves nothing.
"""

import math

import numpy as np
import skia

from spell.render import text_range
from spell.render.compositor import (
    MAX_GROUP_DEPTH,
    SAMPLING,
    _draw_raster,
    _push_transform,
    blank_surface,
    render_frame,
)
from spell.render.easing import _control_points, _cubic, ease
from spell.render.grouping import group as _group_layer
from spell.render.grouping import rect as _rect
from spell.render.rasterizer import rasterize
from spell.render.resolver import active_layers
from spell.scene import (
    Animation,
    Background,
    Glow,
    Keyframe,
    Layer,
    RangeSelector,
    Scene,
    Shadow,
    SolidFill,
    Style,
    TextAnimator,
    TitleContent,
    Transform,
)
from spell.scene.anim import Easing
from tests.font_guard import needs_fonts

# SQUARE, generous scene: a layer enlarged 3x then rotated 45 degrees must stay entirely in
# frame, else clipping would skew every centroid.
SIZE = 1200

# Midway from black to white. The composite clears to OPAQUE black (alpha 255 everywhere), so ink is
# recognized by luminance. At the median threshold anti-aliased pixels fall on both sides, biasing
# neither the count nor the centroid.
INK_THRESHOLD = 128

# A set's centroid follows an affine map EXACTLY. What remains after resampling is edge noise,
# under a tenth of a pixel.
CENTROID_TOLERANCE = 0.25  # px

# Test layer geometry, in % of the scene: small and centered so the 3x enlargement touches no edge.
X, Y, W, H = 46.0, 48.0, 8.0, 4.0

WHITE = SolidFill(color="#FFFFFF")
INVISIBLE = Style(fill=SolidFill(color="#000000", opacity=0.0))


# ── measurement helpers ─────────────────────────────────────────────────────


def _pixels(image: skia.Image) -> np.ndarray:
    """Frame as signed ints: subtracting two frames must not wrap around zero as `uint8` would."""
    return image.toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.int16)


def _ink(frame: np.ndarray) -> np.ndarray:
    """Mask of what is painted: everything that is not the black background."""
    return frame[:, :, :3].max(axis=2) >= INK_THRESHOLD


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _centroid(frame: np.ndarray) -> tuple[float, float]:
    """Ink centroid WEIGHTED by luminance, in Skia coordinates.

    A weighted centroid follows an affine map exactly; a thresholded one does not. The `+ 0.5` converts the
    numpy index to the pixel center: without it the comparison drifts 1.7 px at scale 3, a false negative that
    looks like a pivot error.
    """
    weights = frame[:, :, :3].max(axis=2).astype(np.float64)
    ys, xs = np.nonzero(weights)
    mass = weights[ys, xs]
    total = mass.sum()
    return float((xs * mass).sum() / total + 0.5), float((ys * mass).sum() / total + 0.5)


def _clear_of_edges(mask: np.ndarray) -> bool:
    """True if the ink touches no edge, so nothing was clipped."""
    return not (
        mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    )


def _scene(layers: list[Layer]) -> Scene:
    return Scene(width=SIZE, height=SIZE, fps=30.0, duration=1.0, layers=layers)


def _frame(layers: list[Layer]) -> np.ndarray:
    return _pixels(render_frame(_scene(layers), 0.0))


def _frame_at(layers: list[Layer], t: float) -> np.ndarray:
    """Like `_frame`, at a CHOSEN instant (`_frame` always renders t = 0, blind to interpolation)."""
    return _pixels(render_frame(_scene(layers), t))


# ── test layers ─────────────────────────────────────────────────────────────


def _box_layer(x=X, y=Y, w=W, h=H, z=0, shadows=(), glows=(), end=1.0, **kw) -> Layer:
    """A plain white rectangle, the most measurable shape.

    Text is empty with a transparent fill: only the background box is painted. `end` serves the animation
    checks, which sample past 1.0 s (an inactive layer renders an empty frame).
    """
    return Layer(
        id=f"b{z}", kind="title", z=z, start=0.0, end=end,
        x=x, y=y, width=w, height=h,
        content=TitleContent(
            text="", font_id="anton", font_size=1.0, style=INVISIBLE,
            background=Background(
                style=Style(fill=WHITE, shadows=list(shadows), glows=list(glows)),
                radius=0.0,
            ),
        ),
        **kw,
    )


def _shadowed(**kw) -> Layer:
    """The same rectangle CARRIED by a shadow overflowing its box.

    Essential to the anchor check: without the overflow both candidate pivots coincide and the error
    stays invisible.
    """
    return _box_layer(
        shadows=[Shadow(dx=1.0, dy=1.0, blur=0.8, fill=SolidFill(color="#FF0000"))],
        **kw,
    )


def _pivot(transform: Transform, x=X, y=Y, w=W, h=H) -> tuple[float, float]:
    """Anchor in frame pixels, computed on the layer BOX, by hand and independent of the composite."""
    return (
        x / 100 * SIZE + transform.anchor_x * round(w / 100 * SIZE),
        y / 100 * SIZE + transform.anchor_y * round(h / 100 * SIZE),
    )


def _expected_point(
    transform: Transform, pivot: tuple[float, float], point: tuple[float, float]
) -> tuple[float, float]:
    """Where a point goes under the transform, in numpy, never via Skia.

    Order is the composite's: scale around the pivot, rotate, translate. Skia's positive `rotate` is
    clockwise and y points down.
    """
    rad = math.radians(transform.rotation)
    sx = (point[0] - pivot[0]) * transform.scale_x
    sy = (point[1] - pivot[1]) * transform.scale_y
    return (
        pivot[0] + sx * math.cos(rad) - sy * math.sin(rad) + transform.dx,
        pivot[1] + sx * math.sin(rad) + sy * math.cos(rad) + transform.dy,
    )


# ── identity is pixel-exact ─────────────────────────────────────────────────


def _untransformed(scene: Scene, t: float = 0.0) -> np.ndarray:
    """The pose from BEFORE transforms: clear, then each image in place.

    Rebuilt here on purpose: a pixel-equality reference cannot come from the code it judges.
    """
    surface = blank_surface(scene)
    canvas = surface.getCanvas()
    for layer in active_layers(t, scene.layers):
        raster = rasterize(layer, scene.width, scene.height, t)
        canvas.drawImage(
            raster.image,
            layer.x / 100 * scene.width - raster.anchor_x,
            layer.y / 100 * scene.height - raster.anchor_y,
        )
    return _pixels(surface.makeImageSnapshot())


@needs_fonts
def test_identity() -> None:
    """A default `Transform()` leaves the frame STRICTLY identical to the bare pose."""
    layers = [_shadowed(z=0), _box_layer(x=20.0, y=20.0, w=30.0, h=12.0, z=1)]
    scene = _scene(layers)
    untransformed, transformed = _untransformed(scene), _pixels(render_frame(scene, 0.0))
    diff = int(np.abs(transformed - untransformed).max())
    different = int((transformed != untransformed).any(axis=2).sum())
    print(
        f"  identité : écart max {diff}, {different} pixels différents "
        f"sur {transformed.shape[0] * transformed.shape[1]}"
    )
    assert (transformed == untransformed).all(), (
        f"identity is not short-circuited: max diff {diff}"
    )


# ── anchor point invariance ─────────────────────────────────────────────────


@needs_fonts
def test_anchor() -> None:
    """Content set at the anchor does not move, whatever the scale and rotation.

    Measured on the ink CENTROID. The layer carries a shadow so its image overflows its box; a pivot taken on
    the image would be off by the overflow, exploding at scale 3.
    """
    overflow = rasterize(_shadowed(), SIZE, SIZE).anchor_x
    assert overflow > 0, "without effect overflow this check would prove nothing"
    print(f"  débord de l'ombre : {overflow} px — image ≠ boîte, le pivot est en jeu")

    rest_frame = _frame([_shadowed()])
    rest = _centroid(rest_frame)
    assert _clear_of_edges(_ink(rest_frame)), "the layer at rest touches an edge"

    for anchor_x, anchor_y in ((0.5, 0.5), (0.0, 0.0), (1.0, 0.25)):
        transform = Transform(
            anchor_x=anchor_x, anchor_y=anchor_y,
            scale_x=3.0, scale_y=3.0, rotation=45.0,
        )
        frame = _frame([_shadowed(transform=transform)])
        assert _clear_of_edges(_ink(frame)), f"anchor ({anchor_x}, {anchor_y}): ink clipped"
        pivot = _pivot(transform)
        expected = _expected_point(transform, pivot, rest)
        seen = _centroid(frame)
        diff = math.hypot(seen[0] - expected[0], seen[1] - expected[1])
        print(
            f"  ancre ({anchor_x}, {anchor_y})  pivot ({pivot[0]:.1f}, {pivot[1]:.1f})"
            f"  attendu ({expected[0]:.2f}, {expected[1]:.2f})"
            f"  vu ({seen[0]:.2f}, {seen[1]:.2f})  écart {diff:.3f} px"
        )
        assert diff < CENTROID_TOLERANCE, (
            f"anchor ({anchor_x}, {anchor_y}): off by {diff:.3f} px — "
            "pivot computed on the image instead of the box?"
        )


# ── composition invariants ──────────────────────────────────────────────────


@needs_fonts
def test_round_trip() -> None:
    """+30 then -30 degrees gives the identity, to the resampling tolerance.

    Same pivot and sampling both ways: what remains is resampler error, not geometry.
    """
    rest = _frame([_box_layer()])
    transform = Transform(rotation=30.0)
    rotated = render_frame(_scene([_box_layer(transform=transform)]), 0.0)

    surface = skia.Surface(SIZE, SIZE)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorBLACK)
    canvas.rotate(-transform.rotation, *_pivot(transform))
    canvas.drawImage(rotated, 0, 0, SAMPLING)
    returned = _pixels(surface.makeImageSnapshot())

    diff = np.abs(returned - rest)
    touched_count = int((diff.max(axis=2) > 0).sum())
    print(
        f"  aller-retour ±30° : écart max {int(diff.max())} niveaux, "
        f"moyen {diff.mean():.4f}, {touched_count} pixels touchés"
    )
    # Announced tolerance: the MEAN diff, the only measure edge noise does not dominate. A one-pixel
    # geometry defect would move a whole edge and push the mean far beyond.
    assert diff.mean() < 1.0, f"mean diff {diff.mean():.4f} — wrong geometry?"


@needs_fonts
def test_rotation_preserved() -> None:
    """A pure rotation preserves the painted area, to anti-aliasing."""
    large_box = dict(x=40.0, y=45.0, w=20.0, h=10.0)
    rest = int(_ink(_frame([_box_layer(**large_box)])).sum())
    for angle in (15.0, 30.0, 45.0, 90.0):
        mask = _ink(_frame([_box_layer(transform=Transform(rotation=angle), **large_box)]))
        seen = int(mask.sum())
        diff = (seen - rest) / rest
        print(f"  rotation {angle:5.1f}°  {seen} px opaques contre {rest}  {diff:+.4%}")
        assert abs(diff) < 0.01, f"rotation {angle}°: area at {diff:+.4%}"


@needs_fonts
def test_translation() -> None:
    """`dx` moves the ink centroid by exactly `dx`."""
    rest = _centroid(_frame([_box_layer()]))
    transform = Transform(dx=100.0, dy=-60.0)
    seen = _centroid(_frame([_box_layer(transform=transform)]))
    diff_x, diff_y = seen[0] - rest[0], seen[1] - rest[1]
    print(
        f"  dx=+100 dy=-60  barycentre {rest[0]:.3f},{rest[1]:.3f} → "
        f"{seen[0]:.3f},{seen[1]:.3f}  déplacement {diff_x:+.4f},{diff_y:+.4f}"
    )
    assert abs(diff_x - transform.dx) < CENTROID_TOLERANCE, f"dx rendered {diff_x:+.4f}"
    assert abs(diff_y - transform.dy) < CENTROID_TOLERANCE, f"dy rendered {diff_y:+.4f}"


@needs_fonts
def test_scale() -> None:
    """`scale_x=2` doubles the opaque bounding box's width."""
    x0, y0, x1, y1 = _bbox(_ink(_frame([_box_layer()])))
    width, height = x1 - x0 + 1, y1 - y0 + 1
    for factor in (2.0, 3.0):
        mask = _ink(_frame([_box_layer(transform=Transform(scale_x=factor))]))
        a0, b0, a1, b1 = _bbox(mask)
        visible_width, visible_height = a1 - a0 + 1, b1 - b0 + 1
        print(
            f"  scale_x={factor}  largeur {width} → {visible_width} "
            f"(attendu {width * factor:.0f})  hauteur {height} → {visible_height}"
        )
        assert abs(visible_width - width * factor) <= 2, f"width {visible_width}"
        assert abs(visible_height - height) <= 2, f"height moved: {visible_height}"


# ── layer isolation ─────────────────────────────────────────────────────────


@needs_fonts
def test_isolation() -> None:
    """Two layers, ONE rotated: the second does not move by a pixel.

    The `save`/`restore` trap: the matrix is canvas state; unrestored, the second layer would silently
    inherit the first's rotation.
    """
    top_box = dict(x=30.0, y=10.0, w=40.0, h=10.0, z=0)
    bottom_box = dict(x=30.0, y=70.0, w=40.0, h=10.0, z=1)
    control = _frame([_box_layer(**bottom_box)])
    mixed = _frame([_box_layer(transform=Transform(rotation=40.0), **top_box), _box_layer(**bottom_box)])

    # Window of the second layer, widened: the first layer's rotation does not reach it (its
    # half-diagonal keeps it above y = 500).
    window_slice = slice(820, 980)
    identical = (mixed[window_slice] == control[window_slice]).all()
    different = int((mixed[window_slice] != control[window_slice]).any(axis=2).sum())
    moved = int((mixed[:500] != _frame([_box_layer(**top_box), _box_layer(**bottom_box)])[:500])
                .any(axis=2).sum())
    print(
        f"  calque non tourné : {different} pixels différents sur la fenêtre "
        f"[820:980] ; calque tourné : {moved} pixels déplacés (contrôle non vide)"
    )
    assert moved > 0, "the first layer did not rotate, the check would be empty"
    assert identical, f"{different} pixels leaked past the `restore`"


# ── opacity ─────────────────────────────────────────────────────────────────


@needs_fonts
def test_opacity() -> None:
    """`opacity=0.5` gives half the value; `opacity=0` makes the layer absent."""
    full = _frame([_box_layer()])
    half = _frame([_box_layer(transform=Transform(opacity=0.5))])
    core = full[:, :, 0] == 255
    values = np.unique(half[:, :, 0][core])
    print(f"  opacity=0.5 sur du blanc opaque → valeurs {list(values)} (attendu ~127)")
    assert len(values) == 1 and abs(int(values[0]) - 127) <= 1, f"{list(values)}"

    neighbor = _box_layer(x=10.0, y=10.0, w=20.0, h=8.0, z=5)
    alone = _frame([neighbor])
    with_invisible = _frame([neighbor, _box_layer(transform=Transform(opacity=0.0))])
    different = int((with_invisible != alone).any(axis=2).sum())
    print(f"  opacity=0 → {different} pixels différents de la scène sans le calque")
    assert (with_invisible == alone).all(), f"{different} pixels painted by an invisible layer"


# ── scale hook ──────────────────────────────────────────────────────────────


def _compose_raster(raster, transform: Transform | None = None) -> np.ndarray:
    """Composes ONE raster as `render_frame` does, transform included.

    `render_frame` does not use the `scale` hook yet (all calls keep `scale=1`), so this uses the same
    primitives to judge that the hook is HONORED.
    """
    surface = skia.Surface(SIZE, SIZE)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorBLACK)
    pos_x, pos_y = X / 100 * SIZE, Y / 100 * SIZE
    if transform is not None:
        _push_transform(
            canvas, transform, pos_x, pos_y,
            round(W / 100 * SIZE), round(H / 100 * SIZE),
        )
    _draw_raster(canvas, raster, pos_x, pos_y, None)
    return _pixels(surface.makeImageSnapshot())


def _sharpness(frame: np.ndarray) -> float:
    """Mean edge gradient: the higher, the sharper the edge."""
    gy, gx = np.gradient(frame[:, :, 0].astype(np.float64))
    edge = np.hypot(gx, gy)
    return float(edge[edge > 1].mean())


@needs_fonts
def test_scale_hook() -> None:
    """`rasterize(scale=n)` composed gives the SAME geometry; only sharpness changes."""
    layer = _shadowed()
    reference = None
    for scale in (1.0, 2.0, 3.0):
        raster = rasterize(layer, SIZE, SIZE, 0.0, scale)
        bbox = _bbox(_ink(_compose_raster(raster)))
        if reference is None:
            reference = bbox
        diff = max(abs(a - b) for a, b in zip(bbox, reference))
        print(
            f"  scale={scale}  image {raster.image.width()}×{raster.image.height()}"
            f"  débord {raster.anchor_x}  boîte opaque {bbox}  écart {diff} px"
        )
        assert diff <= 1, f"scale={scale}: on-screen geometry moved by {diff} px"

    # Why the hook exists: a title enlarged 3x is SHARP if rasterized dense, blurry if stretched.
    # Same geometry either way.
    title = Layer(
        id="sharp", kind="title", z=0, start=0.0, end=1.0,
        x=X, y=Y, width=40.0, height=8.0,
        content=TitleContent(text="NETTETE", font_id="anton", font_size=4.0,
                             style=Style(fill=WHITE)),
    )
    zoom = Transform(scale_x=3.0, scale_y=3.0)
    stretched = _sharpness(_compose_raster(rasterize(title, SIZE, SIZE, 0.0, 1.0), zoom))
    dense = _sharpness(_compose_raster(rasterize(title, SIZE, SIZE, 0.0, 3.0), zoom))
    print(f"  zoom 3× d'un titre : gradient de bord {stretched:.2f} étiré, {dense:.2f} dense")
    assert dense > stretched, "dense rasterization gains nothing, the hook would be useless"


# ── keyframe animation ──────────────────────────────────────────────────────
#
# These checks run on PIXELS, not on `animation.transform_at`: a correct interpolated value does not
# prove the composite uses it. Each measure moves with the animated property (centroid for
# displacement, mean ink value for opacity, bounding-box width for scale).


def _centroid_x(frame: np.ndarray) -> float:
    return _centroid(frame)[0]


def _mean_ink(frame: np.ndarray) -> float:
    """Mean ink value, proportional to the layer's opacity.

    Support is taken on what is painted (`> 0`), not the ink threshold: at half opacity pixels fall BELOW it.
    """
    footprint = frame[:, :, :3].max(axis=2) > 0
    return float(frame[:, :, 0][footprint].mean())


def _ink_width(frame: np.ndarray) -> float:
    """Width of the opaque bounding box: what `scale_x` stretches."""
    x0, _, x1, _ = _bbox(_ink(frame))
    return float(x1 - x0 + 1)


def _add_shift(reference: float, value: float) -> float:
    """Projects a `dx`/`dy` onto the measure: a shift ADDS to the reference."""
    return reference + value


def _scale_by(reference: float, value: float) -> float:
    """Projects a scale or opacity: it MULTIPLIES the rest value."""
    return reference * value


def _check_tracking(
    prop: str,
    keyframes: list[Keyframe],
    samples: list[tuple[float, float]],
    measure,
    combine,
    tol: float,
) -> None:
    """Confronts a PIXEL measure with the value interpolation must produce.

    `samples` are (instant, value the `Transform` must carry); `combine` projects it onto the measure. The
    reference is the SAME layer WITHOUT animation.
    """
    rest = measure(_frame_at([_box_layer(end=2.0)], 0.0))
    layer = _box_layer(end=2.0, animation=Animation(tracks={prop: list(keyframes)}))
    for instant, value in samples:
        seen = measure(_frame_at([layer], instant))
        diff = seen - combine(rest, value)
        print(
            f"  {prop} t={instant}  valeur {value}  vu {seen:.4f}"
            f"  écart {diff:+.4f}"
        )
        assert abs(diff) <= tol, f"{prop} at t={instant}: diff {diff:+.4f} > {tol}"


@needs_fonts
def test_animation_displacement() -> None:
    """`dx` animated 0 → 100 px: the centroid follows the line to sub-pixel.

    Keyframes are given OUT OF ORDER on purpose (a forgotten sort shows here). Instants out of range check we
    HOLD rather than extrapolate (-100 then 200).
    """
    _check_tracking(
        'dx',
        keyframes=[Keyframe(time=1.0, value=100.0), Keyframe(time=0.5, value=0.0)],
        samples=[(0.0, 0.0), (0.75, 50.0), (1.0, 100.0), (1.5, 100.0)],
        measure=_centroid_x,
        combine=_add_shift,
        tol=0.05,
    )


@needs_fonts
def test_animation_scale() -> None:
    """`scale_x` animated 1 → 2: the bounding box's width doubles."""
    _check_tracking(
        'scale_x',
        keyframes=[Keyframe(time=0.0, value=1.0), Keyframe(time=1.0, value=2.0)],
        samples=[(0.0, 1.0), (0.5, 1.5), (1.0, 2.0)],
        measure=_ink_width,
        combine=_scale_by,
        tol=2.0,
    )


@needs_fonts
def test_animation_opacity() -> None:
    """`opacity` animated 1 → 0.5: the mean ink value follows the line.

    Opacity goes through the paint, not the matrix: this proves the interpolated `Transform` feeds the paint.
    """
    _check_tracking(
        'opacity',
        keyframes=[Keyframe(time=0.0, value=1.0), Keyframe(time=1.0, value=0.5)],
        samples=[(0.0, 1.0), (0.5, 0.75), (1.0, 0.5)],
        measure=_mean_ink,
        combine=_scale_by,
        tol=1.0,
    )


@needs_fonts
def test_animation_easing_left() -> None:
    """A segment's easing is read from the LEFT keyframe, never the right.

    Three keyframes, the MIDDLE segment `hold`: it must stay at 100 until t = 1.0 (read from the arrival
    keyframe it would be 150, invisible with only two keyframes).
    """
    _check_tracking(
        'dx',
        keyframes=[
            Keyframe(time=0.0, value=0.0),
            Keyframe(time=0.5, value=100.0, easing='hold'),
            Keyframe(time=1.0, value=200.0),
        ],
        samples=[(0.0, 0.0), (0.25, 50.0), (0.75, 100.0), (1.0, 200.0)],
        measure=_centroid_x,
        combine=_add_shift,
        tol=0.05,
    )


# ── Bézier easing curves ────────────────────────────────────────────────────
#
# Easing is curve GEOMETRY, proved by exact equalities (1e-6) on `easing.ease`, the only function that
# SOLVES the curve; checking via `transform_at` would only measure a disguised linear interpolation.

# One hundred and one regular instants of [0, 1]: fine enough for a shape defect to show, with
# both bounds exact at the ends.
_INSTANTS = [i / 100 for i in range(101)]

# Named curves, the explicit quadruple of `linear`, and an overshooting curve. `hold` is absent
# on purpose: a step is not a curve.
_CURVES = (
    'linear', 'ease', 'ease-in', 'ease-out', 'ease-in-out',
    (0.0, 0.0, 1.0, 1.0),
    (0.68, -0.55, 0.27, 1.55),
)

# Threshold of the EXACT equalities. Solving aims at 1e-9; 1e-6 leaves margin yet stays a thousand
# times tighter than "roughly": it fails when the solver tolerance loosens.
_EXACT_TOLERANCE = 1e-6


def _reference(easing, x: float) -> float:
    """INDEPENDENT oracle: pure bisection on `x(s)`, no Newton, no bracket.

    Reimplementing the solve, not calling `ease`, makes the comparison probative; 60 rounds give about 1e-18.
    """
    x1, y1, x2, y2 = _control_points(easing)
    low, high = 0.0, 1.0
    for _ in range(60):
        mid = (low + high) / 2
        if _cubic(x1, x2, mid) < x:
            low = mid
        else:
            high = mid
    return _cubic(y1, y2, (low + high) / 2)


def test_easing_linear_equal() -> None:
    """`cubic-bezier(0, 0, 1, 1)` IS `linear`: equality over the whole interval (same solver, bit-exact)."""
    diff = max(
        abs(ease('linear', x) - ease((0.0, 0.0, 1.0, 1.0), x)) for x in _INSTANTS
    )
    print(f"  linear ≡ cubic-bezier(0, 0, 1, 1) : écart max {diff:.2e} sur 101 instants")
    assert diff <= _EXACT_TOLERANCE, f"diff {diff:.2e}"


def test_easing_bounds() -> None:
    """`y(0) = 0` and `y(1) = 1` EXACTLY, for every curve.

    Endpoints skip the solver, so they are exact, not "within 1e-9"; an overshoot only leaves [0, 1] between.
    """
    for curve in _CURVES:
        assert ease(curve, 0.0) == 0.0, f"{curve}: y(0) = {ease(curve, 0.0)}"
        assert ease(curve, 1.0) == 1.0, f"{curve}: y(1) = {ease(curve, 1.0)}"
    print(f"  bornes exactes : y(0)=0 et y(1)=1 sur {len(_CURVES)} courbes")


def test_easing_midway() -> None:
    """`ease-in-out` is exactly 0.5 midway, by curve symmetry.

    Control points are symmetric about (0.5, 0.5), so `s = 0.5` gives `x = y = 0.5`. Opposes an ABSOLUTE
    value to the solver, which `linear` cannot.
    """
    seen = ease('ease-in-out', 0.5)
    print(f"  ease-in-out à mi-chemin : {seen!r} (attendu 0.5)")
    assert abs(seen - 0.5) <= _EXACT_TOLERANCE, f"ease-in-out(0.5) = {seen!r}"


def test_easing_direction() -> None:
    """`ease-in` starts slower than `linear`, `ease-out` faster.

    On the OPEN interval. At 10 % of the time `ease-in` has covered under 5 % (zero INITIAL slope), whereas
    inverted control points lift off like `linear`: this threshold catches that inversion.
    """
    for x in _INSTANTS[1:-1]:
        assert ease('ease-in', x) < x, f"ease-in({x}) = {ease('ease-in', x)} ≥ {x}"
        assert ease('ease-out', x) > x, f"ease-out({x}) = {ease('ease-out', x)} ≤ {x}"
    ease_start = ease('ease-in', 0.1)
    print(f"  ease-in à 10 % du temps : {ease_start:.4f} (< 0.05, pente initiale nulle)")
    assert ease_start < 0.05, f"ease-in does not start flat: {ease_start:.4f}"
    assert ease('ease-out', 0.1) > 0.05, "ease-out does not start fast"


def test_easing_overshoot() -> None:
    """A curve with `y1 < 0` or `y2 > 1` MUST leave the [0, 1] square.

    "Back" and "bounce" effects are that overshoot: if the code clamped `y`, this check would fail.
    """
    curve = (0.68, -0.55, 0.27, 1.55)
    values = [ease(curve, x) for x in _INSTANTS]
    highest, lowest = max(values), min(values)
    print(f"  dépassement : max {highest:.4f} (> 1), min {lowest:.4f} (< 0)")
    assert highest > 1.0 and lowest < 0.0, f"no overshoot: max {highest}, min {lowest}"


def test_easing_monotonicity() -> None:
    """For `x1, x2 ∈ [0, 1]`, `x(s)` never steps back: the solved `s` is unique.

    `_control_points` proves it; this MEASURES it (no reversal = bisection cannot pick the wrong interval).
    """
    s_values = [i / 2000 for i in range(2001)]
    for curve in _CURVES:
        x1, _, x2, _ = _control_points(curve)
        series = [_cubic(x1, x2, s) for s in s_values]
        backsteps = sum(1 for a, b in zip(series, series[1:]) if b < a - 1e-12)
        assert backsteps == 0, f"{curve}: x(s) steps back {backsteps} times"
    print(f"  monotonie de x(s) : aucun recul sur {len(_CURVES)} courbes × 2000 pas")


def test_easing_resolution() -> None:
    """`ease` agrees with an independent bisection over the whole interval.

    Catches the parametric error everywhere: using the time fraction as the parameter gives `y(x)` instead of
    `y(s(x))`, equal only at fixed points and midway.
    """
    worst = 0.0
    for curve in _CURVES:
        for x in _INSTANTS:
            worst = max(worst, abs(ease(curve, x) - _reference(curve, x)))
    print(f"  résolution contre dichotomie : écart max {worst:.2e} sur {len(_CURVES)} courbes")
    assert worst <= _EXACT_TOLERANCE, f"wrong resolution: diff {worst:.2e}"


@needs_fonts
def test_animation_easing() -> None:
    """`ease-in-out` moves the ink: exactly 50 px midway, late at the quarter.

    Symmetry forces half the travel at half the time; at the quarter the curve has covered ~13 %, behind
    linear's 25 px. Measured on PIXELS, so an unwired function would not pass.
    """
    keyframes = [
        Keyframe(time=0.0, value=0.0, easing='ease-in-out'),
        Keyframe(time=1.0, value=100.0),
    ]
    rest = _centroid_x(_frame_at([_box_layer(end=2.0)], 0.0))
    layer = _box_layer(end=2.0, animation=Animation(tracks={'dx': keyframes}))
    middle = _centroid_x(_frame_at([layer], 0.5)) - rest
    quarter = _centroid_x(_frame_at([layer], 0.25)) - rest
    print(
        f"  ease-in-out : mi-chemin {middle:.4f} px (attendu 50)"
        f"  quart {quarter:.4f} px (linéaire 25)"
    )
    assert abs(middle - 50.0) <= CENTROID_TOLERANCE, f"midpoint {middle:.4f} px"
    assert quarter < 25.0 - CENTROID_TOLERANCE, f"the quarter point is not late: {quarter:.4f} px"


BACKDROP_FONT = 5.0  # in % of the scene → 60 px, a round value making the expectation an integer
# A wide, tall layer: short text leaves a clear gap with the box, and three lines fit without
# overlapping vertically.
BACKDROP = dict(x=20.0, y=22.0, width=60.0, height=40.0)


def _background_title(
    text: str,
    mode: str,
    *,
    pad_x: float = 0.0,
    pad_y: float = 0.0,
    radius: float = 0.0,
    font_size: float = BACKDROP_FONT,
) -> Layer:
    """A title whose ONLY painted part is its background; the text ink stays transparent.

    No glyph pixel muddies the bounding box, which is then the background's alone.
    """
    return Layer(
        id="backdrop", kind="title", z=0, start=0.0, end=1.0, **BACKDROP,
        content=TitleContent(
            text=text, font_id="anton", font_size=font_size, style=INVISIBLE,
            background=Background(
                style=Style(fill=WHITE), radius=radius,
                pad_x=pad_x, pad_y=pad_y, mode=mode,
            ),
        ),
    )


def _background_mask(text: str, mode: str, **kw) -> np.ndarray:
    return _ink(_frame([_background_title(text, mode, **kw)]))


def _extent(bbox: tuple[int, int, int, int], axis: str) -> int:
    """Width or height of a bounding box, edges INCLUDED."""
    return bbox[2] - bbox[0] + 1 if axis == "x" else bbox[3] - bbox[1] + 1


def _bands(mask: np.ndarray) -> list[tuple[int, int]]:
    """Runs of consecutive rows carrying ink, one per shape.

    `line` gives one band per text line, `block` one continuous rectangle: the signature telling the modes
    apart where global bounding boxes might look alike.
    """
    bands, band_start = [], None
    for i, on in enumerate(mask.any(axis=1)):
        if on and band_start is None:
            band_start = i
        elif not on and band_start is not None:
            bands.append((band_start, i - 1))
            band_start = None
    if band_start is not None:
        bands.append((band_start, len(mask) - 1))
    return bands


def _band_widths(mask: np.ndarray) -> list[int]:
    """Width of each shape, measured band by band."""
    widths = []
    for top, bottom in _bands(mask):
        xs = np.nonzero(mask[top : bottom + 1].any(axis=0))[0]
        widths.append(int(xs.max() - xs.min() + 1))
    return widths


@needs_fonts
def test_background_narrow_block() -> None:
    """`block` hugs the text where `box` keeps the box: the gap is CLEAR.

    A hair's gap would prove nothing (rounding); a font size of gap catches a `block` that retraced the box.
    """
    box_width = _extent(_bbox(_background_mask("TAG", "box")), "x")
    block_width = _extent(_bbox(_background_mask("TAG", "block")), "x")
    font_px = BACKDROP_FONT / 100 * SIZE
    print(
        f"  texte court : box {box_width} px, block {block_width} px, "
        f"écart {box_width - block_width} (seuil {font_px:.0f})"
    )
    assert box_width - block_width >= font_px, (
        "block is not clearly narrower than box "
        f"({block_width} vs {box_width})"
    )


@needs_fonts
def test_background_padding() -> None:
    """Padding is measured on both axes: gap of EXACTLY `2 * pad * font_px`.

    One-sided padding would give `pad * font_px`; counted in pixels it would not follow the font.
    """
    font_px = BACKDROP_FONT / 100 * SIZE
    for axis, pad_key, pad in (("x", "pad_x", 0.5), ("y", "pad_y", 0.25)):
        narrow_width = _extent(_bbox(_background_mask("AB", "block")), axis)
        padded_width = _extent(_bbox(_background_mask("AB", "block", **{pad_key: pad})), axis)
        expected = 2 * pad * font_px
        diff = padded_width - narrow_width
        print(
            f"  {pad_key}={pad} : {axis} {narrow_width} → {padded_width} px, écart {diff} "
            f"(attendu {expected:.0f})"
        )
        assert abs(diff - expected) <= 1, (
            f"{pad_key}: diff {diff} px, expected {expected:.0f} "
            "(padding missing, one-sided, or counted in pixels?)"
        )


@needs_fonts
def test_background_lines() -> None:
    """`line` draws one shape PER LINE: three distinct widths, not a block.

    `line` gives three bands of increasing widths, `block` ONE; a `line` that drew the bounding box would
    collapse onto `block`'s signature.
    """
    sample_text = "A\nWWWWWW\nMMMMMMMMMMMM"
    widths = _band_widths(_background_mask(sample_text, "line", pad_x=0.2))
    print(f"  line : {len(widths)} forme(s), largeurs {widths}")
    assert len(widths) == 3, f"line drew {len(widths)} shape(s), not 3"
    assert widths[0] < widths[1] < widths[2], (
        f"the three lines are not of increasing widths: {widths}"
    )

    block_widths = _band_widths(_background_mask(sample_text, "block", pad_x=0.2))
    print(f"  block : {len(block_widths)} forme(s), largeurs {block_widths}")
    assert len(block_widths) == 1 and len(set(block_widths)) == 1, (
        f"block should have one width for the whole block: {block_widths}"
    )


@needs_fonts
def test_background_empty_line() -> None:
    """An empty line in the middle gets NO shape: neither full nor zero-width.

    Giving it the layer box would betray the mode; zero width would paint a stray bar. Two shapes for `A`, an
    empty line, `B`.
    """
    widths = _band_widths(_background_mask("A\n\nB", "line", pad_x=0.2))
    print(f"  'A\\n\\nB' en line : {len(widths)} forme(s), largeurs {widths}")
    assert len(widths) == 2, f"the empty line left a shape: {widths}"
    assert all(width > 0 for width in widths), f"zero-width shape: {widths}"


@needs_fonts
def test_background_empty() -> None:
    """Empty or whitespace text: `block` and `line` paint NOTHING; `box` stays full.

    A background only makes sense behind ink; the full-frame decor survives as `box` mode.
    """
    for blank in ("", "   \n  "):
        for mode in ("block", "line"):
            painted_px = int(_background_mask(blank, mode, pad_x=0.5, pad_y=0.2).sum())
            print(f"  {mode} {blank!r} : {painted_px} pixels peints")
            assert painted_px == 0, f"{mode} painted {painted_px} pixels without ink"

    bbox = _bbox(_background_mask("", "box"))
    box_w, box_h = _extent(bbox, "x"), _extent(bbox, "y")
    print(f"  box vide : boîte {box_w}×{box_h} px (la boîte du calque)")
    assert (box_w, box_h) == (
        round(BACKDROP["width"] / 100 * SIZE), round(BACKDROP["height"] / 100 * SIZE)
    ), f"box no longer covers the layer box: {box_w}×{box_h}"


# ── range selector, without drawing ─────────────────────────────────────────
#
# A text animator is animated properties plus a selector saying OVER WHAT PORTION they apply. The
# selector lives in `text_range` (no Skia, no layout), so these equalities check plain numbers: the
# unit COUNT and the WEIGHT they carry.


def test_range_count() -> None:
    """Each unit counts what it should: four granularities, four numbers.

    13 `char`, 11 `char_no_space`, 3 `word`, 1 `line`: this granularity alone separates a letter-by-letter
    pop from a word-by-word one.
    """
    counts = {
        unit_name: len(text_range.spans("UN DEUX TROIS", unit_name))
        for unit_name in ("char", "char_no_space", "word", "line")
    }
    line_count = len(text_range.spans("A\nB\nC", "line"))
    print(f"  « UN DEUX TROIS » : {counts} ; « A\\nB\\nC » : {line_count} ligne(s)")
    assert counts == {"char": 13, "char_no_space": 11, "word": 3, "line": 1}, counts
    assert line_count == 3, f"{line_count} lines instead of 3"


def test_range_half() -> None:
    """On 10 characters, `start = 0, end = 0.5` keeps EXACTLY 5 and 5.

    Unit centers are at `(i + 0.5)/10`, so the window cuts between the fifth and sixth, never on an edge.
    """
    weights = text_range.weights(10, 0.0, 0.5, 0.0, "square")
    ones = sum(1 for w in weights if w == 1.0)
    zeros = sum(1 for w in weights if w == 0.0)
    print(f"  10 caractères, fenêtre [0 ; 0,5] : {ones} à poids 1, {zeros} à poids 0")
    assert (ones, zeros) == (5, 5), f"weights {weights}"


def test_range_offset() -> None:
    """`offset` SHIFTS the window: two different settings, the SAME units.

    `start = 0, end = 0.3, offset = 0.5` equals `start = 0.5, end = 0.8, offset = 0`. This one field gives
    every staggered start: no `stagger` mode to write.
    """
    shifted = text_range.weights(10, 0.0, 0.3, 0.5, "square")
    direct = text_range.weights(10, 0.5, 0.8, 0.0, "square")
    print(f"  offset 0,5 : {sum(shifted):.0f} unités, identiques à [0,5 ; 0,8] : {shifted == direct}")
    assert shifted == direct, f"{shifted} ≠ {direct}"


def test_range_bounds() -> None:
    """Bounds outside [0, 1] and `start > end`: two decisions FROZEN here.

    An open window (`start = -1`, `end = 2`) covers the whole text. A reversed window is put back the right
    way round, as Lottie does (`start = 0.8, end = 0.2` equals `0.2, 0.8`).
    """
    wide_window = text_range.weights(10, -1.0, 2.0, 0.0, "square")
    backwards = text_range.weights(10, 0.8, 0.2, 0.0, "square")
    forward = text_range.weights(10, 0.2, 0.8, 0.0, "square")
    print(
        f"  fenêtre [−1 ; 2] : {sum(wide_window):.0f}/10 retenues ; "
        f"start>end ≡ start<end : {backwards == forward} ({sum(forward):.0f} unités)"
    )
    assert all(w == 1.0 for w in wide_window), "an open window does not cover everything"
    assert backwards == forward, "a reversed window must be put back the right way round"


# ── animating a PORTION of the text, measured on pixels ─────────────────────
#
# The selector yields a WEIGHT in [0, 1], not a boolean; it makes half an effect and must be measured. The
# pivot is each unit's INK, not the layer's, and the per-unit matrix must hold for ALL effect passes.

# Five widely spaced letters: the MIDDLE letter enlarges alone without touching its neighbours.
LETTERS = "H   E   L   L   O"
# Window keeping ONLY the first "L": the 17 units (letters and spaces) put its center at exactly
# 0.5, and 0.47-0.53 leaves its neighbours out. A setting of the check, not an engine special case.
MIDDLE = RangeSelector(
    unit="char", start=[Keyframe(0.0, 0.47)], end=[Keyframe(0.0, 0.53)]
)


def _title(text: str, animators=(), style=None, align="center", **kw) -> Layer:
    """A white test title carrying the given animators.

    Wide and always active so no clipping skews a measure. `align`: CENTERED text puts its middle letter at
    the box center, making both pivots coincide, so the pivot check left-aligns it.
    """
    return Layer(
        id="title_layer", kind="title", z=kw.pop("z", 0), start=0.0, end=99.0,
        x=kw.pop("x", 10.0), y=kw.pop("y", 45.0),
        width=kw.pop("w", 80.0), height=kw.pop("h", 10.0),
        content=TitleContent(
            text=text, font_id="anton", font_size=5.0,
            style=style or Style(fill=SolidFill(color="#FFFFFF")),
            horizontal_align=align, animators=list(animators),
        ),
        **kw,
    )


def _in_mask(mask: np.ndarray, y: int, x: int) -> bool:
    """True if `(y, x)` falls in the mask: the fill's edge test."""
    return 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and bool(mask[y, x])


def _neighbors(y: int, x: int) -> tuple[tuple[int, int], ...]:
    return ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1))


def _flood_clear(mask: np.ndarray, origin: tuple[int, int]) -> None:
    """Clears the connected ink blob containing `origin`, by a stack walk."""
    stack = [origin]
    while stack:
        y, x = stack.pop()
        if _in_mask(mask, y, x):
            mask[y, x] = False
            stack.extend(_neighbors(y, x))


def _components(mask: np.ndarray) -> int:
    """Number of CONNECTED ink blobs, 4-neighbourhood.

    COUNTING is the only way to say "exactly half the letters" rather than "looks like half".
    """
    remaining, total = mask.copy(), 0
    while remaining.any():
        total += 1
        ys, xs = np.nonzero(remaining)
        _flood_clear(remaining, (int(ys[0]), int(xs[0])))
    return total


def _band_bbox(mask: np.ndarray, band: tuple[int, int]) -> tuple[int, int, int, int]:
    """Bounding box of the ink in a column BAND: per band isolates a letter independently of layout."""
    column = np.zeros_like(mask)
    column[:, band[0]:band[1] + 1] = mask[:, band[0]:band[1] + 1]
    return _bbox(column)


def _channel_centroid(frame: np.ndarray, channel: str) -> tuple[float, float]:
    """Centroid of a color CHANNEL: white ink or colored shadow.

    They overlap; separating by color measures their gap without undoing the composition (red shadow =
    `r - g`, white letter = `min(g, b)`).
    """
    red, green, blue = (frame[:, :, i].astype(np.float64) for i in range(3))
    weights = np.minimum(green, blue) if channel == "white" else np.clip(red - green, 0, None)
    ys, xs = np.nonzero(weights)
    mass = weights[ys, xs]
    return (
        float((xs * mass).sum() / mass.sum() + 0.5),
        float((ys * mass).sum() / mass.sum() + 0.5),
    )


def _shadow_offset(frame: np.ndarray) -> tuple[float, float]:
    """Vector gap between the letter's centroid and its shadow's."""
    letter, shadow = _channel_centroid(frame, "white"), _channel_centroid(frame, "red")
    return letter[0] - shadow[0], letter[1] - shadow[1]


@needs_fonts
def test_anim_weights() -> None:
    """A weight of 0.5 moves EXACTLY 50 px: proof it is not a boolean.

    One character under a `ramp_up` selector over [0, 1] carries weight exactly 0.5 and the `dx` track
    rises 0 to 100; all-or-nothing would give 0 or 100.
    """
    anim = TextAnimator(
        selector=RangeSelector(unit="char", shape="ramp_up"),
        tracks={"dx": [Keyframe(0.0, 0.0), Keyframe(1.0, 100.0)]},
    )
    rest = _centroid(_frame([_title("M")]))
    seen = _centroid(_frame_at([_title("M", [anim])], 1.0))
    diff = seen[0] - rest[0]
    print(f"  poids 0,5 × dx 100 : déplacement {diff:.3f} px (attendu 50)")
    assert abs(diff - 50.0) < CENTROID_TOLERANCE, f"weight not proportional: {diff:.3f} px"


@needs_fonts
def test_anim_pivot() -> None:
    """Enlarging the MIDDLE letter x2: neighbours still, the letter doubled in place.

    The pivot is the unit's INK, not the layer's: around the box the letter would orbit and move its
    neighbours. Measured per column band: the middle "L"'s width and center, and the stillness of the other
    four. LEFT-ALIGNED, else the unit and layer pivots would coincide and the check be blind.
    """
    anim = TextAnimator(
        selector=MIDDLE,
        tracks={"scale_x": [Keyframe(0.0, 2.0)], "scale_y": [Keyframe(0.0, 2.0)]},
    )
    rest = _ink(_frame([_title(LETTERS, align="left")]))
    animated = _ink(_frame([_title(LETTERS, [anim], align="left")]))
    bands = _bands(rest.T)
    animated_bands = _bands(animated.T)
    assert len(bands) == 5 == len(animated_bands), (
        f"{len(bands)} bands at rest, {len(animated_bands)} animated, 5 expected — "
        "the enlarged letter overflowed onto its neighbours (pivot taken on the layer?)"
    )
    middle, animated_middle = _band_bbox(rest, bands[2]), _band_bbox(animated, animated_bands[2])
    width = middle[2] - middle[0] + 1
    animated_width = animated_middle[2] - animated_middle[0] + 1
    center, animated_center = (middle[0] + middle[2]) / 2, (animated_middle[0] + animated_middle[2]) / 2
    print(
        f"  milieu : largeur {width} → {animated_width} px (attendu ×2), "
        f"centre {center:.1f} → {animated_center:.1f}"
    )
    assert abs(animated_width - 2 * width) <= 2, f"width ×{animated_width / width:.2f}"
    assert abs(animated_center - center) <= 1, "the middle 'L' slid: pivot on the layer?"
    moved = [
        i for i in (0, 1, 3, 4)
        if not np.array_equal(_band_bbox(rest, bands[i]), _band_bbox(animated, animated_bands[i]))
    ]
    print(f"  voisines déplacées : {moved} (attendu [])")
    assert not moved, f"neighbours {moved} moved: pivot taken on the layer?"


@needs_fonts
def test_anim_shadow() -> None:
    """A displaced unit takes its shadow with it: the letter/shadow gap does not change.

    The effect stack draws the same blob several times (shadow, then fill); a matrix pushed only for the fill
    would shift the gap by `dx`. Measured on white-letter and red-shadow centroids at `dx = 0` and 60.
    """
    style = Style(
        fill=SolidFill(color="#FFFFFF"),
        shadows=[Shadow(dx=0.8, dy=0.8, blur=0.6, fill=SolidFill(color="#FF0000"))],
    )
    anim = TextAnimator(
        selector=RangeSelector(unit="char"),
        tracks={"dx": [Keyframe(0.0, 0.0), Keyframe(1.0, 60.0)]},
    )
    title_layer = _title("OMBRE", [anim], style=style)
    rest, displaced_frame = _frame_at([title_layer], 0.0), _frame_at([title_layer], 1.0)
    slide_px = _channel_centroid(displaced_frame, "white")[0] - _channel_centroid(rest, "white")[0]
    diff, displaced_diff = _shadow_offset(rest), _shadow_offset(displaced_frame)
    print(
        f"  lettre déplacée de {slide_px:.3f} px ; écart lettre/ombre "
        f"({diff[0]:.2f}, {diff[1]:.2f}) → ({displaced_diff[0]:.2f}, {displaced_diff[1]:.2f})"
    )
    assert abs(slide_px - 60.0) < CENTROID_TOLERANCE, f"the letter did not move 60 px: {slide_px:.3f}"
    for before, after in zip(diff, displaced_diff):
        assert abs(after - before) < CENTROID_TOLERANCE, f"shadow detached: {before:.2f} → {after:.2f}"


@needs_fonts
def test_anim_typewriter() -> None:
    """Opacity 0, `char_no_space`, animated `start` 0→1: EXACTLY five letters at mid-course.

    Counts ink components: half of the ten letters (spaces excluded) are still hidden.
    """
    anim = TextAnimator(
        selector=RangeSelector(
            unit="char_no_space",
            start=[Keyframe(0.0, 0.0), Keyframe(1.0, 1.0)],
        ),
        tracks={"opacity": [Keyframe(0.0, 0.0)]},
    )
    title_layer = _title("A B C D E F G H I J", [anim])
    first_count = _components(_ink(_frame_at([title_layer], 0.0)))
    middle_count = _components(_ink(_frame_at([title_layer], 0.5)))
    last_count = _components(_ink(_frame_at([title_layer], 1.0)))
    print(f"  composantes d'encre : début {first_count}, mi-course {middle_count}, fin {last_count}")
    assert (first_count, middle_count, last_count) == (0, 5, 10), (
        f"wrong reveal: {first_count}, {middle_count}, {last_count}"
    )


@needs_fonts
def test_anim_independence() -> None:
    """Two animators do not contaminate each other: per-word scale AND per-character opacity.

    Requires ONE component (second character hidden) and a double width (first enlarged): each witnesses
    the other.
    """
    scale_anim = TextAnimator(
        selector=RangeSelector(unit="word"),
        tracks={"scale_x": [Keyframe(0.0, 2.0)], "scale_y": [Keyframe(0.0, 2.0)]},
    )
    opacity_animator = TextAnimator(
        selector=RangeSelector(
            unit="char", start=[Keyframe(0.0, 0.5)], end=[Keyframe(0.0, 1.0)]
        ),
        tracks={"opacity": [Keyframe(0.0, 0.0)]},
    )
    composed = _ink(_frame([_title("MM", [scale_anim, opacity_animator])]))
    reference = _extent(_bbox(_ink(_frame([_title("M")]))), "x")
    width = _extent(_bbox(composed), "x")
    print(
        f"  « MM » composé : {_components(composed)} composante(s), "
        f"largeur {width} px contre {reference} pour un « M » nu"
    )
    assert _components(composed) == 1, "the second character is not hidden by the opacity"
    assert abs(width - 2 * reference) <= 4, (
        f"the first character is not enlarged: width {width} vs 2 × {reference}"
    )


# ── the margin follows animator EXCURSION ───────────────────────────────────
#
# The surface margin is taken on the ink AT REST, but an animator pushes each unit out of it; unbounded,
# the most displaced letter leaves the surface and VANISHES silently. Five "I"s weighted 0.111 / 0.556 /
# 1.000, at four amplitudes, then under an OVERSHOOT curve.

# 84 px font in a 192 px box at `SIZE` scale: 7 % and 16 %.
ORACLE_TEXT = "I I I I I"
ORACLE_FONT, ORACLE_HEIGHT = 7.0, 16.0
# The "back" Bézier: its `y` leave [0, 1], so the value OVERSHOOTS the arrival keyframe mid-segment,
# where a bound on the keyframes alone would be too short.
ORACLE_OVERSHOOT = (0.68, -0.55, 0.27, 1.55)


def _oracle_title(animators) -> Layer:
    """The oracle title: five spaced "I"s, a `dy` track, nothing else.

    Letters move only in `y`, so their column bands stay put and the shift reads without matching blobs.
    """
    return Layer(
        id="oracle", kind="title", z=0, start=0.0, end=99.0,
        x=10.0, y=42.0, width=80.0, height=ORACLE_HEIGHT,
        content=TitleContent(
            text=ORACLE_TEXT, font_id="anton", font_size=ORACLE_FONT,
            style=Style(fill=SolidFill(color="#FFFFFF")),
            animators=list(animators),
        ),
    )


def _dy(amplitude: float, easing: Easing = "linear") -> TextAnimator:
    """A `triangle` selector over the whole text, a `dy` track from 0 to `amplitude`."""
    return TextAnimator(
        selector=RangeSelector(unit="char", shape="triangle"),
        tracks={"dy": [Keyframe(0.0, 0.0, easing=easing), Keyframe(1.0, amplitude)]},
    )


def _letter_centers(mask: np.ndarray) -> list[float]:
    """VERTICAL center of each letter, isolated by its column band."""
    centers = []
    for top, bottom in _bands(mask.T):
        ys = np.nonzero(mask[:, top:bottom + 1].any(axis=1))[0]
        centers.append((ys.min() + ys.max()) / 2)
    return centers


def _check_offsets(mask, rest, weights, value, amplitude) -> None:
    """Five letters still there, each displaced by `weights * value`.

    A clipped unit loses pixels and its center lies; a VANISHED unit drops the count below five. Both
    count AND displacement are required, to one anti-aliasing pixel.
    """
    shapes = _components(mask)
    assert shapes == 5, (
        f"at {amplitude:.0f} px, {shapes} shape(s) instead of 5 — "
        "a displaced unit was clipped"
    )
    centers = _letter_centers(mask)
    assert len(centers) == 5, f"{len(centers)} letter band(s) instead of 5"
    for center, rest_position, unit_weight in zip(centers, rest, weights):
        diff = center - rest_position
        expected = unit_weight * value
        assert abs(diff - expected) <= 1.0, (
            f"displacement {diff:.2f} px, expected weight × value = {expected:.2f}"
        )


@needs_fonts
def test_anim_overflow() -> None:
    """A too-displaced unit is no longer clipped: the margin follows the excursion.

    At high amplitude the weight-1 unit leaves the layer box; unless the surface is widened by the animators'
    excursion it is clipped, the shape count falls under five and its displacement lies. Requires five letters
    displaced by `weights * amplitude` (`triangle`: 0.111 / 0.556 / 1.000) to one pixel, then the same under an
    OVERSHOOT curve, where a margin taken on the keyframes' maximum would clip the peak.
    """
    rest = _letter_centers(_ink(_frame([_oracle_title(())])))
    weights = text_range.weights(9, 0.0, 1.0, 0.0, "triangle")[::2]
    for amplitude in (60.0, 90.0, 120.0, 200.0):
        mask = _ink(_frame_at([_oracle_title((_dy(amplitude),))], 1.0))
        _check_offsets(mask, rest, weights, amplitude, amplitude)
        print(
            f"  amplitude {amplitude:.0f} : 5 lettres, déplacements "
            f"{[round(p * amplitude, 1) for p in weights]} px"
        )
    overshoot = _dy(200.0, easing=ORACLE_OVERSHOOT)
    peak = 0.0
    for t in (0.5, 0.79, 1.0):
        value = text_range.animated_values(overshoot, t)["dy"]
        peak = max(peak, value)
        _check_offsets(
            _ink(_frame_at([_oracle_title((overshoot,))], t)),
            rest, weights, value, 200.0,
        )
    print(f"  dépassement : crête {peak:.1f} px > 200, cinq lettres à chaque instant")


# ── groups: compose FIRST, attenuate AFTER ──────────────────────────────────
#
# A group renders its children offscreen (`saveLayer`), then recomposes THAT surface with the group's paint.
# The central check is the ORDER: two separate 50 % layers attenuate before composing (the lower shows
# through); in a 50 % group they compose first, then are halved. The numbers must differ and the group's obey
# arithmetic. Other checks cover GEOMETRY: the group's `Transform` moves children as a block, composes with
# theirs, and vanishes to the pixel when neutral.

UNDER_ORIGIN = 40.0  # origin (x and y) of the UNDER rectangle, in % of the scene
SIDE = 20.0  # common side of both rectangles
OVER_ORIGIN = 50.0  # origin of the OVER one: offset, hence overlap
GREEN, RED = "#00FF00", "#FF0000"
# Center of the overlap area, in pixels of the square scene (`SIZE`): under [480, 720), over
# [600, 840) → common [600, 720), center (660, 660).
OVERLAP = (660, 660)


def _pixel(frame: np.ndarray, y: int, x: int) -> tuple[int, int, int]:
    """RGB color of one pixel: a precise point, not an average."""
    return tuple(int(v) for v in frame[y, x, :3])


def _two_rectangles() -> list[Layer]:
    """The under and over rectangles, OPAQUE, overlapping."""
    return [
        _rect(UNDER_ORIGIN, UNDER_ORIGIN, SIDE, SIDE, 0, GREEN),
        _rect(OVER_ORIGIN, OVER_ORIGIN, SIDE, SIDE, 1, RED),
    ]


@needs_fonts
def test_group_composes_attenuated() -> None:
    """Two 50 % rectangles: separate, the lower shows through; grouped, it does not.

    Separate, each layer is attenuated BEFORE composing; grouped, children compose FIRST (opaque red wins) then
    the result is attenuated. The colors must differ and the group's equal half the opaque composition.
    """
    yy, xx = OVERLAP
    sep = _pixel(_frame([
        _rect(UNDER_ORIGIN, UNDER_ORIGIN, SIDE, SIDE, 0, GREEN, opacity=0.5),
        _rect(OVER_ORIGIN, OVER_ORIGIN, SIDE, SIDE, 1, RED, opacity=0.5),
    ]), yy, xx)
    full = _pixel(_frame([_group_layer(_two_rectangles())]), yy, xx)
    group = _pixel(
        _frame([_group_layer(_two_rectangles(), transform=Transform(opacity=0.5))]),
        yy, xx,
    )
    expected = tuple(round(v * 0.5) for v in full)
    print(
        f"  recouvrement : séparés {sep}  groupe {group}  "
        f"(composition opaque {full} → moitié {expected})"
    )
    assert sep != group, (
        "the two values are equal: the group is only a loop over the "
        "children, it precomposes nothing"
    )
    for seen, wanted in zip(group, expected):
        assert abs(seen - wanted) <= 1, (
            f"the grouped overlap {group} is not the opaque composition "
            f"{full} halved {expected}"
        )
    assert sep[1] > group[1], (
        f"the green underneath does not show through in the separate case {sep} "
        f"though it is absent from the group {group}"
    )


@needs_fonts
def test_group_translation() -> None:
    """A group `Transform` moves ALL children by the same vector.

    Measured on the centroid of TWO children, one high and one low: a per-child displacement would deviate.
    """
    children = [
        _rect(30.0, 20.0, 20.0, 8.0, 0, GREEN),
        _rect(55.0, 70.0, 20.0, 8.0, 1, RED),
    ]
    rest = _centroid(_frame([_group_layer(children)]))
    displaced = _centroid(
        _frame([_group_layer(children, transform=Transform(dx=100.0, dy=-60.0))])
    )
    diff = (displaced[0] - rest[0], displaced[1] - rest[1])
    print(
        f"  groupe dx=+100 dy=-60 : barycentre {rest[0]:.3f},{rest[1]:.3f} → "
        f"{displaced[0]:.3f},{displaced[1]:.3f}  déplacement {diff[0]:+.4f},{diff[1]:+.4f}"
    )
    assert abs(diff[0] - 100.0) < CENTROID_TOLERANCE, f"the group moved x by {diff[0]:+.4f}"
    assert abs(diff[1] + 60.0) < CENTROID_TOLERANCE, f"the group moved y by {diff[1]:+.4f}"


@needs_fonts
def test_group_composition_transform() -> None:
    """A child at `dx = 50` in a group at `dx = 100` ends up at 150 px.

    Transforms COMPOSE: the group's must not overwrite the child's (overwriting gives 100).
    """
    child = _rect(40.0, 45.0, 12.0, 8.0, 0, GREEN)
    rest = _centroid(_frame([_group_layer([child])]))
    dragged = _centroid(_frame([_group_layer(
        [_rect(40.0, 45.0, 12.0, 8.0, 0, GREEN, transform=Transform(dx=50.0))],
        transform=Transform(dx=100.0),
    )]))
    diff = dragged[0] - rest[0]
    print(
        f"  enfant dx=50 dans un groupe dx=100 : barycentre {rest[0]:.3f} → "
        f"{dragged[0]:.3f}  déplacement {diff:.3f} px (attendu 150)"
    )
    assert abs(diff - 150.0) < CENTROID_TOLERANCE, (
        f"the transform does not compose: {diff:.3f} px instead of 150"
    )


@needs_fonts
def test_group_pivot_rotation() -> None:
    """A group's rotation turns around the GROUP's pivot, not the child's.

    An OFF-CENTER child must change POSITION, not just orientation; compared with the point rotated around the
    group pivot by hand (`_expected_point`).
    """
    box_rect = dict(x=40.0, y=45.0, w=20.0, h=10.0)
    child = _rect(60.0, 20.0, 10.0, 6.0, 0, GREEN)
    transform = Transform(rotation=30.0)
    rest = _centroid(_frame([_group_layer([child], **box_rect)]))
    seen = _centroid(_frame([_group_layer([child], transform=transform, **box_rect)]))
    pivot = _pivot(transform, box_rect["x"], box_rect["y"], box_rect["w"], box_rect["h"])
    expected = _expected_point(transform, pivot, rest)
    diff = math.hypot(seen[0] - expected[0], seen[1] - expected[1])
    print(
        f"  rotation 30° autour du pivot ({pivot[0]:.1f}, {pivot[1]:.1f}) : "
        f"barycentre {rest[0]:.2f},{rest[1]:.2f} → {seen[0]:.2f},{seen[1]:.2f}  "
        f"attendu {expected[0]:.2f},{expected[1]:.2f}  écart {diff:.3f} px"
    )
    assert math.hypot(seen[0] - rest[0], seen[1] - rest[1]) > 1.0, (
        "the off-center child did not move: pivot taken on the child?"
    )
    assert diff < CENTROID_TOLERANCE, (
        f"off by {diff:.3f} px from the group pivot — rotation around the child?"
    )


@needs_fonts
def test_group_identity() -> None:
    """A neutral single-child group renders the frame pixel-IDENTICAL.

    The child OVERFLOWS (a shadow) on purpose: the bit-exact gate is on the whole group and the overflow must
    pass unclipped.
    """
    child = _shadowed(x=20.0, y=20.0, w=30.0, h=12.0)
    single = _frame([child])
    group = _frame([_group_layer([child], x=20.0, y=20.0, w=30.0, h=12.0)])
    diff = int(np.abs(single - group).max())
    different = int((single != group).any(axis=2).sum())
    print(f"  groupe neutre à un enfant : écart max {diff}, {different} pixel(s) différent(s)")
    assert (single == group).all(), (
        f"the neutral group is not the identity: max diff {diff}"
    )


@needs_fonts
def test_group_empty() -> None:
    """A group with no ACTIVE child paints nothing, neither surface nor background.

    Two cases: no child, and a child whose window misses the rendered instant.
    """
    control = _frame([_rect(10.0, 10.0, 20.0, 8.0, 5, GREEN)])
    empty = _frame([_rect(10.0, 10.0, 20.0, 8.0, 5, GREEN), _group_layer([])])
    inactive = _frame([
        _rect(10.0, 10.0, 20.0, 8.0, 5, GREEN),
        _group_layer([_rect(40.0, 40.0, 20.0, 20.0, 0, RED)], start=50.0, end=60.0),
    ])
    print(
        f"  groupe vide : {int((empty != control).any(axis=2).sum())} pixel(s) peint(s) ; "
        f"aucun enfant actif : {int((inactive != control).any(axis=2).sum())}"
    )
    assert (empty == control).all(), "an empty group painted something"
    assert (inactive == control).all(), "a group with no active child painted something"


@needs_fonts
def test_group_nesting() -> None:
    """A group in a group composes both `Transform`s; and it is BOUNDED.

    The child moves by the inner `dx` PLUS the outer's. A group citing itself must raise instead of
    unrolling the stack to exhaustion.
    """
    child = _rect(40.0, 45.0, 12.0, 8.0, 0, GREEN)
    rest = _centroid(_frame([_group_layer([child])]))
    inner = _group_layer([child], transform=Transform(dx=50.0), w=100.0, h=100.0)
    outer = _group_layer([inner], transform=Transform(dx=100.0))
    diff = _centroid(_frame([outer]))[0] - rest[0]
    print(
        f"  enfant dx=50 dans un groupe interne, groupe externe dx=100 : "
        f"déplacement {diff:.3f} px (attendu 150)"
    )
    assert abs(diff - 150.0) < CENTROID_TOLERANCE, (
        f"nested transforms do not compose: {diff:.3f} px"
    )
    cycle = _group_layer([])
    cycle.content.children.append(cycle)
    try:
        _frame([cycle])
    except ValueError:
        print(f"  cycle de groupes : borné à {MAX_GROUP_DEPTH} niveaux (ValueError)")
    else:
        raise AssertionError("a group cycle was not bounded")


# ── glows: spread dilates, inner does not overflow ──────────────────────────
#
# A glow's `spread` DILATES the shape before blurring (Photoshop's "spread", `box-shadow`'s fourth radius).
# A blur does not: at the median threshold its 50 % contour stays ON the edge, whereas dilation pushes the
# edge `spread` each side, the box `2*spread`. The inner glow paints on the inverse of the shape: INSIDE only.

# Glow radius in frame PIXELS for round numbers; the model carries them in % of scene height (like
# `Glow.blur`) and `_halo` converts.
_HALO_PIXELS = 100.0 / SIZE


def _halo(
    spread_px: float = 0.0, blur_px: float = 0.0, kind: str = "outer",
    color: str = "#FF0000",
) -> Layer:
    """A white rectangle carrying ONE glow, to measure dilation and overflow.

    `blur_px`/`spread_px` are frame pixels (`Glow.blur` and `Glow.spread` are in % of scene height, like
    `Shadow.blur`).
    """
    return _box_layer(
        glows=[
            Glow(
                blur=blur_px * _HALO_PIXELS,
                spread=spread_px * _HALO_PIXELS,
                kind=kind,
                fill=SolidFill(color=color),
            )
        ]
    )


@needs_fonts
def test_halo_zero_spread_neutral() -> None:
    """Zero spread: the glow draws PIXEL-identical to a zero-offset shadow.

    They differ only by name (same blur, shape, place): proves zero spread adds nothing, guarding the legacy
    glow bit for bit.
    """
    halo = _frame([_halo(blur_px=9.0)])
    shadow = _frame(
        [
            _box_layer(
                shadows=[
                    Shadow(
                        dx=0.0, dy=0.0, blur=9.0 * _HALO_PIXELS,
                        fill=SolidFill(color="#FF0000"),
                    )
                ]
            )
        ]
    )
    assert np.array_equal(halo, shadow), (
        "spread=0 altered the glow: it no longer matches the zero-offset shadow"
    )
    print("  halo externe à spread=0 identique au pixel à l'ombre de décalage nul")


@needs_fonts
def test_halo_spread_dilates() -> None:
    """Zero blur, spread `S`: the box grows by `2*S`, to one pixel.

    Tells a true DILATION from extra blur, which widens the box without a crisp edge. Three spreads.
    """
    reference = _bbox(_ink(_frame([_box_layer()])))
    ref_width = reference[2] - reference[0]
    ref_height = reference[3] - reference[1]
    for spread_px in (6.0, 12.0, 24.0):
        box_rect = _bbox(_ink(_frame([_halo(spread_px=spread_px)])))
        measure = (box_rect[2] - box_rect[0] - ref_width, box_rect[3] - box_rect[1] - ref_height)
        expected = round(2 * spread_px)
        print(
            f"  spread {spread_px:>4.0f}px : élargissement {measure} "
            f"(attendu ({expected}, {expected}))"
        )
        for value in measure:
            assert abs(value - expected) <= 1, (
                f"spread {spread_px:.0f}px: widening {value}px, "
                f"expected {expected}px — this is not a dilation"
            )


@needs_fonts
def test_halo_inner_does_not_overflow() -> None:
    """Inner glow bounded to the shape; outer glow, same settings, larger.

    Compared with the BARE shape: the inner glow is an inner band (box = the shape's), the outer dilates then
    blurs (larger on BOTH axes). One proves the inverted inner mask, the other that the measure sees overflow.
    """
    bare_shape = _bbox(_ink(_frame([_box_layer()])))
    inner = _bbox(_ink(_frame([_halo(spread_px=12.0, blur_px=6.0, kind="inner")])))
    outer = _bbox(_ink(_frame([_halo(spread_px=12.0, blur_px=6.0, kind="outer")])))
    print(f"  forme nue {bare_shape} ; halo interne {inner} ; halo externe {outer}")
    assert inner == bare_shape, f"the inner glow overflows the shape: {inner} vs {bare_shape}"
    assert (
        outer[2] - outer[0] > bare_shape[2] - bare_shape[0]
        and outer[3] - outer[1] > bare_shape[3] - bare_shape[1]
    ), "the outer glow does not overflow: the measurement sees no overflow"


@needs_fonts
def test_halo_inner_painted() -> None:
    """Inner glow: the inner edge is TINTED, the center keeps the fill.

    An empty mask would pass the no-overflow check while drawing nothing: here the COLOR is read.
    """
    frame = _frame([_halo(blur_px=10.0, kind="inner")])
    box_rect = _bbox(_ink(frame))
    center_x = (box_rect[0] + box_rect[2]) // 2
    center_y = (box_rect[1] + box_rect[3]) // 2
    edge = frame[box_rect[1] + 4, center_x, :3]
    center = frame[center_y, center_x, :3]
    print(
        f"  bord intérieur {tuple(int(v) for v in edge)} vs centre "
        f"{tuple(int(v) for v in center)}"
    )
    assert not np.array_equal(edge, center), (
        "the inner glow paints nothing: inner edge and center are identical"
    )


CHECKS = (
    test_identity,
    test_anchor,
    test_round_trip,
    test_rotation_preserved,
    test_translation,
    test_scale,
    test_isolation,
    test_opacity,
    test_scale_hook,
    test_animation_displacement,
    test_animation_scale,
    test_animation_opacity,
    test_animation_easing_left,
    test_easing_linear_equal,
    test_easing_bounds,
    test_easing_midway,
    test_easing_direction,
    test_easing_overshoot,
    test_easing_monotonicity,
    test_easing_resolution,
    test_animation_easing,
    test_background_narrow_block,
    test_background_padding,
    test_background_lines,
    test_background_empty_line,
    test_background_empty,
    test_range_count,
    test_range_half,
    test_range_offset,
    test_range_bounds,
    test_anim_weights,
    test_anim_pivot,
    test_anim_shadow,
    test_anim_typewriter,
    test_anim_independence,
    test_anim_overflow,
    test_group_composes_attenuated,
    test_group_translation,
    test_group_composition_transform,
    test_group_pivot_rotation,
    test_group_identity,
    test_group_empty,
    test_group_nesting,
    test_halo_zero_spread_neutral,
    test_halo_spread_dilates,
    test_halo_inner_does_not_overflow,
    test_halo_inner_painted,
)


if __name__ == "__main__":
    for check in CHECKS:
        print(check.__name__)
        check()
    print(f"OK — {len(CHECKS)} contrôles")
