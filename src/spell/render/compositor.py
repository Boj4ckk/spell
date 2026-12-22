import math
from typing import Iterator, Optional

import skia

from spell.io.decoder import reading_sources
from spell.render import effects
from spell.render.animation import transform_at
from spell.render.cache import rasterize_cached
from spell.render.color_key import color_filter
from spell.render.rasterizer import _unit_matrix, tilt_matrix
from spell.render.resolver import active_layers
from spell.scene import (
    GroupContent,
    ImageContent,
    Layer,
    Raster,
    Scene,
    StackedTitleContent,
    Transform,
    VideoContent,
)

# `drawImage` defaults to `kNearest` in this binding; measured: a 45-degree edge gets only 77 alpha
# levels there versus 217 here, i.e. staircase steps on any rotation. Catmull-Rom measured the best
# round-trip fidelity (+30 then -30 degrees: max error 45 levels versus 69 for Mitchell) and stays the
# sharpest on enlargement (edge gradient 39.7 versus 30.5).
SAMPLING = skia.SamplingOptions(skia.CubicResampler.CatmullRom())

# The 16 `Blend` modes mapped to Skia's, all present natively (checked by introspecting
# `skia.BlendMode`). `normal` is `kSrcOver` and NEVER appears in a paint: it is the default, so an
# unblended layer takes the former path with no paint at all.
#
# Blending happens in GAMMA-ENCODED RGB, on purpose. Measured here: `screen(0.5, 0.5)` gives 192,
# i.e. `(1 - 0.5^2) * 255 = 191.7`, so arithmetic applies to the stored sRGB values, not their
# linearization (which would give ~218). The surface has no colour space (`colorSpace() is None`),
# putting Skia in its legacy mode where bytes are taken as numbers. This matches ffmpeg's `blend`,
# so a `screen` overlay renders the same brightness as before, not a lighter one.
BLEND_MODES = {
    'multiply': skia.BlendMode.kMultiply,
    'screen': skia.BlendMode.kScreen,
    'overlay': skia.BlendMode.kOverlay,
    'darken': skia.BlendMode.kDarken,
    'lighten': skia.BlendMode.kLighten,
    'color-dodge': skia.BlendMode.kColorDodge,
    'color-burn': skia.BlendMode.kColorBurn,
    'hard-light': skia.BlendMode.kHardLight,
    'soft-light': skia.BlendMode.kSoftLight,
    'difference': skia.BlendMode.kDifference,
    'exclusion': skia.BlendMode.kExclusion,
    'plus': skia.BlendMode.kPlus,
    'hue': skia.BlendMode.kHue,
    'saturation': skia.BlendMode.kSaturation,
    'color': skia.BlendMode.kColor,
    'luminosity': skia.BlendMode.kLuminosity,
}

# Maximum group nesting depth. Nesting is allowed (recursive precomposition) but a scene citing itself
# would loop until the stack is exhausted; the bound turns that into a clear error instead of an
# opaque `RecursionError`. 16 levels far exceed a real edit.
MAX_GROUP_DEPTH = 16


def _is_identity(transform: Transform) -> bool:
    """Return True when the transform moves no pixel.

    The composite then skips the matrix: even an identity matrix routes drawing
    through the resampler, and the frame would stop being pixel-identical to one
    rendered without a transform (the only check that catches an operation-order error).
    """
    return (
        transform.scale_x == 1.0
        and transform.scale_y == 1.0
        and transform.rotation == 0.0
        and transform.skew_x == 0.0
        and transform.skew_y == 0.0
        and transform.rotate_x == 0.0
        and transform.rotate_y == 0.0
        and transform.dx == 0.0
        and transform.dy == 0.0
    )


def _is_neutral(layer: Layer) -> bool:
    """Return True when the layer has nothing to say on how its pixels arrive (normal blend, no colour key).

    Such a layer must take EXACTLY the former path, not an equivalent one.
    """
    return layer.blend == 'normal' and layer.color_key is None


def _layer_paint(layer: Layer, opacity: float) -> Optional[skia.Paint]:
    """Return the layer's paint, or `None` when nothing needs setting.

    `None` rather than a bare `Paint()`: a default paint engages its own resampling
    path in Skia and the frame would stop being bit-identical. Opacity, blend and
    colour key ACCUMULATE in one paint: the colour filter transforms the source,
    alpha attenuates it, the blend mode decides how it meets the backdrop.
    """
    settings = {}
    if opacity < 1.0:
        settings['Alphaf'] = opacity
    if layer.blend != 'normal':
        settings['BlendMode'] = BLEND_MODES[layer.blend]
    if layer.color_key is not None:
        settings['ColorFilter'] = color_filter(layer.color_key)
    return skia.Paint(**settings) if settings else None


def _css_order(layer: Layer) -> bool:
    """Return True when the layer's content is the image of a CSS page."""
    return isinstance(layer.content, StackedTitleContent)


def _push_transform(
    canvas: skia.Canvas,
    transform: Transform,
    pos_x: float,
    pos_y: float,
    box_w: float,
    box_h: float,
    css: bool = False,
) -> None:
    """Push the layer matrix; read it BACKWARDS (the last call applies first).

    Anchor to origin, tilt in 3D, rotate, skew, scale, anchor back, then shift by `dx`/`dy` (output
    pixels, unscaled). `pos_*`, `box_*` are output pixels. The pivot is taken on the
    layer BOX, not the rasterized image, which is larger by the shadow/glow overflow:
    it would shift by the blur size and MOVE when the shadow is edited.

    `css` composes in a browser's order instead (`_unit_matrix`): stacked titles only.
    """
    pivot_x = pos_x + transform.anchor_x * box_w
    pivot_y = pos_y + transform.anchor_y * box_h
    if css:
        canvas.concat(_unit_matrix(transform, (pivot_x, pivot_y), css=True))
        return
    canvas.translate(transform.dx, transform.dy)
    canvas.translate(pivot_x, pivot_y)
    canvas.concat(tilt_matrix(transform))
    canvas.rotate(transform.rotation)
    # One Skia shear matrix [[1, tan skew_x], [tan skew_y, 1]], not two composed CSS
    # skews: the two differ only when both angles are non-zero.
    canvas.skew(
        math.tan(math.radians(transform.skew_x)),
        math.tan(math.radians(transform.skew_y)),
    )
    canvas.scale(transform.scale_x, transform.scale_y)
    canvas.translate(-pivot_x, -pivot_y)


def _draw_raster(
    canvas: skia.Canvas,
    raster: Raster,
    pos_x: float,
    pos_y: float,
    paint: skia.Paint,
) -> None:
    """Draw the image at its LOGICAL size whatever its density.

    `raster.scale` is image pixels per output pixel: divide by it or a denser
    raster would display larger. The overflow (`anchor_x`/`anchor_y`) is in image
    pixels too and is divided likewise.
    """
    canvas.drawImageRect(
        raster.image,
        skia.Rect.MakeXYWH(
            pos_x - raster.anchor_x / raster.scale,
            pos_y - raster.anchor_y / raster.scale,
            raster.image.width() / raster.scale,
            raster.image.height() / raster.scale,
        ),
        SAMPLING,
        paint,
    )


def _filtered(
    canvas: skia.Canvas, layer: Layer, transform: Transform,
    scene_w: float, scene_h: float, body, bounds: Optional[skia.Rect] = None,
) -> None:
    """Draw `body(paint)` as the filtered, clipped, transformed element the layer is.

    Opacity and blend apply to the FILTERED result, the colour key to the source: CSS order.
    `bounds` is what `body` draws, when known: the filter then works on that, not on the frame.
    """
    pos_x, pos_y = layer.x / 100 * scene_w, layer.y / 100 * scene_h
    box_w = round(layer.width / 100 * scene_w)
    box_h = round(layer.height / 100 * scene_h)
    canvas.save()
    _push_transform(canvas, transform, pos_x, pos_y, box_w, box_h, _css_order(layer))
    if transform.opacity < 1.0 or layer.blend != 'normal':
        canvas.saveLayer(None, skia.Paint(
            Alphaf=max(0.0, transform.opacity),
            BlendMode=BLEND_MODES.get(layer.blend, skia.BlendMode.kSrcOver),
        ))
    key = None if layer.color_key is None else skia.Paint(ColorFilter=color_filter(layer.color_key))
    clips = effects.clips_of(transform, skia.Rect.MakeXYWH(pos_x, pos_y, box_w, box_h))
    with effects.element(canvas, effects.filter_of(transform), clips, bounds=bounds):
        body(key)
    # Back to the caller's state: the layer above and the matrix.
    if transform.opacity < 1.0 or layer.blend != 'normal':
        canvas.restore()
    canvas.restore()


def blank_surface(scene: Scene) -> skia.Surface:
    """Return the output surface, cleared to black: the backdrop to composite onto."""
    surface = skia.Surface(scene.width, scene.height)
    surface.getCanvas().clear(skia.ColorBLACK)
    return surface


def render_frame(scene:Scene, t:float) -> skia.Image:
    surface = blank_surface(scene)
    canvas = surface.getCanvas()

    for layer in active_layers(t, scene.layers):
        _draw_layer(canvas, layer, scene.width, scene.height, t)
    return surface.makeImageSnapshot()


def _blur_backdrops(
    canvas: skia.Canvas, layer: Layer, raster: Raster, transform: Transform, scene_w: float, scene_h: float,
) -> None:
    """Blur what is already painted under the shapes the raster names, moved as the layer is."""
    pos_x, pos_y = layer.x / 100 * scene_w, layer.y / 100 * scene_h
    for path, sigma, alpha in raster.backdrops:
        canvas.save()
        _push_transform(
            canvas, transform, pos_x, pos_y,
            round(layer.width / 100 * scene_w), round(layer.height / 100 * scene_h),
            css=_css_order(layer),
        )
        canvas.translate(pos_x - raster.anchor_x / raster.scale, pos_y - raster.anchor_y / raster.scale)
        canvas.scale(1 / raster.scale, 1 / raster.scale)
        canvas.clipPath(path, True)
        blur = skia.ImageFilters.Blur(sigma, sigma, skia.TileMode.kMirror)
        paint = skia.Paint(Alphaf=max(0.0, min(1.0, alpha * transform.opacity)))
        canvas.saveLayer(skia.Canvas.SaveLayerRec(None, paint, blur, 0))
        canvas.restore()
        canvas.restore()


def _place(
    canvas: skia.Canvas, layer: Layer, scene_w: float, scene_h: float, t: float
) -> None:
    """Place ONE leaf layer: rasterize (via the cache), then position.

    A group child is placed like any layer; only its clock differs (see
    `_draw_children`). The cache knows layer pixels, not their placement.
    """
    raster = rasterize_cached(layer, scene_w, scene_h, t)
    pos_x = layer.x / 100 * scene_w
    pos_y = layer.y / 100 * scene_h
    transform = transform_at(layer, t)
    if raster.backdrops:
        _blur_backdrops(canvas, layer, raster, transform, scene_w, scene_h)
    if effects.is_active(transform):
        _filtered(canvas, layer, transform, scene_w, scene_h,
                  lambda paint: _draw_raster(canvas, raster, pos_x, pos_y, paint),
                  skia.Rect.MakeXYWH(
                      pos_x - raster.anchor_x / raster.scale, pos_y - raster.anchor_y / raster.scale,
                      raster.image.width() / raster.scale, raster.image.height() / raster.scale,
                  ))
        return
    # Opacity, blend and colour key are not geometry: they go through the paint, not the matrix. No paint
    # when the layer is opaque and neutral, keeping the original path unchanged.
    paint = _layer_paint(layer, transform.opacity)
    if _is_identity(transform) and raster.scale == 1.0:
        # The image overflows the box when an effect spreads outward: step back by the offset the rasterizer
        # introduced, or the layer would drift by its own margin.
        canvas.drawImage(
            raster.image,
            pos_x - raster.anchor_x,
            pos_y - raster.anchor_y,
            paint=paint,
        )
        return
    # `save`/`restore` is mandatory: the matrix is canvas state, not a draw argument. Without restoring,
    # all later layers inherit the rotation; it does not raise, it shifts.
    canvas.save()
    _push_transform(
        canvas, transform, pos_x, pos_y,
        # Same rounding as `rasterize`: the box actually drawn carries the anchor.
        round(layer.width / 100 * scene_w),
        round(layer.height / 100 * scene_h),
        css=_css_order(layer),
    )
    _draw_raster(canvas, raster, pos_x, pos_y, paint)
    canvas.restore()


def _draw_layer(
    canvas: skia.Canvas, layer: Layer, scene_w: float, scene_h: float,
    t: float, depth: int = 0,
) -> None:
    """Draw ONE layer: a LEAF (rasterized then placed) or a GROUP; nested groups come back through here."""
    if isinstance(layer.content, GroupContent):
        _draw_group(canvas, layer, scene_w, scene_h, t, depth)
    else:
        _place(canvas, layer, scene_w, scene_h, t)


def _draw_group(
    canvas: skia.Canvas, layer: Layer, scene_w: float, scene_h: float,
    t: float, depth: int,
) -> None:
    """Compose the group's CHILDREN, then attenuate the result as one.

    `saveLayer` redirects drawing offscreen and `restore()` recomposes it with the
    group paint, so children compose among themselves before attenuation. The group
    `Transform` is pushed BEFORE `saveLayer`: children rotate and scale around the
    GROUP pivot. Without transform or attenuation the group dissolves (no offscreen
    surface, frame pixel-identical to a lone layer).

    Raises:
        ValueError: nesting deeper than `MAX_GROUP_DEPTH`.
    """
    if depth > MAX_GROUP_DEPTH:
        raise ValueError(f"groups nested too deeply (> {MAX_GROUP_DEPTH})")
    transform = transform_at(layer, t)
    if effects.is_active(transform):
        def children(key: Optional[skia.Paint]) -> None:
            if key is not None:
                canvas.saveLayer(None, key)
            _draw_children(canvas, layer, scene_w, scene_h, t, depth)
            if key is not None:
                canvas.restore()

        _filtered(canvas, layer, transform, scene_w, scene_h, children)
        return
    if _is_identity(transform) and transform.opacity >= 1.0 and _is_neutral(layer):
        _draw_children(canvas, layer, scene_w, scene_h, t, depth)
        return
    canvas.save()
    _push_transform(
        canvas, transform, layer.x / 100 * scene_w, layer.y / 100 * scene_h,
        round(layer.width / 100 * scene_w), round(layer.height / 100 * scene_h),
    )
    # The GROUP's paint goes on `saveLayer`: `restore()` recomposes the offscreen surface with it, so a blend
    # or colour key on a group applies to the COMPOSITION of its children, not to each one.
    canvas.saveLayer(None, _layer_paint(layer, transform.opacity))
    _draw_children(canvas, layer, scene_w, scene_h, t, depth)
    canvas.restore()  # recompose the offscreen surface with the group paint
    canvas.restore()  # hand the next canvas state the group matrix back


def _draw_children(
    canvas: skia.Canvas, layer: Layer, scene_w: float, scene_h: float,
    t: float, depth: int,
) -> None:
    """Draw the group's ACTIVE children on the group's LOCAL clock.

    A child's `start`/`end` are RELATIVE to the group's `start` (like keyframe
    `time` to its layer), so moving the group shifts its whole schedule. The time
    is rebased once (`t - layer.start`) and composes through nested groups.
    """
    local = t - layer.start
    for child in active_layers(local, layer.content.children):
        _draw_layer(canvas, child, scene_w, scene_h, local, depth + 1)


def frame_count(scene: Scene) -> int:
    """Return the scene's frame count: `round(duration * fps)`, not ceiling.

    DURATION is authoritative: 2.49 s at 30 fps gives 75, not 75.7 rounded up.
    Ceiling would add a frame absent from the edit and the encoder would announce a
    longer duration. Separate from `frames` so the encoder and checks can use it
    without iterating.
    """
    return round(scene.duration * scene.fps)


def frames(scene: Scene) -> Iterator[skia.Image]:
    """Yield every frame of the scene, `render_frame` over time.

    Frame `k` shows the state at the START instant `t = k / fps` (a title set to 1.0 s
    appears at frame 30 at 30 fps), matching the half-open `[start, end)`. A GENERATOR:
    a 1080x1920 frame is 8.3 MB, so 30 s held would be 7.4 GB. The decoders of the scene's
    sources are closed on exit, including early exit, unless another walk still reads them.
    """
    # A context manager, not a call after the loop: a consumer that stops early (encoding error, `break`)
    # must also close the decoders, or an ffmpeg process outlives the render.
    with reading_sources(_sources(scene.layers)):
        for k in range(frame_count(scene)):
            yield render_frame(scene, k / scene.fps)


def _sources(layers: list, depth: int = 0) -> Iterator[str]:
    """Yield the paths the layers decode, groups included (as deep as they are drawn)."""
    for layer in layers:
        content = layer.content
        if isinstance(content, (VideoContent, ImageContent)):
            yield content.path
        elif isinstance(content, GroupContent) and depth <= MAX_GROUP_DEPTH:
            yield from _sources(content.children, depth + 1)

