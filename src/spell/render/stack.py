"""Pixels of a `StackedTitleContent`: CSS layout, stacking and painting, on Skia.

Three steps at each instant: place the lines and letters (`stack_layout`), build a
tree of elements (`_Node`), then measure it and paint it on a surface of its exact
size. Coordinates are pixels, the origin at the top left of the layer box.
"""

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, fields, is_dataclass
from functools import lru_cache
from typing import Callable, List, Optional

import numpy as np
import regex
import skia

from spell.render import effects, text_range
from spell.render.animation import apply_tracks
from spell.render.freeze import Hashed, freeze
from spell.render.rasterizer import _background_matrix, _unit_matrix
from spell.scene import Raster, Transform
from spell.scene import stack as model
from spell.text.fonts import base_font, font_for
from spell.text.model import Run
from spell.text.shape import shape

# ── values ──


def _rgba(color) -> tuple:
    """Return a colour as (r, g, b, a), r, g, b in 0..255 and a in 0..1."""
    if isinstance(color, str):
        digits = color.lstrip("#")
        if len(digits) in (3, 4):
            digits = "".join(c * 2 for c in digits)
        values = [int(digits[i:i + 2], 16) for i in range(0, len(digits), 2)]
        return (*values[:3], values[3] / 255 if len(values) == 4 else 1.0)
    return (*color[:3], color[3] if len(color) == 4 else 1.0)


def _argb(color, opacity: float = 1.0) -> int:
    r, g, b, a = _rgba(color)
    return skia.ColorSetARGB(round(max(0.0, min(1.0, a * opacity)) * 255), round(r), round(g), round(b))


def _length(value, reference: float, px: float) -> float:
    """Return a `Length` in pixels: em of `px` plus a fraction of `reference`."""
    if isinstance(value, model.Len):
        return value.em * px + value.pct * reference
    return value * px


def _layout_unit(value: float) -> float:
    """Return a layout length as Chromium keeps it: whole 64ths of a pixel, truncated."""
    return math.trunc(value * 64) / 64


def _polygon(points, rect: skia.Rect, px: float) -> skia.Path:
    return skia.Path.Polygon([
        skia.Point(rect.left() + _length(x, rect.width(), px), rect.top() + _length(y, rect.height(), px))
        for x, y in points
    ], True)


def _mix(a, b, t: float):
    """Return `a` moved towards `b` by `t`: colours premultiplied as CSS does, numbers linearly."""
    if a == b or t <= 0:
        return a
    colour = isinstance(a, str) or (isinstance(a, tuple) and len(a) in (3, 4) and isinstance(a[0], (int, float)))
    if colour:
        x, y = _rgba(a), _rgba(b)
        alpha = x[3] + (y[3] - x[3]) * t
        if alpha <= 0:
            return (0, 0, 0, 0.0)
        return (*((x[i] * x[3] * (1 - t) + y[i] * y[3] * t) / alpha for i in range(3)), alpha)
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return a + (b - a) * t
    if isinstance(a, (list, tuple)):
        return type(a)(_mix(x, y, t) for x, y in zip(a, b))
    if is_dataclass(a) and type(a) is type(b):
        return type(a)(**{f.name: _mix(getattr(a, f.name), getattr(b, f.name), t) for f in fields(a)})
    return a


# ── paints ──


def _positions(stops, extent: float, px: float) -> list[float]:
    """Return the stop positions as fractions of the gradient ray, filled in as CSS does."""
    at = [None if s.at is None else (_length(s.at, extent, px) / extent if extent else 0.0) for s in stops]
    if at[0] is None:
        at[0] = 0.0
    if at[-1] is None:
        at[-1] = 1.0
    last, i = at[0], 0
    while i < len(at):
        if at[i] is None:
            j = next(k for k in range(i, len(at)) if at[k] is not None)
            end = max(at[j], last)
            for n, k in enumerate(range(i, j), 1):
                at[k] = last + (end - last) * n / (j - i + 1)
            i = j
        last = at[i] = max(at[i], last)
        i += 1
    return at


def _span(stops, extent: float, px: float, repeat: bool):
    """Return `(first, last, colours, positions)`, positions renormalised on the span Skia covers."""
    at = _positions(stops, extent, px)
    colors = [_argb(s.color) for s in stops]
    first, last = at[0], at[-1]
    if not repeat:
        first, last = min(first, 0.0), max(last, 1.0)
        if at[0] > first:
            at, colors = [first, *at], [colors[0], *colors]
        if at[-1] < last:
            at, colors = [*at, last], [*colors, colors[-1]]
    last = max(last, first + 1e-4)
    return first, last, colors, [min(1.0, max(0.0, (p - first) / (last - first))) for p in at]


# CSS interpolates gradient colours premultiplied.
_PREMUL = skia.GradientShader.Flags.kInterpolateColorsInPremul_Flag


def _gradient(paint, box: skia.Rect, px: float) -> skia.Shader:
    """Return the shader of a paint whose gradient box is `box`."""
    if not is_dataclass(paint):
        return skia.Shaders.Color(_argb(paint))
    w, h = box.width(), box.height()
    mode = skia.TileMode.kRepeat if paint.repeat else skia.TileMode.kClamp
    if isinstance(paint, model.LinearGradient):
        sin, cos = math.sin(math.radians(paint.angle)), math.cos(math.radians(paint.angle))
        length = abs(w * sin) + abs(h * cos)
        first, last, colors, positions = _span(paint.stops, length, px, paint.repeat)
        start = (box.centerX() - sin * length / 2, box.centerY() + cos * length / 2)
        points = [skia.Point(start[0] + sin * length * t, start[1] - cos * length * t) for t in (first, last)]
        return skia.GradientShader.MakeLinear(points, colors, positions, mode, _PREMUL)
    cx = box.left() + _length(paint.center[0], w, px)
    cy = box.top() + _length(paint.center[1], h, px)
    if isinstance(paint, model.ConicGradient):
        first, last, colors, positions = _span(paint.stops, 1.0, 0.0, paint.repeat)
        # CSS starts at the top, Skia on the right.
        matrix = skia.Matrix.RotateDeg(paint.angle - 90, skia.Point(cx, cy))
        return skia.GradientShader.MakeSweep(
            cx, cy, colors, positions, mode, first * 360, last * 360, _PREMUL, matrix,
        )
    far_x, far_y = max(cx - box.left(), box.right() - cx), max(cy - box.top(), box.bottom() - cy)
    if paint.size is not None:
        rx = _length(paint.size[0], w, px)
        ry = rx if paint.circle else _length(paint.size[1], h, px)
    elif paint.circle:
        rx = ry = math.hypot(far_x, far_y)
    else:
        rx, ry = far_x * math.sqrt(2), far_y * math.sqrt(2)
    rx, ry = max(rx, 1e-3), max(ry, 1e-3)
    first, last, colors, positions = _span(paint.stops, rx, px, paint.repeat)
    matrix = skia.Matrix()
    matrix.setScale(1.0, ry / rx, cx, cy)
    centre = skia.Point(cx, cy)
    return skia.GradientShader.MakeTwoPointConical(
        centre, max(0.0, first) * rx, centre, last * rx, colors, positions, mode, _PREMUL, matrix,
    )


def _fill_shader(fill, area: skia.Rect, px: float, overflows: bool, snap: bool = False) -> skia.Shader:
    """Return the shader of one background layer positioned on `area`.

    `overflows`: the painted region is larger than `area` (a border), so the tile must repeat there.
    """
    image = fill if isinstance(fill, model.ImageFill) else model.ImageFill(fill)
    if image.size is None and not (overflows and is_dataclass(image.paint)):
        return _gradient(image.paint, area, px)
    size = image.size or (None, None)
    tw = area.width() if size[0] is None else _length(size[0], area.width(), px)
    th = area.height() if size[1] is None else _length(size[1], area.height(), px)
    if tw <= 0 or th <= 0:
        return skia.Shaders.Empty()
    x, y = image.position
    x = area.left() + (x.pct * (area.width() - tw) + x.em * px if isinstance(x, model.Len) else x * px)
    y = area.top() + (y.pct * (area.height() - th) + y.em * px if isinstance(y, model.Len) else y * px)
    if snap:
        x, y = math.floor(x), math.floor(y)
    tile = skia.Rect.MakeWH(tw, th)
    recorder = skia.PictureRecorder()
    recorder.beginRecording(tile).drawRect(tile, skia.Paint(Shader=_gradient(image.paint, tile, px)))
    modes = [skia.TileMode.kRepeat if r else skia.TileMode.kDecal for r in (image.repeat_x, image.repeat_y)]
    return recorder.finishRecordingAsPicture().makeShader(
        *modes, skia.FilterMode.kLinear, skia.Matrix.Translate(x, y), tile,
    )


# ── filters and transforms ──


def _filter_chain(filters, px: float, source=None):
    """Return the CSS filter list as one Skia image filter, reusing the `Transform` filters."""
    chain = source
    for item in filters:
        if isinstance(item, model.Blur):
            values = Transform(blur=_length(item.sigma, 0, px))
        elif isinstance(item, model.DropShadow):
            r, g, b, a = _rgba(item.color)
            values = Transform(
                # Chromium moves a drop shadow by whole pixels.
                shadow_x=math.floor(_length(item.x, 0, px)), shadow_y=math.floor(_length(item.y, 0, px)),
                shadow_blur=_length(item.sigma, 0, px), shadow_opacity=a,
                shadow_color=f"#{round(r):02x}{round(g):02x}{round(b):02x}",
            )
        elif isinstance(item, model.HueRotate):
            values = Transform(hue_rotate=item.degrees)
        elif isinstance(item, model.Saturate):
            values = Transform(saturate=item.amount)
        else:
            values = Transform(brightness=item.amount)
        chain = effects.filter_of(values, chain)
    return chain


def _css_matrix(ops, box: skia.Rect, px: float) -> Optional[skia.Matrix]:
    """Return the matrix of a CSS `transform` list about the centre of `box`, or None when empty."""
    if not ops:
        return None

    def shift(x, y):
        m = np.eye(4)
        m[0, 3], m[1, 3] = x, y
        return m

    total = shift(box.centerX(), box.centerY())
    for op in ops:
        m = np.eye(4)
        if isinstance(op, model.Translate):
            m = shift(_length(op.x, box.width(), px), _length(op.y, box.height(), px))
        elif isinstance(op, model.Scale):
            m[0, 0], m[1, 1] = op.x, op.y
        elif isinstance(op, model.Skew):
            m[0, 1], m[1, 0] = math.tan(math.radians(op.x_degrees)), math.tan(math.radians(op.y_degrees))
        elif isinstance(op, model.Perspective):
            distance = _length(op.distance, 0, px)
            m[3, 2] = -1.0 / distance if distance else 0.0
        else:
            c, s = math.cos(math.radians(op.degrees)), math.sin(math.radians(op.degrees))
            i, j = {model.Rotate: (0, 1), model.RotateX: (1, 2), model.RotateY: (2, 0)}[type(op)]
            m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
        total = total @ m
    total = total @ shift(-box.centerX(), -box.centerY())
    matrix = skia.Matrix()
    # A flat box sits at z = 0: the third row and column play no part.
    matrix.setAll(*(float(total[i, j]) for i in (0, 1, 3) for j in (0, 1, 3)))
    return matrix


# ── layout ──


@dataclass
class Letter:
    """A character's `inline-block` margin box; `index` is its position in the lines joined by newlines."""
    text: str
    index: int
    last_word: bool
    box: skia.Rect
    advance: float
    # `(baseline on a whole pixel, baseline free)`; the second one is for pictures that are resampled.
    blobs: Optional[tuple]
    ink: skia.Rect


@dataclass
class LineBox:
    """A placed line: its box (padding included), its font size and its letters."""
    px: float
    box: skia.Rect
    baseline: float
    # From the top of a letter's face box to the baseline, before padding.
    rise: float
    letters: List[Letter] = field(default_factory=list)


def _pixels(insets: model.Insets, px: float) -> model.Insets:
    """Return em insets as layout pixels."""
    return model.Insets(*(_layout_unit(v * px) for v in (insets.top, insets.right, insets.bottom, insets.left)))


@lru_cache(maxsize=8192)
def _shaped(font_id: str, px: float, grapheme: str, spacing: float):
    """Return `(advance, blobs, ink)` of one grapheme shaped alone, at pen position 0."""
    run = shape(Run(font_for(ord(grapheme[0]), font_id, px), grapheme, letter_spacing=spacing))
    if grapheme.isspace() or not run.glyphs:
        return run.width, None, skia.Rect.MakeEmpty()
    # Chromium's glyph settings under `text-rendering: geometricPrecision`: nothing hinted.
    font = skia.Font(run.font.skia.getTypeface(), px)
    font.setHinting(skia.FontHinting.kNone)
    font.setSubpixel(True)
    positions = [skia.Point(x, y) for x, y in zip(run.positions, run.offsets_y)]
    ink = skia.Rect.MakeEmpty()
    for bounds, at in zip(font.getBounds(run.glyphs), positions):
        ink.join(bounds.makeOffset(at.x(), at.y()))
    blobs = []
    # Snapped to the pixel as Chromium draws it; free for a picture painted larger than it is shown.
    for snap in (True, False):
        font.setBaselineSnap(snap)
        builder = skia.TextBlobBuilder()
        builder.allocRunPos(font, run.glyphs, positions)
        blobs.append(builder.make())
    return run.width, tuple(blobs), ink


def stack_layout(content: model.StackedTitleContent, box_w: float, box_h: float, scene_h: float) -> List[LineBox]:
    """Place the lines, centred in a `box_w x box_h` box; all pixels."""
    title_px = content.font_size / 100 * scene_h
    lines, offset = [], 0
    for line in content.lines:
        px = title_px * line.size
        metrics = base_font(line.font_id, px).skia.getMetrics()
        ascent, descent = _snap(-metrics.fAscent), _snap(metrics.fDescent)
        # Blink, with subpixel positioning: a descent rounded down takes one pixel from the ascent.
        if descent < metrics.fDescent and ascent >= 1:
            ascent, descent = ascent - 1, descent + 1
        leading = _layout_unit(line.line_height * px)
        # Chromium splits the leading in whole pixels above the baseline.
        rise = ascent + math.floor((leading - ascent - descent) / 2)
        pad, lp, lm = (_pixels(i, px) for i in (line.padding, line.letter_padding, line.letter_margin))
        over, under = lm.top + lp.top, lm.bottom + lp.bottom
        above, below = rise, leading - rise
        words = line.text.split(" ")
        if any(words):
            above, below = max(above, rise + over), max(below, leading - rise + under)
        x, letters, index = pad.left, [], offset
        for w, word in enumerate(words):
            if w:
                x += _shaped(line.font_id, px, " ", line.letter_spacing)[0]
                index += 1
            for grapheme in regex.findall(r"\X", word):
                advance, blobs, ink = _shaped(line.font_id, px, grapheme, line.letter_spacing)
                width = advance + lm.left + lp.left + lp.right + lm.right
                box = skia.Rect.MakeXYWH(x, 0, width, leading + over + under)
                letters.append(Letter(grapheme, index, w == len(words) - 1, box, advance, blobs, ink))
                x += width
                index += len(grapheme)
        width = x + pad.right
        height = pad.top + pad.bottom + above + below
        lines.append(LineBox(px, skia.Rect.MakeWH(width, height), pad.top + above, rise, letters))
        offset += len(line.text) + 1

    widest = max((line.box.width() for line in lines), default=0.0)
    margins = [_layout_unit(spec.margin_top * line.px) for line, spec in zip(lines, content.lines)]
    y = _layout_unit((box_h - sum(line.box.height() for line in lines) - sum(margins)) / 2)
    for line, spec, margin in zip(lines, content.lines, margins):
        y += margin
        dx = (box_w - widest) / 2 + (widest - line.box.width()) / 2
        line.box.offset(dx, y)
        line.baseline += y
        over = _pixels(spec.letter_margin, line.px).top + _pixels(spec.letter_padding, line.px).top
        for letter in line.letters:
            letter.box.offset(dx, line.baseline - line.rise - over)
        y += line.box.height()
    return lines


# ── element tree ──


@dataclass
class _Node:
    """One element: painted by `draw` then `children`, filtered, faded, clipped, then moved by `matrix`."""
    draw: Optional[Callable] = None
    rect: skia.Rect = field(default_factory=skia.Rect.MakeEmpty)
    children: list = field(default_factory=list)
    matrix: Optional[skia.Matrix] = None
    image_filter: Optional[skia.ImageFilter] = None
    clips: list = field(default_factory=list)
    alpha: float = 1.0
    masks: list = field(default_factory=list)
    # (path, sigma) of the backdrop the compositor must blur under this element.
    backdrop: Optional[tuple] = None
    z: int = 0

    def measure(self) -> skia.Rect:
        """Return the bounds in the parent's coordinates, keeping the local ones for `paint`."""
        local = skia.Rect(self.rect.left(), self.rect.top(), self.rect.right(), self.rect.bottom())
        for child in self.children:
            local.join(child.measure())
        self.local = local
        out = skia.Rect(local.left(), local.top(), local.right(), local.bottom())
        if self.image_filter is not None and not out.isEmpty():
            out = self.image_filter.computeFastBounds(out)
        for clip in self.clips:
            if not out.intersect(clip.getBounds()):
                out = skia.Rect.MakeEmpty()
        if self.matrix is not None and not out.isEmpty():
            out = self.matrix.mapRect(out)
        return out

    def paint(self, canvas: skia.Canvas, backdrops: list, alpha: float = 1.0) -> None:
        if self.alpha <= 0:
            return
        count = canvas.save()
        if self.matrix is not None:
            canvas.concat(self.matrix)
        alpha *= self.alpha
        if self.backdrop is not None:
            path, sigma = self.backdrop
            placed = skia.Path(path)
            placed.transform(canvas.getTotalMatrix())
            backdrops.append((placed, sigma, alpha))
        with effects.element(canvas, self.image_filter, self.clips, self.alpha, self.local):
            if self.masks:
                canvas.saveLayer(self.local, None)
            if self.draw is not None:
                self.draw(canvas)
            for child in self.children:
                child.paint(canvas, backdrops, alpha)
            if self.masks:
                for mask in self.masks:
                    # The whole layer: a rectangle would miss the antialiased rim of a turned box.
                    canvas.drawPaint(skia.Paint(Shader=mask, BlendMode=skia.BlendMode.kDstIn))
                canvas.restore()
        canvas.restoreToCount(count)


def _stacked(items: list) -> list:
    """Return the items of a stacking context in paint order: by `z`, then document order."""
    return sorted(items, key=lambda node: node.z)


# ── glyph layers ──


def _glyph_node(layer: model.GlyphLayer, line: model.TitleLine, box: LineBox, letter: Letter) -> _Node:
    px = box.px
    if layer.padding is None:
        pad, margin = _pixels(line.letter_padding, px), _pixels(line.letter_margin, px)
        left, top = letter.box.left() + margin.left, letter.box.top() + margin.top
    else:
        pad = _pixels(layer.padding, px)
        left, top = letter.box.left(), letter.box.top()
    left, top = left + layer.offset[0] * px, top + layer.offset[1] * px
    leading = _layout_unit(line.line_height * px)
    rect = skia.Rect.MakeXYWH(
        left, top, letter.advance + pad.left + pad.right, leading + pad.top + pad.bottom,
    )
    # Chromium draws the baseline on a whole pixel.
    x, y = left + pad.left, _snap(top + pad.top + box.rise)
    outline, blobs = layer.outline, letter.blobs
    width = _length(outline.width, 0, px) if outline else 0.0
    ink = letter.ink.makeOffset(x, y)
    # A miter join reaches twice the stroke width at most.
    ink = skia.Rect.MakeLTRB(
        ink.left() - width * 2 - 1, ink.top() - width * 2 - 1, ink.right() + width * 2 + 1,
        ink.bottom() + width * 2 + 1,
    )
    bounds = skia.Rect(ink.left(), ink.top(), ink.right(), ink.bottom())
    # `(paint, dx, dy)` in paint order. As Chromium, a shadow is the FILLED glyph's, without the outline.
    passes = []
    for shadow in layer.shadows:
        dx, dy = _length(shadow.x, 0, px), _length(shadow.y, 0, px)
        sigma = _length(shadow.blur, 0, px) / 2
        paint = skia.Paint(AntiAlias=True, Color=_argb(shadow.color))
        if sigma > 0:
            paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, sigma))
        passes.append((paint, dx, dy))
        reach = 3 * sigma + 1
        bounds.join(skia.Rect.MakeLTRB(
            ink.left() + dx - reach, ink.top() + dy - reach, ink.right() + dx + reach, ink.bottom() + dy + reach,
        ))
    if layer.fills:
        # Chromium resolves a background on the box snapped to whole pixels.
        area = _snapped(rect)
        shader = None
        for fill in layer.fills:
            over = _fill_shader(fill, area, px, True)
            shader = over if shader is None else skia.Shaders.Blend(skia.BlendMode.kSrcOver, shader, over)
        passes.append((skia.Paint(AntiAlias=True, Shader=shader), 0.0, 0.0))
    if outline and width > 0:
        stroke = skia.Paint(
            AntiAlias=True, Color=_argb(outline.color), Style=skia.Paint.kStroke_Style, StrokeWidth=width,
        )
        if outline.round_join:
            stroke.setStrokeJoin(skia.Paint.kRound_Join)
        passes.insert(0 if outline.under_fill else len(passes), (stroke, 0.0, 0.0))

    def draw(canvas: skia.Canvas) -> None:
        for paint, dx, dy in passes:
            canvas.drawTextBlob(blobs[getattr(_painting, "free_baseline", 0)], x + dx, y + dy, paint)

    return _Node(
        draw=draw, rect=bounds, z=layer.z, alpha=layer.opacity,
        matrix=_css_matrix(layer.transform, rect, px),
        image_filter=_filter_chain(layer.filters, px),
        clips=[_polygon(layer.clip, rect, px)] if layer.clip else [],
    )


# ── boxes ──


def _rect_of(spec: model.BoxLayer, within: skia.Rect, px: float) -> skia.Rect:
    """Return the border box: CSS absolute positioning inside `within`."""

    def axis(start, end, size, origin, extent):
        low = None if start is None else _length(start, extent, px)
        high = None if end is None else _length(end, extent, px)
        if size is None:
            low, high = low or 0.0, high or 0.0
            return origin + low, max(0.0, extent - low - high)
        length = _length(size, extent, px)
        if low is None:
            low = extent - (high or 0.0) - length
        return origin + low, length

    x, w = axis(spec.left, spec.right, spec.width, within.left(), within.width())
    y, h = axis(spec.top, spec.bottom, spec.height, within.top(), within.height())
    # Chromium paints a box on whole pixels.
    return _snapped(skia.Rect.MakeXYWH(x, y, w, h))


def _snap(value: float) -> int:
    return math.floor(value + 0.5)


def _snapped(rect: skia.Rect) -> skia.Rect:
    return skia.Rect.MakeLTRB(_snap(rect.left()), _snap(rect.top()), _snap(rect.right()), _snap(rect.bottom()))


def _border_width(width: float) -> float:
    """Return a border width as Chromium paints it: whole pixels, never thinner than one."""
    return 0.0 if width <= 0 else max(1, math.floor(width))


def _rrect(rect: skia.Rect, radii: list) -> skia.RRect:
    """Return the rounded rect of `radii` [(rx, ry)] x 4, scaled down together when they overlap, as CSS."""
    out = skia.RRect()
    out.setRectRadii(rect, [skia.Point(x, y) for x, y in radii])
    return out


def _inset_rrect(outer: skia.RRect, top: float, right: float, bottom: float, left: float) -> skia.RRect:
    """Return the rounded rect inside `outer` by the four widths (negative grows it)."""
    r = outer.rect()
    rect = skia.Rect.MakeLTRB(r.left() + left, r.top() + top, r.right() - right, r.bottom() - bottom)
    if rect.width() < 0 or rect.height() < 0:
        rect = skia.Rect.MakeXYWH(rect.left(), rect.top(), max(0.0, rect.width()), max(0.0, rect.height()))
    corners = (
        (skia.RRect.kUpperLeft_Corner, left, top), (skia.RRect.kUpperRight_Corner, right, top),
        (skia.RRect.kLowerRight_Corner, right, bottom), (skia.RRect.kLowerLeft_Corner, left, bottom),
    )
    radii = []
    for corner, dx, dy in corners:
        radius = outer.radii(corner)
        radii.append((_shrunk(radius.x(), dx), _shrunk(radius.y(), dy)))
    return _rrect(rect, radii)


def _shrunk(radius: float, by: float) -> float:
    """Return a corner radius moved inward by `by`; outward, CSS damps radii smaller than the growth."""
    if radius <= 0:
        return 0.0
    if by >= 0:
        return max(0.0, radius - by)
    grow = -by
    ratio = radius / grow
    return radius + grow * (1 + (ratio - 1) ** 3 if ratio < 1 else 1.0)


def _box_shadow(shadow: model.BoxShadow, border: skia.RRect, padding: skia.RRect, px: float):
    """Return `(draw, bounds)` of one box shadow."""
    dx, dy = _length(shadow.x, 0, px), _length(shadow.y, 0, px)
    sigma = _length(shadow.blur, 0, px) / 2
    spread = _length(shadow.spread, 0, px)
    paint = skia.Paint(AntiAlias=True, Color=_argb(shadow.color))
    if sigma > 0:
        paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, sigma))
    if not shadow.inset:
        shape_ = _inset_rrect(border, -spread, -spread, -spread, -spread)
        shape_.offset(dx, dy)
        bounds = skia.Rect.MakeLTRB(
            shape_.rect().left() - 3 * sigma, shape_.rect().top() - 3 * sigma,
            shape_.rect().right() + 3 * sigma, shape_.rect().bottom() + 3 * sigma,
        )

        def draw(canvas):
            canvas.save()
            canvas.clipRRect(border, skia.ClipOp.kDifference, True)
            canvas.drawRRect(shape_, paint)
            canvas.restore()

        return draw, bounds
    hole = _inset_rrect(padding, spread, spread, spread, spread)
    hole.offset(dx, dy)
    reach = 3 * sigma + abs(dx) + abs(dy) + abs(spread) + 1
    around = skia.Path()
    around.addRect(padding.rect().makeOutset(reach, reach))
    around.addRRect(hole)
    around.setFillType(skia.PathFillType.kEvenOdd)

    def draw(canvas):
        canvas.save()
        canvas.clipRRect(padding, True)
        canvas.drawPath(around, paint)
        canvas.restore()

    return draw, padding.rect()


def _borders(spec: model.BoxLayer, border: skia.RRect, padding: skia.RRect, sides: list, widths: list):
    """Return the draws of the borders: the ring between the two rounded rects, mitred between sides."""
    outer, inner = border.rect(), padding.rect()
    o = [(outer.left(), outer.top()), (outer.right(), outer.top()),
         (outer.right(), outer.bottom()), (outer.left(), outer.bottom())]
    i = [(inner.left(), inner.top()), (inner.right(), inner.top()),
         (inner.right(), inner.bottom()), (inner.left(), inner.bottom())]
    same = all(side == sides[0] for side in sides)
    draws = []
    for n, side in enumerate(sides[:1] if same else sides):
        if side is None or widths[n] <= 0:
            continue
        paint = skia.Paint(AntiAlias=True, Color=_argb(side.color))
        mitre = None
        if not same:
            corners = [o[n], o[(n + 1) % 4], i[(n + 1) % 4], i[n]]
            mitre = skia.Path.Polygon([skia.Point(*p) for p in corners], True)
        if side.dashed:
            draws.append(_dashes(border, widths[n], paint, mitre))
            continue

        def draw(canvas, paint=paint, mitre=mitre):
            canvas.save()
            if mitre is not None:
                canvas.clipPath(mitre, False)
            canvas.drawDRRect(border, padding, paint)
            canvas.restore()

        draws.append(draw)
    return draws


def _dashes(border: skia.RRect, width: float, paint: skia.Paint, mitre):
    """Return the draw of a dashed side: Chromium's dash and gap, the gap adjusted to close the path."""
    half = width / 2
    middle = _inset_rrect(border, half, half, half, half)
    path = skia.Path()
    path.addRRect(middle, skia.PathDirection.kCW, 0)
    length = skia.PathMeasure(path, False).getLength()
    dash = width * (2 if width >= 3 else 3)
    gap = width * (1 if width >= 3 else 2)
    count = max(1, round(length / (dash + gap)))
    paint.setStyle(skia.Paint.kStroke_Style)
    paint.setStrokeWidth(width)
    paint.setPathEffect(skia.DashPathEffect.Make([dash, max(0.0, length / count - dash)], 0))

    def draw(canvas):
        canvas.save()
        if mitre is not None:
            canvas.clipPath(mitre, False)
        canvas.drawPath(path, paint)
        canvas.restore()

    return draw


def _box_node(spec: model.BoxLayer, within: skia.Rect, px: float, elapsed: float) -> _Node:
    rect = _rect_of(spec, within, px)
    w, h = rect.width(), rect.height()
    radius = spec.radius if isinstance(spec.radius, (tuple, list)) else (spec.radius,) * 4
    border = _rrect(rect, [(_length(r, w, px), _length(r, h, px)) for r in radius])
    sides = list(spec.border) if isinstance(spec.border, (tuple, list)) else [spec.border] * 4
    widths = [0.0 if side is None else _border_width(_length(side.width, 0, px)) for side in sides]
    padding = _inset_rrect(border, *widths)

    draws, bounds = [], skia.Rect(rect.left(), rect.top(), rect.right(), rect.bottom())
    shadows = [(s, _box_shadow(s, border, padding, px)) for s in spec.shadows]
    for shadow, (draw, area) in shadows:
        if not shadow.inset:
            draws.append(draw)
            bounds.join(area)
    if spec.fills and w > 0 and h > 0:
        paints = [
            skia.Paint(AntiAlias=True, Shader=_fill_shader(f, padding.rect(), px, any(widths), snap=True))
            for f in spec.fills
        ]

        def fill(canvas):
            for paint in paints:
                canvas.drawRRect(border, paint)

        draws.append(fill)
    draws += [draw for shadow, (draw, _) in shadows if shadow.inset]
    draws += _borders(spec, border, padding, sides, widths)

    def draw_all(canvas):
        for draw in draws:
            draw(canvas)

    sigma = _length(spec.backdrop_blur, 0, px)
    clips = [_polygon(spec.clip, rect, px)] if spec.clip else []
    backdrop = None
    if sigma > 0:
        area = skia.Path()
        area.addRRect(border)
        for clip in clips:
            area = skia.Op(area, clip, skia.PathOp.kIntersect_PathOp)
        backdrop = (area, sigma)
    children = [_box_node(child, padding.rect(), px, elapsed) for child in spec.children]
    node = _Node(
        draw=draw_all, rect=bounds, children=_stacked(children), alpha=spec.opacity, z=spec.z, clips=clips,
        matrix=_css_matrix(spec.transform, rect, px), image_filter=_filter_chain(spec.filters, px),
        masks=[_gradient(mask, rect, px) for mask in spec.mask], backdrop=backdrop,
    )
    if spec.animation is None:
        return node
    moved = apply_tracks(Transform(), spec.animation, elapsed)
    return _Node(
        children=[node], z=spec.z, alpha=max(0.0, moved.opacity), matrix=_background_matrix(moved, rect, css=True),
        image_filter=effects.filter_of(moved), clips=effects.clips_of(moved, rect),
    )


# ── animated units ──

_LEVELS = {"line": "line", "word": "word", "char": "letter", "char_no_space": "letter"}
# Tracks that neither move nor composite a unit: they make no element of it.
_PAINT_TRACKS = {"color_mix", "box_opacity", "anchor_x", "anchor_y"}


@dataclass
class _Unit:
    span: tuple
    transform: Transform
    # The anchor tracks its animator sets.
    anchored: tuple = ()


def _units(content: model.StackedTitleContent, elapsed: float) -> list:
    """Return `(level, is_element, units)` for each animator."""
    text = "\n".join(line.text for line in content.lines)
    out = []
    for animator in content.animators:
        units = []
        anchored = tuple(name for name in ("anchor_x", "anchor_y") if animator.tracks.get(name))
        for i, (span, weight) in enumerate(text_range.unit_weights(text, animator, elapsed)):
            values = text_range.animated_values(animator, elapsed - i * animator.stagger)
            transform = text_range.unit_transform(values, weight)
            if animator.shadow_color is not None:
                transform.shadow_color = animator.shadow_color
            units.append(_Unit(span, transform, anchored))
        element = any(track and name not in _PAINT_TRACKS for name, track in animator.tracks.items())
        out.append((_LEVELS[animator.selector.unit], element, units))
    return out


def _unit_at(units: list, index: int) -> Optional[_Unit]:
    return next((u for u in units if u.span[0] <= index < u.span[1]), None)


def _animated(
    items: list, assigns: list, level: str, index: int, box: skia.Rect, line: model.TitleLine, px: float,
) -> list:
    """Return `items` wrapped as the unit of `level` holding character `index` is animated.

    An animated unit is an element of its own: its negative `z` layers stay inside it. The box of
    `box_opacity` goes under the unit's first letter; its overhang and radius change neither the pivot
    nor the clips of the unit.
    """
    parts, element = [], False
    for kind, is_element, units in assigns:
        unit = _unit_at(units, index) if kind == level else None
        if unit is not None:
            parts.append(unit)
            element = element or is_element
    backing = max((unit.transform.box_opacity for unit in parts), default=0.0)
    if backing > 0 and line.unit_box_color is not None:
        paint = skia.Paint(AntiAlias=True, Color=_argb(line.unit_box_color, min(1.0, backing)))
        painted = box.makeOutset(line.unit_box_overhang * px, 0)
        # Skia bounds the radius as CSS does, to half the shorter side; at 0 it draws the plain rectangle.
        radius = line.unit_box_radius * px
        items = [_Node(draw=lambda canvas: canvas.drawRoundRect(painted, radius, radius, paint), rect=painted), *items]
    if not element:
        return items
    transforms = [unit.transform for unit in parts]
    if len(parts) == 1:
        transform, clips = transforms[0], effects.clips_of(transforms[0], box)
    else:
        transform = text_range.compose([(unit.transform, unit.anchored) for unit in parts])
        clips = effects.smallest_clip(transforms, box)
    pivot = (box.left() + transform.anchor_x * box.width(), box.top() + transform.anchor_y * box.height())
    return [_Node(
        children=_stacked(items), matrix=_unit_matrix(transform, pivot, css=True), image_filter=effects.filter_of(transform),
        clips=clips, alpha=max(0.0, transform.opacity),
    )]


def _xywh(rect: skia.Rect) -> tuple:
    return rect.x(), rect.y(), rect.width(), rect.height()


def _color_mix(assigns: list, index: int) -> float:
    found = (_unit_at(units, index) for _, _, units in assigns)
    return min(1.0, max((u.transform.color_mix for u in found if u is not None), default=0.0))


def _all_boxes(boxes):
    for box in boxes:
        yield box
        yield from _all_boxes(box.children)


def animated_state(content: model.StackedTitleContent, elapsed: float) -> tuple:
    """Return everything the clock changes in the title's pixels: unit and box transforms at `elapsed`."""
    boxes = [
        apply_tracks(Transform(), box.animation, elapsed)
        for line in content.lines for box in _all_boxes(line.boxes) if box.animation
    ]
    return _units(content, elapsed), boxes


# ── title ──


# ── letter pictures ──
# A letter carried by animated units usually only moves, turns, grows or fades: its layers are painted
# once per state and the picture is placed, instead of 25 passes of glyphs at every frame.

# Memory the pictures may hold; 0 paints every letter as vectors.
SPRITE_BYTES = 64 * 1024 * 1024
# Density steps of a picture per pixel: a growing letter is painted again at each, never enlarged.
_DENSITY_STEP = 0.25
_MAX_DENSITY = 8.0
_MAX_PLACES = 4096


class _Sprites:
    """LRU of letter pictures, bounded in bytes by `SPRITE_BYTES`."""

    def __init__(self) -> None:
        self.entries: OrderedDict = OrderedDict()
        self.nbytes = 0
        # Where the pictures of a letter lie, `{z: rect}`: known without building its layers again.
        self.places: dict = {}
        # Pictures painted since the last `clear`.
        self.painted = 0
        # Renders in other threads share the pictures; never held while one is painted.
        self._lock = threading.Lock()

    def get(self, key: tuple) -> Optional[skia.Image]:
        with self._lock:
            image = self.entries.get(key)
            if image is not None:
                self.entries.move_to_end(key)
            return image

    def put(self, key: tuple, image: skia.Image) -> None:
        with self._lock:
            # Two threads that both missed put the same key: it is counted once.
            previous = self.entries.pop(key, None)
            if previous is not None:
                self.nbytes -= previous.width() * previous.height() * 4
            self.entries[key] = image
            self.nbytes += image.width() * image.height() * 4
            self.painted += 1
            while self.nbytes > SPRITE_BYTES:
                _, old = self.entries.popitem(last=False)
                self.nbytes -= old.width() * old.height() * 4

    def clear(self) -> None:
        with self._lock:
            self.entries.clear()
            self.places.clear()
            self.nbytes = self.painted = 0


_SPRITES = _Sprites()
# `free_baseline` is 1 while THIS thread paints a picture that will be resampled: a baseline snapped in
# its pixels would be off by up to half of one once placed.
_painting = threading.local()


def sprites() -> _Sprites:
    return _SPRITES


def _density(matrix: skia.Matrix, rect: skia.Rect) -> float:
    """Return the pixels of picture per local unit that `matrix` needs over `rect`, rounded up to a step."""
    corners = matrix.mapPoints([
        skia.Point(rect.left(), rect.top()), skia.Point(rect.right(), rect.top()),
        skia.Point(rect.right(), rect.bottom()), skia.Point(rect.left(), rect.bottom()),
    ])
    lengths = (rect.width(), rect.height()) * 2
    stretch = max(
        math.hypot(b.x() - a.x(), b.y() - a.y()) / length
        for a, b, length in zip(corners, corners[1:] + corners[:1], lengths)
    )
    return min(_MAX_DENSITY, max(1, math.ceil(stretch / _DENSITY_STEP - 1e-3)) * _DENSITY_STEP)


def _letter_nodes(key: tuple, build: Callable) -> list:
    """Return one element per `z` of the letter `key`, drawing its layers through their picture.

    `build` returns the layers' nodes; it runs only when a picture or their place is unknown.
    """
    built: list = []

    def layers() -> list:
        if not built:
            built.extend(build())
        return built

    places = _SPRITES.places.get(key)
    if places is None:
        places = {}
        for node in layers():
            places.setdefault(node.z, skia.Rect.MakeEmpty()).join(node.measure())
        if len(_SPRITES.places) >= _MAX_PLACES:
            _SPRITES.places.clear()
        _SPRITES.places[key] = places
    return [_sprite_node(layers, places[z], z, (*key, z)) for z in sorted(places)]


def _sprite_node(layers: Callable, around: skia.Rect, z: int, key: tuple) -> _Node:
    """Return one element drawing the layers at `z`, which lie within `around`, through their picture."""
    if around.isEmpty():
        return _Node(z=z)
    bounds = skia.Rect.MakeLTRB(
        math.floor(around.left()) - 1, math.floor(around.top()) - 1,
        math.ceil(around.right()) + 1, math.ceil(around.bottom()) + 1,
    )

    def painted() -> list:
        nodes = [node for node in layers() if node.z == z]
        for node in nodes:
            node.measure()
        return nodes

    def draw(canvas: skia.Canvas) -> None:
        matrix = canvas.getTotalMatrix()
        density = _density(matrix, bounds)
        # Shown pixel for pixel, the picture is the vectors'; otherwise it is resampled.
        moved = not matrix.isTranslate()
        width, height = math.ceil(bounds.width() * density), math.ceil(bounds.height() * density)
        image = _SPRITES.get((*key, density, moved))
        if image is None:
            if width * height * 4 > SPRITE_BYTES:
                for node in painted():
                    node.paint(canvas, [])
                return
            surface = skia.Surface(width, height)
            inner = surface.getCanvas()
            inner.clear(skia.Color4f.kTransparent)
            inner.scale(density, density)
            inner.translate(-bounds.left(), -bounds.top())
            nodes = painted()
            _painting.free_baseline = int(moved)
            try:
                for node in nodes:
                    node.paint(inner, [])
            finally:
                _painting.free_baseline = 0
            image = surface.makeImageSnapshot()
            _SPRITES.put((*key, density, moved), image)
        target = skia.Rect.MakeXYWH(bounds.left(), bounds.top(), width / density, height / density)
        # Catmull-Rom passes through the pixels: an unmoved picture is exact, a moved one stays sharp.
        canvas.drawImageRect(image, target, skia.SamplingOptions(skia.CubicResampler.CatmullRom()),
                             skia.Paint(AntiAlias=True))

    return _Node(draw=draw, rect=bounds, z=z)


def _line_items(spec: model.TitleLine, line: LineBox, assigns: list, start: int, elapsed: float) -> list:
    """Return the elements a line adds to the title's stacking context."""
    px = line.px
    words, members, current = [], [], []
    # Without an animator the whole title is painted once: nothing to keep.
    line_key = Hashed(freeze(spec)) if assigns and SPRITE_BYTES else None
    for k, letter in enumerate(line.letters):
        layers = spec.layers
        alt = spec.alt_layers
        if letter.last_word and spec.last_word_layers is not None:
            layers, alt = spec.last_word_layers, spec.alt_last_word_layers
        mix = _color_mix(assigns, letter.index)
        if mix > 0 and alt is not None:
            layers = _mix(layers, alt, mix)
        items = []
        if letter.blobs is not None:
            def build(layers=layers, letter=letter):
                return [_glyph_node(layer, spec, line, letter) for layer in layers]

            if line_key is None:
                items = build()
            else:
                items = _letter_nodes((line_key, px, line.rise, k, *_xywh(letter.box), mix), build)
        current += _animated(items, assigns, "letter", letter.index, letter.box, spec, px)
        members.append(letter)
        following = line.letters[k + 1] if k + 1 < len(line.letters) else None
        if following is None or following.index != letter.index + len(letter.text):
            words.append((members, current))
            members, current = [], []
    text = []
    for members, items in words:
        box = skia.Rect(members[0].box.left(), members[0].box.top(), members[0].box.right(), members[0].box.bottom())
        for member in members:
            box.join(member.box)
        text += _animated(items, assigns, "word", members[0].index, box, spec, px)
    if spec.filters:
        text = [_Node(children=_stacked(text), image_filter=_filter_chain(spec.filters, px))]
    items = [_box_node(box, line.box, px, elapsed) for box in spec.boxes] + text
    # As CSS, the animated line is an element INSIDE the transformed one: its box and clip move with it.
    items = _animated(items, assigns, "line", start, line.box, spec, px)
    matrix = _css_matrix(spec.transform, line.box, px)
    return items if matrix is None else [_Node(children=_stacked(items), matrix=matrix)]


def title_tree(content: model.StackedTitleContent, box_w: float, box_h: float, scene_h: float, elapsed: float) -> _Node:
    """Return the title's element tree at `elapsed` seconds of the layer clock."""
    lines = stack_layout(content, box_w, box_h, scene_h)
    assigns = _units(content, elapsed)
    items, start = [], 0
    for spec, line in zip(content.lines, lines):
        items += _line_items(spec, line, assigns, start, elapsed)
        start += len(spec.text) + 1
    return _Node(children=_stacked(items))


def rasterize_stack(
    content: model.StackedTitleContent, box_w: int, box_h: int, scene_w: int, scene_h: int, elapsed: float,
) -> Raster:
    """Return the title on a surface of exactly what it paints at this instant."""
    root = title_tree(content, box_w, box_h, scene_h, elapsed)
    bounds = root.measure()
    # Nothing farther than one frame outside the box can show: it bounds a runaway surface.
    if bounds.isEmpty() or not bounds.intersect(skia.Rect.MakeLTRB(-scene_w, -scene_h, 2 * scene_w, 2 * scene_h)):
        bounds = skia.Rect.MakeWH(1, 1)
    left, top = math.floor(bounds.left()) - 1, math.floor(bounds.top()) - 1
    surface = skia.Surface(math.ceil(bounds.right()) + 1 - left, math.ceil(bounds.bottom()) + 1 - top)
    canvas = surface.getCanvas()
    canvas.clear(skia.Color4f.kTransparent)
    canvas.translate(-left, -top)
    backdrops: list = []
    root.paint(canvas, backdrops)
    return Raster(surface.makeImageSnapshot(), -left, -top, backdrops=tuple(backdrops))
