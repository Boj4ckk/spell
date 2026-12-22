"""Rasterizer: the pixels of ONE layer, on a transparent background.

Skia backend (Chrome's renderer): text is drawn by the same engine as the browser
preview, and rich fills (gradients), shadows and multiple strokes are native.

Placing the layer on the frame (`layer.x` / `layer.y`) is NOT here: that is the
compositor's job. This module returns an image the size of the layer's box.
"""

import itertools
import math
import re
from typing import Callable, Optional, Sequence

import skia

from spell.contracts import typography as title_contract
from spell.io.decoder import image_decoder, video_decoder
from spell.render import effects, text_range
from spell.render.animation import apply_tracks, read, reading
from spell.render.easing import ease_range
from spell.scene import (
    Animation,
    Glow,
    GradientFill,
    ImageContent,
    Keyframe,
    Layer,
    Raster,
    SolidContent,
    SolidFill,
    StackedTitleContent,
    Style,
    TextAnimator,
    TitleContent,
    Transform,
    VideoContent,
)
from spell.scene.anim import ELEMENT_PROPERTIES
from spell.scene.style import Background, Fill, Vertex
from spell.text.model import Run, TextLayout
from spell.text.place import block_ink
from spell.text.place import layout as text_layout

# Line spacing shared with the preview: the advance between baselines is `line-height * font-size`
# (the contract), not the font's natural height.
LINE_HEIGHT = title_contract.LINE_HEIGHT

# Vertical breathing room of auto-fit, as a fraction of font size: the preview's
# `TITLE_VERTICAL_MARGIN_FACTOR`. Duplicated on both sides, so it should move into `title_contract`.
VERTICAL_MARGIN_FACTOR = 0.25


# ── colours ──


def _rgb(color: str) -> tuple[int, int, int]:
    """Return `#RRGGBB` (or short `#RGB`) as `(r, g, b)` ints."""
    hex_digits = color.lstrip("#")
    if len(hex_digits) == 3:
        hex_digits = "".join(c * 2 for c in hex_digits)
    return (
        int(hex_digits[0:2], 16),
        int(hex_digits[2:4], 16),
        int(hex_digits[4:6], 16),
    )


def _argb(color: str, opacity: float = 1.0) -> int:
    """Return hex colour plus opacity in 0..1 as Skia's packed ARGB int."""
    r, g, b = _rgb(color)
    a = round(max(0.0, min(1.0, opacity)) * 255)
    return skia.ColorSetARGB(a, r, g, b)


# ── fills ──


def _angle_to_points(
    angle_deg: float, w: int, h: int
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the gradient axis crossing the box at `angle_deg` (CSS convention); `w`, `h` in pixels."""
    rad = math.radians(angle_deg)
    dx, dy = math.cos(rad), math.sin(rad)
    cx, cy = w / 2, h / 2
    half = (abs(dx) * w + abs(dy) * h) / 2  # half length of the crossing
    return (cx - dx * half, cy - dy * half), (cx + dx * half, cy + dy * half)


def _paint(fill: Fill, box_w: int, box_h: int, **extra) -> skia.Paint:
    """Return the paint for a fill.

    `fill` is the MATERIAL (solid, gradient); `extra` is the STYLE (stroke or fill,
    width, filters) and goes to `Paint` as is, so one function serves all four
    layers (background, shadows, strokes, fill). `box_w`, `box_h` are pixels.
    """
    paint = skia.Paint(AntiAlias=True, **extra)

    if isinstance(fill, SolidFill):
        paint.setColor(_argb(fill.color, fill.opacity))

    elif isinstance(fill, GradientFill):
        positions = [position for position, _ in fill.stops]
        colors = [_argb(color, fill.opacity) for _, color in fill.stops]
        # CSS `repeating-*-gradient` tiles the span of its stops, while Skia tiles [0, 1]: the
        # gradient axis is cut to that span and the stops renormalised on it.
        first, last = (positions[0], positions[-1]) if fill.repeat else (0.0, 1.0)
        if fill.repeat:
            positions = [(p - first) / (last - first) for p in positions]
        mode = skia.TileMode.kRepeat if fill.repeat else skia.TileMode.kClamp
        if fill.kind == "radial":
            centre = (box_w / 2, box_h / 2)
            radius = max(box_w, box_h) / 2
            paint.setShader(
                skia.GradientShader.MakeTwoPointConical(
                    start=centre, startRadius=radius * first,
                    end=centre, endRadius=radius * last,
                    colors=colors, positions=positions, mode=mode,
                )
            )
        elif fill.kind == "conic":
            paint.setShader(
                skia.GradientShader.MakeSweep(
                    cx=box_w / 2,
                    cy=box_h / 2,
                    colors=colors,
                    positions=positions,
                    mode=mode,
                    startAngle=fill.angle + first * 360,
                    endAngle=fill.angle + last * 360,
                )
            )
        else:
            p0, p1 = _angle_to_points(fill.angle, box_w, box_h)
            q0 = (p0[0] + (p1[0] - p0[0]) * first, p0[1] + (p1[1] - p0[1]) * first)
            q1 = (p0[0] + (p1[0] - p0[0]) * last, p0[1] + (p1[1] - p0[1]) * last)
            paint.setShader(
                skia.GradientShader.MakeLinear(
                    points=[q0, q1], colors=colors, positions=positions, mode=mode
                )
            )

    return paint


# ── effect pipeline ──
# A styled shape always paints in the same order; only the drawn shape changes (text, rounded box).
# The pipeline therefore takes a `draw(paint, dx, dy)` that draws the shape with the given paint and
# knows nothing but the layer order.


Draw = Callable[..., None]


Keep = Callable[[int], bool]


def _run_blob(x: float, y: float, run: Run, keep: Keep) -> Optional[skia.TextBlob]:
    """Return a blob of the run's glyphs kept by `keep`, or None if none.

    `drawString` is out: it would remap text through `cmap` and discard shaping, so
    already-shaped GLYPH IDS are pushed (`MakeFromPosText` is the same trap).
    `keep` filters on the SOURCE character index, so one word can be painted apart
    from its line (karaoke) without re-layout.
    """
    picked = [
        (glyph, (x + px, y + dy))
        for glyph, px, dy, cluster in zip(
            run.glyphs, run.positions, run.offsets_y, run.clusters
        )
        if keep(run.source + cluster)
    ]
    if not picked:
        return None
    builder = skia.TextBlobBuilder()
    builder.allocRunPos(run.font.skia, [g for g, _ in picked], [p for _, p in picked])
    return builder.make()


def _draw_lines(canvas: skia.Canvas, layout: TextLayout, keep: Keep) -> Draw:
    """Return a `Draw` for the text lines, one blob per run, built once and redrawn for each effect layer."""
    blobs = [
        blob
        for line in layout.lines
        for run in line.runs
        if (blob := _run_blob(line.x + run.dx, line.baseline, run, keep)) is not None
    ]

    def draw(paint: skia.Paint, dx: float = 0.0, dy: float = 0.0) -> None:
        for blob in blobs:
            canvas.drawTextBlob(blob, dx, dy, paint)

    return draw


# ── per-unit animated text ──
# A text animator acts on a PORTION of the text, not the whole layer: one blob per unit instead of one
# for all, each with its own matrix. Selection (units, weights) is pure text and lives in `text_range`;
# here a unit is mapped to its glyphs, its pivot (its INK) computed and the matrix composed.


def _glyphs(layout: TextLayout) -> list[tuple[int, int, float, float, skia.Font]]:
    """Return each drawn glyph as `(source_index, glyph, x, y, font)` in box coordinates.

    The source index (`run.source + cluster`) is the only key tying a glyph to a selector unit.
    """
    out: list[tuple[int, int, float, float, skia.Font]] = []
    for line in layout.lines:
        for run in line.runs:
            font = run.font.skia
            for glyph, px, oy, cluster in zip(
                run.glyphs, run.positions, run.offsets_y, run.clusters
            ):
                out.append(
                    (run.source + cluster, glyph,
                     line.x + run.dx + px, line.baseline + oy, font)
                )
    return out


def _ink_center(
    members: list[tuple[int, int, float, float, skia.Font]]
) -> tuple[float, float]:
    """Return the centre of a unit's INK: its own pivot, never the layer's.

    Scaling a letter around the layer box centre would send it into orbit; each unit
    turns around its own ink centre ("Anchor Point Grouping" in After Effects). A
    member without ink (a space) contributes nothing; an empty unit returns (0, 0)
    and is never read back.
    """
    ink = skia.Rect.MakeEmpty()
    for _, glyph, x, y, font in members:
        ink.join(font.getBounds([glyph])[0].makeOffset(x, y))
    return (ink.centerX(), ink.centerY()) if not ink.isEmpty() else (0.0, 0.0)


def _blob(members: list[tuple[int, int, float, float, skia.Font]]) -> skia.TextBlob:
    """Return one `TextBlob` of the given glyphs, one font per run.

    A blob holds SEVERAL runs, so a unit crossing a font fallback (an emoji in a
    word) stays one draw and one matrix. Shaped GLYPH IDS are pushed, never text.
    """
    runs: dict[int, tuple[skia.Font, list[int], list[tuple[float, float]]]] = {}
    for _, glyph, x, y, font in members:
        _, glyphs, positions = runs.setdefault(id(font), (font, [], []))
        glyphs.append(glyph)
        positions.append((x, y))
    builder = skia.TextBlobBuilder()
    for font, glyphs, positions in runs.values():
        builder.allocRunPos(font, glyphs, positions)
    return builder.make()


def _translate(x: float, y: float) -> skia.Matrix:
    matrix = skia.Matrix()
    matrix.setTranslate(x, y)
    return matrix


def _rotate(degrees: float) -> skia.Matrix:
    matrix = skia.Matrix()
    matrix.setRotate(degrees)
    return matrix


def _scale(sx: float, sy: float) -> skia.Matrix:
    matrix = skia.Matrix()
    matrix.setScale(sx, sy)
    return matrix


def _skew(degrees_x: float, degrees_y: float) -> skia.Matrix:
    """Return the shear `[[1, tan x], [tan y, 1]]`: one Skia matrix, not two composed CSS skews."""
    matrix = skia.Matrix()
    matrix.setSkew(math.tan(math.radians(degrees_x)), math.tan(math.radians(degrees_y)))
    return matrix


def tilt_matrix(transform) -> skia.Matrix:
    """Return CSS `perspective(d) rotateX(a) rotateY(b)` as one projective matrix.

    A flat layer sits at z = 0, so only the first two columns of the 4x4 product matter:
    `(x, y, 1) -> (x cos b, x sin a sin b + y cos a, 1 + (x sin b cos a - y sin a) / d)`.
    `perspective` 0 drops the last row's terms: an orthographic tilt, a pure foreshortening.
    """
    a, b = math.radians(transform.rotate_x), math.radians(transform.rotate_y)
    inverse = 1.0 / transform.perspective if transform.perspective else 0.0
    matrix = skia.Matrix()
    matrix.setAll(
        math.cos(b), 0.0, 0.0,
        math.sin(a) * math.sin(b), math.cos(a), 0.0,
        math.sin(b) * math.cos(a) * inverse, -math.sin(a) * inverse, 1.0,
    )
    return matrix


def _compose(outer: skia.Matrix, inner: skia.Matrix) -> skia.Matrix:
    """Return `outer o inner`: `inner` applies first, then `outer`."""
    matrix = skia.Matrix()
    matrix.setConcat(outer, inner)
    return matrix


def _unit_matrix(transform, pivot: tuple[float, float], css: bool = False) -> skia.Matrix:
    """Return a unit's matrix around ITS ink: `translate(p) tilt rotate skew scale translate(-p)`.

    Same operation order as a layer's transform (`compositor._push_transform`):
    `dx`/`dy` last, so in output pixels and unscaled. Only the anchor differs: the
    `pivot` argument, never the box's.

    With `css` (stacked titles), the order a browser composes: `perspective translate scale
    rotate skew rotateX rotateY`, so the tilt applies first and the perspective divides the
    translation too.
    """
    px, py = pivot
    turn = (_rotate(transform.rotation), _skew(transform.skew_x, transform.skew_y))
    scale, tilt = _scale(transform.scale_x, transform.scale_y), tilt_matrix(transform)
    if css:
        matrix = scale
        for operation in (*turn, tilt):
            matrix = _compose(matrix, operation)
        # Added to the numerators, which the projective row then divides.
        matrix.set(2, matrix.get(2) + transform.dx)
        matrix.set(5, matrix.get(5) + transform.dy)
        return _compose(_translate(px, py), _compose(matrix, _translate(-px, -py)))
    matrix = _translate(transform.dx, transform.dy)
    for operation in (_translate(px, py), tilt, *turn, scale, _translate(-px, -py)):
        matrix = _compose(matrix, operation)
    return matrix


def _unit_boxes(layout: TextLayout, leading: float) -> dict[int, skia.Rect]:
    """Return, per source character, its share of a CSS `inline-block` box.

    Width is the pen advance (letter spacing included), height the line height, placed
    around the font's ascent and descent with equal half-leading, both rounded to whole
    pixels as Chromium does.
    """
    boxes: dict[int, skia.Rect] = {}
    for line in layout.lines:
        for run in line.runs:
            metrics = run.font.skia.getMetrics()
            ascent, descent = round(-metrics.fAscent), round(metrics.fDescent)
            top = line.baseline - ascent - (leading - ascent - descent) / 2
            ends = [*run.positions[1:], run.width]
            for start, end, cluster in zip(run.positions, ends, run.clusters):
                cell = skia.Rect.MakeXYWH(line.x + run.dx + start, top, end - start, leading)
                boxes.setdefault(run.source + cluster, skia.Rect(cell.left(), cell.top(), cell.right(), cell.bottom())).join(cell)
    return boxes


def _ink(members: list[tuple[int, int, float, float, skia.Font]]) -> skia.Rect:
    ink = skia.Rect.MakeEmpty()
    for _, glyph, x, y, font in members:
        ink.join(font.getBounds([glyph])[0].makeOffset(x, y))
    return ink


def _span_box(cells: dict[int, skia.Rect], span: tuple[int, int]) -> skia.Rect:
    box = skia.Rect.MakeEmpty()
    for index in range(*span):
        if index in cells:
            box.join(cells[index])
    return box


def _units_of(animator, text: str, glyphs, elapsed: float, cells: Optional[dict] = None):
    """Return the animator's units and each glyph's unit index (None if outside the selector).

    A unit is `(weight, pivot, transform, reference box, first source index)`. `cells`
    (`_unit_boxes`) is needed by box pivots only.
    """
    spans_and_weights = text_range.unit_weights(text, animator, elapsed)
    indices = text_range.glyph_units([g[0] for g in glyphs], spans_and_weights)
    values = None if animator.stagger else text_range.animated_values(animator, elapsed)
    members: list[list] = [[] for _ in spans_and_weights]
    for glyph, index in zip(glyphs, indices):
        if index is not None:
            members[index].append(glyph)
    units = []
    for i, ((span, weight), mem) in enumerate(zip(spans_and_weights, members)):
        transform = text_range.unit_transform(
            values if values is not None
            else text_range.animated_values(animator, elapsed - i * animator.stagger),
            weight,
        )
        if animator.shadow_color is not None:
            transform.shadow_color = animator.shadow_color
        if animator.box == "box":
            box = _span_box(cells, span)
            pivot = (box.left() + transform.anchor_x * box.width(),
                     box.top() + transform.anchor_y * box.height())
        else:
            box = _ink(mem)
            pivot = _ink_center(mem)
        units.append((weight, pivot, transform, box, span[0]))
    return units, indices


_LEVELS = {"char": "letter", "char_no_space": "letter", "word": "word", "line": "line"}


def _levels(animators) -> list[list[int]]:
    """Return the indices of the animators, those sharing a box together, in order of first appearance.

    Animators with `box='box'` on the same level animate one element; an 'ink' pivot stays on its own.
    """
    groups: dict = {}
    for i, animator in enumerate(animators):
        key = _LEVELS[animator.selector.unit] if animator.box == "box" else i
        groups.setdefault(key, []).append(i)
    return list(groups.values())


def _unit_elements(key, assigns, animators) -> list[tuple]:
    """Return `(transform, pivot, box, first source index, parts)` for each element holding a glyph.

    `key` is the glyph's unit index per animator (None = outside its selector), `parts` the unit
    transforms of the element: several are composed into `transform`, about one pivot.
    """
    elements = []
    for group in _levels(animators):
        found = [(animators[i], assigns[i][0][key[i]]) for i in group if key[i] is not None]
        if not found:
            continue
        _, (_, pivot, transform, box, first) = found[0]
        parts = [unit[2] for _, unit in found]
        if len(found) > 1:
            transform = text_range.compose([(unit[2], animator.tracks) for animator, unit in found])
            pivot = (box.left() + transform.anchor_x * box.width(),
                     box.top() + transform.anchor_y * box.height())
        elements.append((transform, pivot, box, first, parts))
    return elements


def _motion(key, assigns, animators) -> tuple[skia.Matrix, float]:
    """Return a glyph's matrix and opacity, composed over its ELEMENTS (`_unit_elements`).

    `key` is the tuple of unit indices (None = outside every selector, at rest).
    Matrices compose in order, each around ITS pivot; opacities MULTIPLY.
    """
    matrix, opacity = skia.Matrix(), 1.0
    for transform, pivot, *_ in _unit_elements(key, assigns, animators):
        matrix = _compose(_unit_matrix(transform, pivot), matrix)
        opacity *= transform.opacity
    return matrix, opacity


def _draw_units(
    canvas: skia.Canvas, layout: TextLayout, content: TitleContent,
    elapsed: float, keep: Keep, leading: float,
) -> Draw:
    """Return a `Draw` with one blob and one matrix per unit.

    Glyphs group by the tuple of their units: those of one word share its matrix and
    one blob. The matrix is pushed on EVERY `draw` call, so all effect passes
    (shadow, glow, stroke, fill) move together: a letter's shadow stays with it.
    """
    glyphs = [glyph for glyph in _glyphs(layout) if keep(glyph[0])]
    cells = _unit_boxes(layout, leading) if any(a.box == "box" for a in content.animators) else None
    assigns = [_units_of(a, content.text, glyphs, elapsed, cells) for a in content.animators]
    groups: dict[tuple, list] = {}
    for index, glyph in enumerate(glyphs):
        groups.setdefault(tuple(a[1][index] for a in assigns), []).append(glyph)
    drawn = [(_motion(key, assigns, content.animators), _blob(mem)) for key, mem in groups.items()]

    def draw(paint: skia.Paint, dx: float = 0.0, dy: float = 0.0) -> None:
        alpha = paint.getAlphaf()
        for (matrix, opacity), blob in drawn:
            canvas.save()
            canvas.translate(dx, dy)
            canvas.concat(matrix)
            if opacity < 1.0:
                paint.setAlphaf(alpha * opacity)
            canvas.drawTextBlob(blob, 0, 0, paint)
            if opacity < 1.0:
                paint.setAlphaf(alpha)
            canvas.restore()

    return draw


def _text_draw(
    canvas: skia.Canvas, layout: TextLayout, content: TitleContent,
    elapsed: float, keep: Keep, leading: float,
) -> Draw:
    """Return the text `Draw`: a blob per run, or per unit when an animator exists.

    Without animators this is EXACTLY the former draw (`_draw_lines`), bit-identical
    for existing titles: per-unit selection exists only when requested.
    """
    if content.animators:
        return _draw_units(canvas, layout, content, elapsed, keep, leading)
    return _draw_lines(canvas, layout, keep)


def _letters_are_boxes(content: TitleContent) -> bool:
    """Return True when some animator makes each letter its own `inline-block` box."""
    return any(
        animator.box == "box" and animator.selector.unit in ("char", "char_no_space")
        for animator in content.animators
    )


def _as_elements(content: TitleContent) -> bool:
    """Return True when some animator animates a property only a whole element can take.

    Decided on the tracks, not on the instant: the paint order of a title must not
    change between two frames.
    """
    return any(
        track and name in ELEMENT_PROPERTIES
        for animator in content.animators
        for name, track in animator.tracks.items()
    )


def _mixed_fill(style: Style, mix: float, box_w: int, box_h: int) -> Optional[skia.Paint]:
    """Return the fill paint between `style.fill` and `style.alt_fill`, or None at rest.

    Interpolated premultiplied, as CSS interpolates colours, in ONE draw: painting one
    fill over the other would thicken the antialiased edges.
    """
    mix = min(1.0, mix)
    if style.alt_fill is None or mix <= 0:
        return None
    shaders = []
    for fill in (style.fill, style.alt_fill):
        paint = _paint(fill, box_w, box_h)
        shaders.append(paint.getShader() or skia.Shaders.Color(paint.getColor()))
    return skia.Paint(AntiAlias=True, Shader=skia.Shaders.Lerp(mix, *shaders), Style=skia.Paint.kFill_Style)


def _paint_elements(
    canvas: skia.Canvas, layout: TextLayout, content: TitleContent, style: Style,
    elapsed: float, keep: Keep, box_w: int, box_h: int, scene_h: int, leading: float,
) -> None:
    """Paint each unit WHOLE (box, shadows, strokes, fill), then filter, clip and place it.

    Units are independent elements, like CSS `inline-block` spans, so each effect stack
    moves with its unit and a later unit covers an earlier one.
    """
    glyphs = _glyphs(layout)
    cells = _unit_boxes(layout, leading)
    assigns = [_units_of(a, content.text, glyphs, elapsed, cells) for a in content.animators]
    groups: dict[tuple, list] = {}
    for index, glyph in enumerate(glyphs):
        groups.setdefault(tuple(a[1][index] for a in assigns), []).append(glyph)

    for key, members in groups.items():
        matrix, opacity = _motion(key, assigns, content.animators)
        kept = [glyph for glyph in members if keep(glyph[0])]
        if opacity <= 0 or not kept:
            continue
        image_filter, clips, boxes, mix = None, [], [], 0.0
        for transform, _, box, first, parts in _unit_elements(key, assigns, content.animators):
            image_filter = effects.filter_of(transform, image_filter)
            clips += effects.clips_of(parts[0], box) if len(parts) == 1 else effects.smallest_clip(parts, box)
            mix = max(mix, transform.color_mix)
            # A unit wider than the group (a word under a letter animator) paints its box once,
            # with the group holding its first character.
            if transform.box_opacity > 0 and any(glyph[0] == first for glyph in members):
                boxes.append((box, min(1.0, transform.box_opacity)))
        if style.alt_fill is None:
            boxes = []
        bounds = _ink(kept)
        for box, _ in boxes:
            bounds.join(box)
        bounds = _grow(_styled_bound(style, bounds, box_w, box_h, scene_h), 2, 2)

        canvas.save()
        canvas.concat(matrix)
        with effects.element(canvas, image_filter, clips, opacity, bounds):
            for box, alpha in boxes:
                paint = _paint(style.alt_fill, box_w, box_h)
                paint.setAlphaf(paint.getAlphaf() * alpha)
                canvas.drawRect(box, paint)
            blob = _blob(kept)
            _paint_styled(
                style,
                lambda paint, dx=0.0, dy=0.0, blob=blob: canvas.drawTextBlob(blob, dx, dy, paint),
                box_w, box_h, scene_h,
                _mixed_fill(style, mix, box_w, box_h),
            )
        canvas.restore()


def _paint_text(
    canvas: skia.Canvas, layout: TextLayout, content: TitleContent, style: Style,
    elapsed: float, keep: Keep, box_w: int, box_h: int, scene_h: int, leading: float,
) -> None:
    """Paint the glyphs `keep` selects with `style`, by passes or by elements."""
    if _as_elements(content):
        _paint_elements(canvas, layout, content, style, elapsed, keep, box_w, box_h, scene_h, leading)
        return
    draw = _text_draw(canvas, layout, content, elapsed, keep, leading)
    _paint_styled(style, draw, box_w, box_h, scene_h)


def _draw_paths(canvas: skia.Canvas, paths: list[skia.Path]) -> Draw:
    """Return a `Draw` for background paths, all offset TOGETHER like `_draw_rrects`."""

    def draw(paint: skia.Paint, dx: float = 0.0, dy: float = 0.0) -> None:
        canvas.save()
        canvas.translate(dx, dy)
        for path in paths:
            canvas.drawPath(path, paint)
        canvas.restore()

    return draw


def _draw_rrects(
    canvas: skia.Canvas, rects: list[skia.Rect], radius: float, oval: bool = False
) -> Draw:
    """Return a `Draw` for rounded rects (or ovals), all offset TOGETHER.

    A list because `line` mode paints one shape per line, and all must carry the
    same shadow offset as the single `box` shape. `oval` serves the round solid
    (`SolidContent.shape == 'circle'`); it shares the loop because that loop is what
    guarantees every shape of a stack gets the same shadow. Title backgrounds keep
    the rect, bit for bit.
    """

    def draw(paint: skia.Paint, dx: float = 0.0, dy: float = 0.0) -> None:
        for rect in rects:
            moved = skia.Rect.MakeXYWH(
                rect.x() + dx, rect.y() + dy, rect.width(), rect.height()
            )
            if oval:
                canvas.drawOval(moved, paint)
            else:
                canvas.drawRRect(skia.RRect.MakeRectXY(moved, radius, radius), paint)

    return draw

def _spread_stroke(spread_px: float) -> dict:
    """Return the Paint kwargs that dilate an outer glow through the drawn GEOMETRY.

    Photoshop's `spread` inflates the shape BEFORE blurring: a stroke of width
    `2 * spread_px` over the fill grows the box by that much. Zero spread returns
    `{}`, so a spread-less glow stays pixel-identical.
    """
    if spread_px <= 0:
        return {}
    return {
        "Style": skia.Paint.kStrokeAndFill_Style,
        "StrokeWidth": 2 * spread_px,
        "StrokeJoin": skia.Paint.kRound_Join,
    }


def _inner_glow(blur_px: float, spread_px: float) -> skia.ImageFilter:
    """Return the INNER glow filter: inverted mask, blurred, bounded to the shape.

    Keeps the shape (the `Xfermode` dst) and subtracts its blur (`dst * (1 - blur)`):
    a gradient fading inward from the edges. Spread targets the INVERTED mask:
    dilating the outside ERODES the shape, so the glow bites further inward.
    """
    source = (
        skia.ImageFilters.Erode(spread_px, spread_px) if spread_px > 0 else None
    )
    return skia.ImageFilters.Xfermode(
        skia.BlendMode.kDstOut,
        background=None,
        foreground=skia.ImageFilters.Blur(blur_px, blur_px, input=source),
    )


def _glow_paint(glow: Glow, box_w: int, box_h: int, scene_h: int) -> skia.Paint:
    """Return a glow paint, outer or inner, spread included.

    `glow.blur` and `glow.spread` are percent of scene HEIGHT; `scene_h` in pixels.
    Both kinds dilate the shape before blurring (never extra blur); only the
    DIRECTION differs.
    """
    blur_px = glow.blur / 100 * scene_h
    spread_px = glow.spread / 100 * scene_h
    if glow.kind == "inner":
        return _paint(
            glow.fill, box_w, box_h, ImageFilter=_inner_glow(blur_px, spread_px)
        )
    return _paint(
        glow.fill,
        box_w,
        box_h,
        ImageFilter=skia.ImageFilters.Blur(blur_px, blur_px),
        **_spread_stroke(spread_px),
    )


def _styled_bound(style: Style,rect: skia.Rect, box_w:int, box_h:int, scene_h: int) -> skia.Rect:
   
    bound = skia.Rect.MakeLTRB(rect.left(), rect.top(), rect.right(), rect.bottom())
    for shadow in style.shadows:
        blur_px = shadow.blur / 100 * scene_h
        paint = _paint(
            shadow.fill,
            box_w,
            box_h,
            ImageFilter=skia.ImageFilters.Blur(blur_px,blur_px)

        )
        shadow_bound = skia.Rect.MakeXYWH(
            rect.x() + shadow.dx / 100 * scene_h,
            rect.y() + shadow.dy / 100 * scene_h,
            rect.width(), rect.height(),
        )
        bound.join(paint.computeFastBounds(shadow_bound))

    for glow in style.glows:
        paint = _glow_paint(glow, box_w, box_h, scene_h)
        bound.join(paint.computeFastBounds(rect))
    for stroke in style.strokes:
        paint = _paint(
                    stroke.fill,
                    box_w,
                    box_h,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=stroke.width / 100 * scene_h,
                    StrokeJoin=skia.Paint.kRound_Join,
            )
        bound.join(paint.computeFastBounds(rect))
    return bound

def _paint_styled(
    style: Style,
    draw: Draw,
    box_w: int,
    box_h: int,
    scene_h: int,
    fill_paint: Optional[skia.Paint] = None,
) -> None:
    """Paint a shape with its effects, back to front.

    Order follows Photoshop layer styles: shadows, outer glows, strokes, fill, then
    INNER glows. Outer ones go before the fill (they overflow around the shape);
    inner ones after it or the fill would cover them (they live inside the shape).
    """
    for shadow in style.shadows:
        blur_px = shadow.blur / 100 * scene_h
        draw(
            _paint(
                shadow.fill,
                box_w,
                box_h,
                ImageFilter=skia.ImageFilters.Blur(blur_px, blur_px),
            ),
            shadow.dx / 100 * scene_h,
            shadow.dy / 100 * scene_h,
        )

    for glow in style.glows:
        if glow.kind != "inner":
            draw(_glow_paint(glow, box_w, box_h, scene_h))

    for stroke in sorted(style.strokes, key=lambda s: -s.width):
        draw(
            _paint(
                stroke.fill,
                box_w,
                box_h,
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=stroke.width / 100 * scene_h,
                StrokeJoin=skia.Paint.kRound_Join,
            )
        )

    draw(fill_paint or _paint(style.fill, box_w, box_h, Style=skia.Paint.kFill_Style))

    for glow in style.glows:
        if glow.kind == "inner":
            draw(_glow_paint(glow, box_w, box_h, scene_h))


# ── text ──


def _needed_height(layout: TextLayout, font_px: float) -> float:
    """Return the height the box needs to hold the text (`grow` mode), in pixels.

    Same rule as the preview's auto-fit: block height plus a margin proportional to the font.
    """
    return layout.height + VERTICAL_MARGIN_FACTOR * font_px


def _align(
    content: TitleContent,
    layout: TextLayout,
    box_w: int,
    box_h: int,
) -> TextLayout:
    """Place the laid-out block INSIDE the box, ink aligned; return the layout.

    Each line is offset horizontally on its own width; the BLOCK is translated
    vertically at once, following font METRICS (`layout.height`), not measured ink,
    which depends on the letters typed ("SALUT" vs "Salut" differ) and would make the
    box jump on every edit.
    """
    if content.vertical_align == "top":
        dy = 0.0
    elif content.vertical_align == "bottom":
        dy = box_h - layout.height
    else:  # center
        dy = (box_h - layout.height) / 2

    for line in layout.lines:
        line.baseline += dy
        if content.horizontal_align == "left":
            line.x = -line.ink.left()
        elif content.horizontal_align == "right":
            line.x = (box_w - line.ink.width()) - line.ink.left()
        else:  # center
            line.x = (box_w - line.ink.width()) / 2 - line.ink.left()

    # The block's ink was meaningless before it was placed: recompute it.
    layout.ink = block_ink(layout)
    return layout


def _active_span(content: TitleContent, t: float) -> Optional[tuple[int, int]]:
    """Return the `(start, end)` character span in `content.text` of the active word at `t`, or None.

    STATIC rendering: at a given `t` a word is active or not, nothing to
    interpolate. `Word`s carry text, not position, so they are found by progressive
    search in the text, tolerating words joined other than by one space.
    """
    if not content.words or content.active_style is None:
        return None
    at = 0
    for word in content.words:
        found = content.text.find(word.text, at)
        if found < 0:
            continue
        at = found + len(word.text)
        if word.start <= t < word.end:
            return found, at
    return None


def _required_pad(
        content: TitleContent,
        layout: TextLayout,
        box_w: int,
        box_h: int,
        scene_h: int,
        font_px: float,
) -> int:
    bounds = _styled_bound(content.style, layout.ink,box_w,box_h,scene_h)
    if content.animators:
        # Animator displacement widens the ink BEFORE comparing it with the box: otherwise a unit pushed
        # outside the surface is clipped, and one pushed fully out DISAPPEARS without a message. No animator,
        # no widening: the margin of existing titles stays bit-identical.
        bounds.join(_anim_bound(bounds, content.animators))
        if _as_elements(content) or any(a.box == "box" for a in content.animators):
            bounds.join(_units_bound(content, layout, box_w, box_h, scene_h, LINE_HEIGHT * font_px))
    if content.background:
        # Background overflow is measured on the shapes ACTUALLY drawn: in `block`/`line` they follow the ink
        # and may leave the layer box, which a reference frozen on `box_rect` would clip.
        # Measured on the FINAL geometry (polygon and transform included), which may leave the box.
        # The background's own animation moves it over time, but the surface size must not: the shape is
        # widened by the animation's whole excursion (`_anim_bound`), bounded once on keyframes like text.
        animation = content.background.animation
        anchored = animation is not None and _anchored_background(content.background)
        rects = _background_rects(content, layout, font_px, box_w, box_h)
        for rect, path in zip(rects, _background_paths(content, layout, font_px, box_w, box_h)):
            shape = path.getBounds()
            if anchored:
                plain = _plain_path(content.background, rect, font_px).getBounds()
                shape = _anchored_excursion(plain, content.background)
            elif animation is not None:
                shape = _anim_bound(shape, [animation])
            if _background_as_element(content.background):
                shape = _background_reach(shape, content.background)
            bounds.join(_styled_bound(content.background.style, shape, box_w, box_h, scene_h))
    if content.caret:
        # The caret sits at the end of the line, so outside the box once the text fills it: without this margin
        # it would be clipped just as it reaches the edge. The WHOLE band it sweeps is bounded (see
        # `_caret_band`) so the surface size does not depend on the rendered instant.
        band = _caret_band(layout, content.caret, font_px)
        bounds.join(_styled_bound(content.caret.style, band, box_w, box_h, scene_h))
    return _pad_for(bounds, box_w, box_h)


def _units_bound(
    content: TitleContent, layout: TextLayout, box_w: int, box_h: int, scene_h: int, leading: float,
) -> skia.Rect:
    """Return a bound of every unit at every instant: boxes, pivots, skews and filters included.

    Each animator is applied in turn to each unit, about that animator's pivot.
    """
    glyphs = _glyphs(layout)
    cells = _unit_boxes(layout, leading)
    assigns = [_units_of(a, content.text, glyphs, 0.0, cells) for a in content.animators]
    total = skia.Rect.MakeEmpty()
    for index, glyph in enumerate(glyphs):
        rect = _ink([glyph])
        if glyph[0] in cells:
            rect.join(cells[glyph[0]])
        for animator, (units, indices) in zip(content.animators, assigns):
            unit = indices[index]
            if unit is not None:
                rect.join(units[unit][3])
        rect = _styled_bound(content.style, rect, box_w, box_h, scene_h)
        scale = 1.0
        for group in _levels(content.animators):
            animators, pivots = [], []
            for i in group:
                animator, (units, indices) = content.animators[i], assigns[i]
                if indices[index] is None:
                    continue
                _, (px, py), _, box, _ = units[indices[index]]
                animators.append(animator)
                if animator.box != "box":
                    pivots.append((px, py))
                    continue
                xs, ys = (
                    _track_range(animator.tracks[name]) if animator.tracks.get(name) else (0.5, 0.5)
                    for name in ("anchor_x", "anchor_y")
                )
                pivots += [(box.left() + x * box.width(), box.top() + y * box.height()) for x in xs for y in ys]
            if not animators:
                continue
            rect = _pivot_bound(rect, pivots, animators)
            scale *= max(_scale_extreme(animators, "scale_x"), _scale_extreme(animators, "scale_y"))
        margin = effects.reach(content.animators, _track_range) * scale + 1
        total.join(_grow(rect, margin, margin))
    return total


def _pivot_bound(
    rect: skia.Rect, pivots: list[tuple[float, float]], animators: Sequence[TextAnimator | Animation],
) -> skia.Rect:
    """Return `rect` widened by the excursion of the animators, composed, about any of the `pivots`."""
    moved = skia.Rect(rect.left(), rect.top(), rect.right(), rect.bottom())
    for px, py in pivots:
        hw = max(px - rect.left(), rect.right() - px)
        hh = max(py - rect.top(), rect.bottom() - py)
        moved.join(_anim_bound(skia.Rect.MakeLTRB(px - hw, py - hh, px + hw, py + hh), animators))
    return moved


def _anchored_background(background: Background) -> bool:
    """Return True when the background's animation pivots elsewhere than the shape centre, at some instant."""
    static = background.transform or Transform()
    return (static.anchor_x, static.anchor_y) != (0.5, 0.5) or any(
        background.animation.tracks.get(name) for name in ("anchor_x", "anchor_y")
    )


def _anchored_excursion(shape: skia.Rect, background: Background) -> skia.Rect:
    """Return a bound of an animated shape pivoting off its centre, from its rect before any transform.

    The static transform holds where no track does, so it joins the tracks as constants.
    """
    static = background.transform or Transform()
    tracks = {
        name: [Keyframe(0.0, getattr(static, name))]
        for name in ("scale_x", "scale_y", "dx", "dy", "rotation", "skew_x", "skew_y",
                     "rotate_x", "rotate_y", "perspective", "anchor_x", "anchor_y")
    }
    tracks.update({name: track for name, track in background.animation.tracks.items() if track})
    pivots = [
        (shape.left() + x * shape.width(), shape.top() + y * shape.height())
        for x in _track_range(tracks["anchor_x"])
        for y in _track_range(tracks["anchor_y"])
    ]
    return _pivot_bound(shape, pivots, [Animation(tracks)])


def _background_reach(shape: skia.Rect, background: Background) -> skia.Rect:
    """Return the shape's bound widened by the filters the background animates or carries."""
    animators = [background.animation] if background.animation else []
    static = background.transform or Transform()
    scale = max(
        abs(static.scale_x), abs(static.scale_y),
        _scale_extreme(animators, "scale_x"), _scale_extreme(animators, "scale_y"),
    )
    margin = effects.reach(animators, _track_range, static) * scale + 1
    return _grow(shape, margin, margin)


def _pad_for(bounds: skia.Rect, box_w: int, box_h: int) -> int:
    """Return the overflow, in whole pixels, by which the surface must grow on each side.

    Shared by title and solid: two copies of the rounding would drift by a pixel
    without raising.
    """
    return math.ceil(
        max(
            -bounds.left(), -bounds.top(),
            bounds.right() - box_w, bounds.bottom() - box_h, 0
            )
        )


# ── animator excursion ──
# The surface margin is taken on the REST ink, but a text animator moves units out of it. The excursion
# is bounded ONCE, on keyframes, not per frame: the surface size, hence the anchor the composite
# receives, stays stable. The trap is the OVERSHOOT curve: a Bezier with `y` outside [0, 1] crosses the
# arrival keyframe, so a bound on keyframe maxima alone is too short and would clip "pop" and "bounce".


def _track_range(track: list[Keyframe]) -> tuple[float, float]:
    """Return the REAL `(min, max)` of a track, curve overshoot included.

    Between keyframes the value spans their interval and CROSSES it when the curve
    leaves [0, 1], so a segment's interval comes from `ease_range`, not from keyframe
    values alone. Outside the range the value is held, which extreme keyframes cover.
    """
    found = read(track)
    if "range" not in found.derived:
        found.derived["range"] = _keys_range(found.keys)
    return found.derived["range"]


def _keys_range(keyframes: list[Keyframe]) -> tuple[float, float]:
    low = high = keyframes[0].value
    for left, right in zip(keyframes, keyframes[1:]):
        low = min(low, left.value, right.value)
        high = max(high, left.value, right.value)
        if left.easing == 'hold':
            continue
        for fraction in ease_range(left.easing):
            value = left.value + (right.value - left.value) * fraction
            low, high = min(low, value), max(high, value)
    return low, high


def _nonzero_range(track: list[Keyframe]) -> list[float]:
    """Return the smallest and largest non-zero magnitude of the keyframes, none if all are zero."""
    found = read(track)
    if "nonzero" not in found.derived:
        sizes = [abs(key.value) for key in found.keys if key.value]
        found.derived["nonzero"] = [min(sizes), max(sizes)] if sizes else []
    return found.derived["nonzero"]


def _span(animators: Sequence[TextAnimator | Animation], prop: str) -> tuple[float, float]:
    """Return a property's interval SUMMED over animators.

    Animators compose: translations add, rotations too, so the sum of bounds bounds
    the composition. An absent track contributes nothing.
    """
    low = high = 0.0
    for animator in animators:
        track = animator.tracks.get(prop)
        if track:
            track_low, track_high = _track_range(track)
            low, high = low + track_low, high + track_high
    return low, high


def _scale_extreme(animators: Sequence[TextAnimator | Animation], prop: str) -> float:
    """Return a property's largest ABSOLUTE scale factor, at least 1.

    Scales MULTIPLY when composing: take the product of maxima, never under 1 (a
    reduction does not dilate ink, the margin need not shrink).
    """
    factor = 1.0
    for animator in animators:
        track = animator.tracks.get(prop)
        if track:
            low, high = _track_range(track)
            factor *= max(1.0, abs(low), abs(high))
    return factor


def _rotated_half(hw: float, hh: float, low: float, high: float) -> tuple[float, float]:
    """Return the half width and half height of ink rotated over `[low, high]` degrees.

    A `2hw x 2hh` rectangle rotated by theta spans `|cos t| hw + |sin t| hh` in width
    (symmetric in height). Over an angle range the maximum is at a bound or at the
    critical angle `atan(hh/hw)` (mod 180): those candidates are evaluated, no sampling.
    """
    if low > high:
        low, high = high, low
    if high - low >= 90.0:
        # The range covers a half turn: the half diagonal bounds both axes.
        diagonal = math.hypot(hw, hh)
        return diagonal, diagonal
    candidates = [low, high]
    for critical_angle in (math.degrees(math.atan2(hh, hw)), math.degrees(math.atan2(hw, hh))):
        half_turns = math.floor((low - critical_angle) / 180.0)
        for angle in (critical_angle + half_turns * 180.0, critical_angle + (half_turns + 1) * 180.0):
            if low <= angle <= high:
                candidates.append(angle)
    widths = [
        abs(math.cos(math.radians(a))) * hw + abs(math.sin(math.radians(a))) * hh
        for a in candidates
    ]
    heights = [
        abs(math.sin(math.radians(a))) * hw + abs(math.cos(math.radians(a))) * hh
        for a in candidates
    ]
    return max(widths), max(heights)


# Closest a projected corner may get to the camera plane, as a `W` floor. Past it the CSS
# projection throws the point to infinity (and clips it behind the camera): the margin
# stays finite instead of asking for a surface of unbounded size.
_MIN_PROJECTION_W = 0.25

# Fractions of the animated value at which a unit's tilt is sampled: a selector weight
# scales angle AND perspective together, and that ratio is not monotone.
_TILT_WEIGHTS = (1.0, 0.5, 0.1)


def _tilt_growth(animators: Sequence[TextAnimator | Animation], hw: float, hh: float) -> tuple[float, float]:
    """Return how far a `2hw x 2hh` box, centred on its pivot, grows under the animators' 3D tilt.

    A projection ENLARGES what is near the viewer (`W < 1`), so a unit tilted under a
    short perspective leaves the surface and is clipped without a message. Corners are
    projected with the real matrix (`tilt_matrix`) at the extremes of each track; the
    result is the worst excess over `hw`/`hh`, on any side. Without a `perspective`
    track a tilt on one axis only foreshortens, but tilts on both axes shear.
    """
    if not any(a.tracks.get("rotate_x") or a.tracks.get("rotate_y") for a in animators):
        return 0.0, 0.0
    distances = [
        distance
        for animator in animators
        if animator.tracks.get("perspective")
        for distance in _nonzero_range(animator.tracks["perspective"])
    ] or [0.0]
    growth_x = growth_y = 0.0
    corners = ((-hw, -hh), (hw, -hh), (-hw, hh), (hw, hh))
    for weight, angle_x, angle_y, distance in itertools.product(
        _TILT_WEIGHTS,
        _span(animators, "rotate_x"),
        _span(animators, "rotate_y"),
        (min(distances), max(distances)),
    ):
        matrix = tilt_matrix(
            Transform(rotate_x=angle_x * weight, rotate_y=angle_y * weight, perspective=distance * weight)
        )
        for cx, cy in corners:
            w = max(matrix.get(6) * cx + matrix.get(7) * cy + 1.0, _MIN_PROJECTION_W)
            growth_x = max(growth_x, abs(matrix.get(0) * cx + matrix.get(1) * cy) / w - hw)
            growth_y = max(growth_y, abs(matrix.get(3) * cx + matrix.get(4) * cy) / w - hh)
    return growth_x, growth_y


def _anim_bound(ink: skia.Rect, animators: Sequence[TextAnimator | Animation]) -> skia.Rect:
    """Return the ink widened by the animators' excursion, bounded once for all.

    `dx`/`dy` move the ink; scale, shear and rotation DILATE it about its centre. Contains the
    ink at ALL values over the duration, curve overshoot included. A 3D tilt under a
    perspective dilates it too (`_tilt_growth`).
    """
    cx, cy = ink.centerX(), ink.centerY()
    scaled_width = ink.width() / 2 * _scale_extreme(animators, "scale_x")
    scaled_height = ink.height() / 2 * _scale_extreme(animators, "scale_y")
    # Shear applies to the scaled box, before rotation; capped short of the 90 degrees where it is infinite.
    tan_x, tan_y = (
        math.tan(math.radians(min(89.0, max(map(abs, _span(animators, name))))))
        for name in ("skew_x", "skew_y")
    )
    half_width, half_height = _rotated_half(
        scaled_width + tan_x * scaled_height,
        scaled_height + tan_y * scaled_width,
        *_span(animators, "rotation"),
    )
    # The tilt is applied AFTER rotation and scale (outermost around the pivot), so it
    # projects the box they already widened.
    grow_x, grow_y = _tilt_growth(animators, half_width, half_height)
    half_width, half_height = half_width + grow_x, half_height + grow_y
    dx_low, dx_high = _span(animators, "dx")
    dy_low, dy_high = _span(animators, "dy")
    return skia.Rect.MakeLTRB(
        cx - half_width + min(dx_low, 0.0),
        cy - half_height + min(dy_low, 0.0),
        cx + half_width + max(dx_high, 0.0),
        cy + half_height + max(dy_high, 0.0),
    )



def _grow(rect: skia.Rect, pad_x: float, pad_y: float) -> skia.Rect:
    """Return an ink box grown by `pad_x`, `pad_y` pixels on all FOUR sides."""
    return skia.Rect.MakeLTRB(
        rect.left() - pad_x,
        rect.top() - pad_y,
        rect.right() + pad_x,
        rect.bottom() + pad_y,
    )


def _inks(layout: TextLayout, mode: str) -> list[skia.Rect]:
    """Return the ink boxes to dress, in layer-box coordinates.

    `block` gives the whole block's ink (already recomputed by alignment); `line`
    gives each line's, moved to its position by `line.x`/`line.baseline`.
    """
    if mode == "block":
        return [layout.ink]
    return [line.ink.makeOffset(line.x, line.baseline) for line in layout.lines]


def _last_word(text: str) -> Optional[tuple[int, int]]:
    """Return the `(start, end)` CHARACTER span of the last word of `text`, or None.

    Cut on the TEXT, not the layout: the last word stays itself whether alone or after a wrap.
    """
    last = None
    for word_match in re.finditer(r"\S+", text):
        last = word_match
    return (last.start(), last.end()) if last else None


def _tail_ink(layout: TextLayout, text: str) -> skia.Rect:
    """Return the ink of the LAST word of `text`, in box coordinates.

    Same ink formula as `_ink_center`, as a rectangle instead of a centre: the `word`
    pill hugs it. Empty when the last word has no glyph (text of spaces).
    """
    span = _last_word(text)
    ink = skia.Rect.MakeEmpty()
    if span is None:
        return ink
    for index, glyph, x, y, font in _glyphs(layout):
        if span[0] <= index < span[1]:
            ink.join(font.getBounds([glyph])[0].makeOffset(x, y))
    return ink


def shape_points(
    shape: list[Vertex], rect: skia.Rect, font_px: float
) -> list[tuple[float, float]]:
    """Return the polygon's vertices in pixels, resolved against `rect`.

    A percentage is a fraction of `rect` on its own axis, an em a multiple of the font size
    on both: the sum is CSS `calc(<pct> + <em>)`.
    """
    return [
        (
            rect.left() + v.x_pct * rect.width() + v.x_em * font_px,
            rect.top() + v.y_pct * rect.height() + v.y_em * font_px,
        )
        for v in shape
    ]


def background_transform(background: Background, elapsed: float) -> Optional[Transform]:
    """Return the background's transform at `elapsed` seconds of the layer clock.

    The static `transform` is the base; each track of `background.animation` then
    rewrites its property, as the caret's animation does. `None` when the background
    has neither, so unanimated backgrounds keep their exact path.
    """
    if background.animation is None:
        return background.transform
    return apply_tracks(background.transform or Transform(), background.animation, elapsed)


def _background_as_element(background: Background) -> bool:
    """Return True when the background filters or clips, at some instant or always."""
    animated = background.animation is not None and any(
        track and name in ELEMENT_PROPERTIES for name, track in background.animation.tracks.items()
    )
    return animated or (background.transform is not None and effects.is_active(background.transform))


def _plain_path(background: Background, rect: skia.Rect, font_px: float) -> skia.Path:
    """Return one background shape before any transform: rounded rect or polygon."""
    if background.shape is None:
        radius = background.radius * font_px
        return skia.Path.RRect(skia.RRect.MakeRectXY(rect, radius, radius))
    return skia.Path.Polygon(shape_points(background.shape, rect, font_px), True)


def _background_matrix(transform: Transform, rect: skia.Rect, css: bool = False) -> skia.Matrix:
    """Return a background shape's matrix, its anchor a fraction of the shape's `rect`."""
    # Offsets from the centre, so that the default anchor lands on it exactly.
    return _unit_matrix(transform, (
        rect.centerX() + (transform.anchor_x - 0.5) * rect.width(),
        rect.centerY() + (transform.anchor_y - 0.5) * rect.height(),
    ), css)


def _background_path(
    background: Background, rect: skia.Rect, font_px: float, elapsed: Optional[float]
) -> skia.Path:
    """Return one background shape: rounded rect or polygon, then its own transform.

    `elapsed` is the layer clock; `None` ignores the animation (static shape, used to
    measure the surface margin).
    """
    path = _plain_path(background, rect, font_px)
    transform = (
        background.transform if elapsed is None else background_transform(background, elapsed)
    )
    if transform is not None:
        path.transform(_background_matrix(transform, rect))
    return path


def _background_rects(
    content: TitleContent, layout: TextLayout, font_px: float, box_w: int, box_h: int,
) -> list[skia.Rect]:
    """Return the rectangles the background shapes are built on, by mode and text ink."""
    background = content.background
    if background.mode == "box":
        return [skia.Rect.MakeWH(box_w, box_h)]
    pad_x, pad_y = background.pad_x * font_px, background.pad_y * font_px
    if background.mode == "word":
        inks = [_tail_ink(layout, content.text)]
    else:
        inks = _inks(layout, background.mode)
    return [_grow(ink, pad_x, pad_y) for ink in inks if not ink.isEmpty()]


def _paint_background_elements(
    canvas: skia.Canvas, content: TitleContent, layout: TextLayout, font_px: float,
    box_w: int, box_h: int, scene_h: int, elapsed: float,
) -> None:
    """Paint each background shape as one element: styled, filtered, clipped, then placed."""
    background = content.background
    transform = background_transform(background, elapsed) or Transform()
    for rect in _background_rects(content, layout, font_px, box_w, box_h):
        path = _plain_path(background, rect, font_px)
        bounds = _grow(_styled_bound(background.style, path.getBounds(), box_w, box_h, scene_h), 2, 2)
        canvas.save()
        canvas.concat(_background_matrix(transform, rect))
        with effects.element(
            canvas, effects.filter_of(transform), effects.clips_of(transform, rect),
            transform.opacity, bounds,
        ):
            _paint_styled(background.style, _draw_paths(canvas, [path]), box_w, box_h, scene_h)
        canvas.restore()


def _background_paths(
    content: TitleContent,
    layout: TextLayout,
    font_px: float,
    box_w: int,
    box_h: int,
    elapsed: Optional[float] = None,
) -> list[skia.Path]:
    """Return the shapes the background fills, by mode and text ink.

    `box` keeps the whole box and never looks at ink. `block`/`line` hug the ink; with
    NO ink (empty text, or spaces) NOTHING is drawn, as CSS `clone`. `word` looks at
    the LAST word only. `elapsed` is the layer clock for the background's animation.
    """
    return [
        _background_path(content.background, rect, font_px, elapsed)
        for rect in _background_rects(content, layout, font_px, box_w, box_h)
    ]


def _in_span(span: Optional[tuple[int, int]], index: int) -> bool:
    return span is not None and span[0] <= index < span[1]


def _rasterize_title(
    content: TitleContent,
    box_w: int,
    box_h: int,
    scene_h: int,
    t: float,
    layer_start: float,
) -> Raster:
    """Draw the layer's text into an RGBA image of `box_w x box_h` pixels.

    Effects paint back to front (Photoshop layer styles); each stays visible because
    its offset (shadows), spread (glows) or thickness (strokes) overflows the next,
    hence strokes sorted thickest first. `t` is ABSOLUTE scene seconds: karaoke reads
    it as is (its `Word`s hold absolute instants); text animators rebase it to the
    layer clock (`t - layer_start`).
    """
    font_px = content.font_size / 100 * scene_h
    elapsed = t - layer_start

    # `point` is Photoshop's "point text": no soft wrap, the box sizes to the text. `box` is "paragraph
    # text": the box width constrains wrapping.
    point = content.box_mode == "point"
    layout = text_layout(
        content.text,
        content.font_id,
        font_px,
        math.inf if point else box_w,
        LINE_HEIGHT * font_px,
        content.word_break,
        content.letter_spacing,
        _letters_are_boxes(content),
    )

    if point:
        box_w = max(box_w, math.ceil(max(line.width for line in layout.lines)))
    if point or content.overflow == "grow":
        # Round UP to the pixel: truncating would clip the last line.
        box_h = max(box_h, math.ceil(_needed_height(layout, font_px)))

    _align(content, layout, box_w, box_h)
    pad = _required_pad(content,layout,box_w,box_h,scene_h,font_px)
    surface = skia.Surface(box_w + 2 * pad, box_h + 2 * pad)
    canvas = surface.getCanvas()
    canvas.translate(pad,pad)
    canvas.clear(skia.Color4f.kTransparent)


    if content.overflow == "clip":
        # Everything below is bounded to the box. Shadows and glows that legitimately overflowed are cut too:
        # that is the mode's contract, the box acts as a frame.
        canvas.clipRect(skia.Rect(0, 0, box_w, box_h))


  

    # The box first (it is behind the text), then the text; both go through the same effect pipeline,
    # only the drawn shape differs.
    if content.background and _background_as_element(content.background):
        _paint_background_elements(canvas, content, layout, font_px, box_w, box_h, scene_h, elapsed)
    elif content.background:
        transform = background_transform(content.background, elapsed)
        # All the shapes and their effects fade together, as one group.
        with effects.element(canvas, None, [], 1.0 if transform is None else transform.opacity):
            _paint_styled(
                content.background.style,
                _draw_paths(
                    canvas, _background_paths(content, layout, font_px, box_w, box_h, elapsed)
                ),
                box_w,
                box_h,
                scene_h,
            )

    # Karaoke: the active word is painted AFTER the others with its own style, so its effects go over its
    # neighbours (what a highlighted word wants). Outside karaoke `span` is None and the first pass takes
    # every glyph.
    span = _active_span(content, t)
    leading = LINE_HEIGHT * font_px
    _paint_text(canvas, layout, content, content.style, elapsed,
                lambda i: not _in_span(span, i), box_w, box_h, scene_h, leading)
    if span:
        _paint_text(canvas, layout, content, content.active_style, elapsed,
                    lambda i: _in_span(span, i), box_w, box_h, scene_h, leading)

    if content.caret:
        # AFTER the text, hence on top: a cursor sits above what it writes, and a full block must be able to
        # cover the coming character.
        units_crossed, transform = _caret_state(content, elapsed)
        x, baseline = _caret_anchor(layout, content.text, content.caret, units_crossed)
        _paint_styled(
            content.caret.style,
            _caret_draw(
                canvas, _caret_rect(x, baseline, content.caret, font_px), transform
            ),
            box_w, box_h, scene_h,
        )

    return Raster(
        surface.makeImageSnapshot(),
        pad,
        pad
    )


# ── caret ──
# The typewriter cursor lacked a TRAIT at the crossed-text boundary, not a `blink_hz` (blinking is
# animation, which the model already has). Where the boundary is and how far it advances is pure text
# and lives in `text_range`; here it is only translated to pixels, since only this module knows glyphs.


def _caret_anchor(layout: TextLayout, text: str, caret, units_crossed: int):
    """Return the `(x, baseline)` of the boundary, in box coordinates.

    Uses the pen position of the FIRST glyph whose source character reaches the
    boundary (strict equality would fail inside a ligature or grapheme cluster). With
    none, the caret is AFTER the last glyph: the last line's advance.
    """
    ch = text_range.caret_char(text, caret.unit, units_crossed)
    if ch is not None:
        for line in layout.lines:
            for run in line.runs:
                for px, cluster in zip(run.positions, run.clusters):
                    if run.source + cluster >= ch:
                        return line.x + run.dx + px, line.baseline
    if not layout.lines:
        return 0.0, 0.0
    last_line = layout.lines[-1]
    return last_line.x + last_line.width, last_line.baseline


def _caret_rect(x: float, baseline: float, caret, font_px: float) -> skia.Rect:
    """Return the stroke box: LEFT edge on the boundary, standing on the baseline.

    Left edge, not centre: the caret then occupies the place the next unit will
    take (terminal block semantics; `width` 0.6 em covers the coming character). A
    centred caret would overlap the text already placed. `caret.width`/`height` are
    in EM of the font.
    """
    height = caret.height * font_px
    return skia.Rect.MakeXYWH(x, baseline - height, caret.width * font_px, height)


def _caret_draw(canvas: skia.Canvas, rect: skia.Rect, transform) -> Draw:
    """Return the caret's `Draw`, its own animation included.

    The `Transform` comes from the caret's `Animation` only: that is what lets the
    cursor BLINK without blanking the text (animating `Layer.transform.opacity`
    would take both). The matrix composes about the caret centre; opacity modulates
    the paint on every effect pass, so the cursor's shadow fades with it.
    """
    matrix = _unit_matrix(transform, (rect.centerX(), rect.centerY()))

    def draw(paint: skia.Paint, dx: float = 0.0, dy: float = 0.0) -> None:
        alpha = paint.getAlphaf()
        canvas.save()
        canvas.translate(dx, dy)
        canvas.concat(matrix)
        paint.setAlphaf(alpha * transform.opacity)
        canvas.drawRect(rect, paint)
        paint.setAlphaf(alpha)
        canvas.restore()

    return draw


def _caret_state(content: TitleContent, elapsed: float):
    """Return the caret state at the rendered instant: `(unit crossed, Transform)`.

    Also called by the cache key (the SAME call as the rasterizer's), or a moving caret
    under an unchanged key would be served stale without raising. The unit CROSSED, not
    the raw fraction: the caret snaps, so nearby fractions share pixels.
    """
    caret = content.caret
    position = text_range.caret_position(caret, elapsed)
    return (
        text_range.caret_unit(content.text, caret.unit, position),
        apply_tracks(Transform(), caret.animation, elapsed),
    )


def _caret_band(layout: TextLayout, caret, font_px: float) -> skia.Rect:
    """Return ALL positions the caret can take, united in one rectangle.

    Surface overflow must be STABLE over time: computed from the instant's caret it
    would change every frame. The BAND swept (each line's origin to its advance, plus
    stroke width) depends on layout only.
    """
    band = skia.Rect.MakeEmpty()
    for line in layout.lines:
        band.join(
            _caret_rect(line.x + line.width, line.baseline, caret, font_px)
        )
        band.join(_caret_rect(line.x, line.baseline, caret, font_px))
    return band


# ── solid ──


def _rasterize_solid(content, box_w: int, box_h: int, scene_h: int) -> Raster:
    """Return the layer box filled and styled: rectangle or inscribed ellipse.

    No layout, no time: everything interesting is in `Style`, hence strict reuse of
    `_paint_styled`, the same effect pipeline as text and title background.
    """
    rect = skia.Rect.MakeWH(box_w, box_h)
    pad = _pad_for(
        _styled_bound(content.style, rect, box_w, box_h, scene_h),
        box_w, box_h,
    )
    surface = skia.Surface(box_w + 2 * pad, box_h + 2 * pad)
    canvas = surface.getCanvas()
    canvas.translate(pad, pad)
    canvas.clear(skia.Color4f.kTransparent)
    _paint_styled(
        content.style,
        _draw_rrects(
            canvas, [rect], content.radius / 100 * scene_h,
            content.shape == "circle",
        ),
        box_w, box_h, scene_h,
    )
    return Raster(surface.makeImageSnapshot(), pad, pad)


# ── video ──

# Linear here, while the composite keeps cubic (`compositor.SAMPLING`): the same kernel has a different
# quality/cost ratio on the two kinds of image, and that ASYMMETRY decides.
#
# Video resampling was the dominant render cost by far. Measured on a 1920x1080 -> 1080x1920 `cover`:
# cubic enlargement takes 38.9 ms/frame, linear 6.2, for a decode of 8.1. On the full scene (real
# `cover` video plus a title) 71 -> 39 ms/frame, 45% less.
#
# What those 33 ms bought, measured by downscale then re-enlarge x1.78 with PSNR against the original:
# +0.24 dB on a real video frame versus +0.72 dB on a composed title: cubic pays 3x more on TEXT. A
# rasterized title has mathematically exact edges that cubic restores, while an H.264 frame has already
# lost fine detail (chroma at quarter resolution, quantized high frequencies), so what cubic sharpens
# there includes codec artifacts. Below 0.5 dB nothing is distinguishable on a still, and this is video.
#
# `skia.SamplingOptions()` alone would NOT do: its default is `kNearest`, which staircases edges.
# Linear must be requested explicitly.
SAMPLING_VIDEO = skia.SamplingOptions(skia.FilterMode.kLinear)


def _centered_rect(
    aspect_w: float, aspect_h: float, box_w: float, box_h: float
) -> skia.Rect:
    """Return the largest `aspect_w:aspect_h` rectangle centred in the box.

    One function serves `cover` and `contain`: they ask the SAME question both ways.
    `cover` shrinks the SOURCE to the box ratio (crops); `contain` shrinks the
    DESTINATION to the source ratio (leaves bars).
    """
    factor = min(box_w / aspect_w, box_h / aspect_h)
    width, height = aspect_w * factor, aspect_h * factor
    return skia.Rect.MakeXYWH(
        (box_w - width) / 2, (box_h - height) / 2, width, height
    )


def _fit_rects(
    fit: str, region: skia.Rect, box_w: int, box_h: int
) -> tuple[skia.Rect, skia.Rect]:
    """Return `(rect READ in the source, rect PAINTED in the box)`.

    `region` is ALREADY the chosen zone (or whole image); fit is applied to it, never
    the reverse: fitting the whole image first then locating the zone would crop in
    the wrong place when aspect ratios differ, showing part of the neighbouring zone
    without raising.

    Raises:
        NotImplementedError: `fit` not `cover` | `contain` | `stretch`.
    """
    region_w, region_h = region.width(), region.height()
    box_rect = skia.Rect.MakeWH(box_w, box_h)
    if fit == "cover":
        # The largest frame at the BOX ratio placed INSIDE the zone, shifted by the zone's origin: that
        # offset is what is missing when the zone does not start at (0, 0).
        crop = _centered_rect(box_w, box_h, region_w, region_h)
        crop.offset(region.left(), region.top())
        return crop, box_rect
    if fit == "contain":
        return region, _centered_rect(region_w, region_h, box_w, box_h)
    if fit == "stretch":
        return region, box_rect
    raise NotImplementedError(f"unsupported fit: {fit}")


def _source_region(content: VideoContent, image: skia.Image) -> skia.Rect:
    """Return the source rectangle READ by the layer, in pixels of the decoded image.

    No zone means the WHOLE image (bit-identical to zone-less fitting). With a zone,
    percentages project onto the DECODED image: the source's resolution is the unit,
    not the output's.
    """
    zone = content.source_zone
    if zone is None:
        return skia.Rect.MakeWH(image.width(), image.height())
    return skia.Rect.MakeXYWH(
        zone.x / 100 * image.width(),
        zone.y / 100 * image.height(),
        zone.width / 100 * image.width(),
        zone.height / 100 * image.height(),
    )


def _is_one_to_one(image: skia.Image, src: skia.Rect, box_w: int, box_h: int) -> bool:
    """Return True when the box is the source, pixel for pixel.

    The decoded image is then returned AS IS, without an intermediate surface: a
    `drawImageRect` round trip at scale 1 would still pass pixels through the
    resampler and lose bit equality with a direct ffmpeg extraction.
    """
    return (
        box_w == image.width()
        and box_h == image.height()
        and (src.left(), src.top()) == (0.0, 0.0)
        and (src.width(), src.height()) == (float(box_w), float(box_h))
    )


def _fit_image(
    image: skia.Image,
    region: skia.Rect,
    fit: str,
    shape: Optional[str],
    box_w: int,
    box_h: int,
) -> Raster:
    """Return an image fitted to the box: the body shared by video and image layers.

    Video and image paths DIFFER before the image is obtained (frame source, zone)
    and COINCIDE after (fit, circular cut, direct placement); sharing this body
    guarantees they never diverge on geometry.
    """
    src, dst = _fit_rects(fit, region, box_w, box_h)
    is_circle = shape == "circle"
    if not is_circle and _is_one_to_one(image, src, box_w, box_h):
        return Raster(image, 0, 0)

    surface = skia.Surface(box_w, box_h)
    canvas = surface.getCanvas()
    # Transparent, not black: in `contain` the bars are not image, and the composite decides what shows
    # through them.
    canvas.clear(skia.Color4f.kTransparent)
    if is_circle:
        # Floating camera or round sticker: the ellipse inscribed in the box. The path is set BEFORE drawing:
        # clipping afterwards removes nothing and the full corners would cover the backdrop under a square
        # pill. The mask cuts the CONTENT, which is why direct placement is waived (it returns the decoded
        # image with no surface to hold the path).
        path = skia.Path()
        path.addOval(skia.Rect.MakeWH(box_w, box_h))
        canvas.save()
        canvas.clipPath(path, True)
    canvas.drawImageRect(image, src, dst, SAMPLING_VIDEO)
    if is_circle:
        canvas.restore()
    return Raster(surface.makeImageSnapshot(), 0, 0)


def _rasterize_video(
    content: VideoContent, box_w: int, box_h: int, t: float, layer_start: float
) -> Raster:
    """Return the source frame visible at `t`, fitted to the box.

    A layer active since `layer_start` shows the source at `source_start + (t -
    layer_start)`; raw `t` is right only while the edit starts at zero.
    """
    image = video_decoder(content.path).image_at(
        content.source_start + (t - layer_start)
    )
    region = _source_region(content, image)
    return _fit_image(image, region, content.fit, content.shape, box_w, box_h)


def _rasterize_image(
    content: ImageContent, box_w: int, box_h: int, t: float, layer_start: float
) -> Raster:
    """Return the (still or animated) image visible at `t`, fitted to the box.

    Two clocks meet here: the decoder uses SOURCE time, the edit scene time;
    `index_for` bridges them by folding the time since the layer opened onto one loop
    (`loop`) or freezing it (`hold`). The region read is the WHOLE image (an image
    has no `source_zone`).
    """
    open_image_decoder = image_decoder(content.path)
    image = open_image_decoder.image_for(t - layer_start, content.loop)
    region = skia.Rect.MakeWH(image.width(), image.height())
    return _fit_image(image, region, content.fit, content.shape, box_w, box_h)


@reading()
def rasterize(
    layer: Layer, scene_w: int, scene_h: int, t: float = 0.0, scale: float = 1.0
) -> Raster:
    """Return the layer's pixels on a transparent background, at its box size.

    Args:
        scene_w, scene_h: output size in pixels; layer geometry is PERCENT of it
            (font size follows the HEIGHT).
        t: scene seconds; only karaoke reads it (rendering is STATIC per frame).
        scale: raster density for SHARPNESS (enlarging a raster softens text);
            rasterizes as if the scene were `scale` times larger, so box, font, stroke
            and blur all follow. `Raster.scale` records it; the composite divides by it.

    Raises:
        NotImplementedError: content type not handled.
    """
    scene_w = round(scene_w * scale)
    scene_h = round(scene_h * scale)
    box_w = round(layer.width / 100 * scene_w)
    box_h = round(layer.height / 100 * scene_h)

    if isinstance(layer.content, TitleContent):
        raster = _rasterize_title(layer.content, box_w, box_h, scene_h, t, layer.start)
    elif isinstance(layer.content, VideoContent):
        raster = _rasterize_video(layer.content, box_w, box_h, t, layer.start)
    elif isinstance(layer.content, ImageContent):
        raster = _rasterize_image(layer.content, box_w, box_h, t, layer.start)
    elif isinstance(layer.content, StackedTitleContent):
        # Imported here: the stacked title builds on this module's unit matrices.
        from spell.render.stack import rasterize_stack

        raster = rasterize_stack(layer.content, box_w, box_h, scene_w, scene_h, t - layer.start)
    elif isinstance(layer.content, SolidContent):
        raster = _rasterize_solid(layer.content, box_w, box_h, scene_h)
    else:
        raise NotImplementedError(f"unsupported kind: {layer.kind}")

    # The composite cannot guess the density: stamp it, and the composite divides it back so on-screen
    # size does not depend on `scale`.
    raster.scale = scale
    return raster
