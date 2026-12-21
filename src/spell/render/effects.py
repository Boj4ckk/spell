"""CSS `filter` and `clip-path` on one element (a layer, a background shape or a text unit).

Order is CSS's: blur, hue-rotate, saturate, brightness, drop-shadow, then the clip, then the
transform (pushed by the caller, so every length here follows it). Lengths are pixels, like
`Transform.dx`/`dy`.
"""

import math
from contextlib import contextmanager
from typing import Iterable, Optional

import skia

from spell.scene import Transform
from spell.scene.anim import CLIP_NEUTRAL

_CORNERS = tuple(f"clip_{axis}{i}" for i in range(4) for axis in "xy")

# A gaussian is invisible beyond three standard deviations.
_SIGMAS = 3.0


def _argb(color: str, opacity: float) -> int:
    digits = color.lstrip("#")
    if len(digits) == 3:
        digits = "".join(c * 2 for c in digits)
    alpha = round(max(0.0, min(1.0, opacity)) * 255)
    return skia.ColorSetARGB(alpha, *(int(digits[i:i + 2], 16) for i in (0, 2, 4)))


def _matrix(rows: list[list[float]]) -> skia.ColorFilter:
    """Return the colour filter of a 3x3 RGB matrix, alpha untouched."""
    values = [v for row in rows for v in (*row, 0.0, 0.0)]
    return skia.ColorFilters.Matrix(values + [0.0, 0.0, 0.0, 1.0, 0.0])


# The three matrices of the CSS Filter Effects specification.
def _hue_rotate(degrees: float) -> skia.ColorFilter:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return _matrix([
        [0.213 + c * 0.787 - s * 0.213, 0.715 - c * 0.715 - s * 0.715, 0.072 - c * 0.072 + s * 0.928],
        [0.213 - c * 0.213 + s * 0.143, 0.715 + c * 0.285 + s * 0.140, 0.072 - c * 0.072 - s * 0.283],
        [0.213 - c * 0.213 - s * 0.787, 0.715 - c * 0.715 + s * 0.715, 0.072 + c * 0.928 + s * 0.072],
    ])


def _saturate(s: float) -> skia.ColorFilter:
    return _matrix([
        [0.213 + 0.787 * s, 0.715 - 0.715 * s, 0.072 - 0.072 * s],
        [0.213 - 0.213 * s, 0.715 + 0.285 * s, 0.072 - 0.072 * s],
        [0.213 - 0.213 * s, 0.715 - 0.715 * s, 0.072 + 0.928 * s],
    ])


def filter_of(transform: Transform, source: Optional[skia.ImageFilter] = None) -> Optional[skia.ImageFilter]:
    """Return the filter chain of `transform` applied over `source`, or `source` when at rest.

    Negative blurs and factors, which an overshooting curve produces, count as 0.
    """
    chain = source
    if transform.blur > 0:
        chain = skia.ImageFilters.Blur(transform.blur, transform.blur, input=chain)
    colour = []
    if transform.hue_rotate:
        colour.append(_hue_rotate(transform.hue_rotate))
    if transform.saturate != 1.0:
        colour.append(_saturate(max(0.0, transform.saturate)))
    if transform.brightness != 1.0:
        b = max(0.0, transform.brightness)
        colour.append(_matrix([[b, 0, 0], [0, b, 0], [0, 0, b]]))
    for colour_filter in colour:
        chain = skia.ImageFilters.ColorFilter(colour_filter, chain)
    if transform.shadow_opacity > 0:
        sigma = max(0.0, transform.shadow_blur)
        chain = skia.ImageFilters.DropShadow(
            transform.shadow_x, transform.shadow_y, sigma, sigma,
            _argb(transform.shadow_color, transform.shadow_opacity), chain,
        )
    return chain


def clips_of(transform: Transform, box: skia.Rect) -> list[skia.Path]:
    """Return the clip paths of `transform` resolved against `box` (none when unclipped)."""
    paths = []
    if transform.clip_circle is not None:
        # CSS resolves the percentage of `circle()` against the normalised diagonal.
        radius = max(0.0, transform.clip_circle) * math.hypot(box.width(), box.height()) / math.sqrt(2)
        path = skia.Path()
        if radius > 0:
            path.addCircle(box.centerX(), box.centerY(), radius)
        paths.append(path)
    values = [getattr(transform, name) for name in _CORNERS]
    if any(v is not None for v in values):
        x0, y0, x1, y1, x2, y2, x3, y3 = (
            CLIP_NEUTRAL[name] if v is None else v for name, v in zip(_CORNERS, values)
        )
        paths.append(skia.Path.Polygon([
            skia.Point(box.left() + x * box.width(), box.top() + y * box.height())
            for x, y in ((x0, y0), (x1, y1), (x2, y2), (x3, y3))
        ], True))
    return paths


def smallest_clip(transforms: Iterable[Transform], box: skia.Rect) -> list[skia.Path]:
    """Return the clip of smallest area among those of `transforms`, as CSS holds ONE `clip-path`."""
    paths = [path for transform in transforms for path in clips_of(transform, box)]
    return [min(paths, key=_area)] if paths else []


def _area(path: skia.Path) -> float:
    """Return the area of a path of `clips_of`: a circle or a polygon."""
    if path.isOval():
        return math.pi * path.getBounds().width() * path.getBounds().height() / 4
    points = [path.getPoint(i) for i in range(path.countPoints())]
    return abs(sum(a.x() * b.y() - b.x() * a.y() for a, b in zip(points, points[1:] + points[:1]))) / 2


def is_active(transform: Transform) -> bool:
    """Return True when `transform` filters or clips."""
    return (
        transform.blur > 0
        or transform.hue_rotate != 0
        or transform.saturate != 1.0
        or transform.brightness != 1.0
        or transform.shadow_opacity > 0
        or transform.clip_circle is not None
        or any(getattr(transform, name) is not None for name in _CORNERS)
    )


@contextmanager
def element(
    canvas: skia.Canvas,
    image_filter: Optional[skia.ImageFilter],
    clips: Iterable[skia.Path],
    alpha: float = 1.0,
    bounds: Optional[skia.Rect] = None,
):
    """Draw the body as ONE element: composed offscreen, filtered, faded, then clipped.

    `bounds` is the local rectangle of what the body draws (before filtering): it only
    keeps the offscreen surface small.
    """
    count = canvas.save()
    for path in clips:
        canvas.clipPath(path, True)
    if image_filter is not None or alpha < 1.0:
        paint = skia.Paint(Alphaf=max(0.0, alpha))
        if image_filter is not None:
            paint.setImageFilter(image_filter)
        canvas.saveLayer(bounds, paint)
    try:
        yield
    finally:
        canvas.restoreToCount(count)


def reach(animators: Iterable, track_range, static: Optional[Transform] = None) -> float:
    """Return how far, in pixels, the filters can paint beyond what they filter, at any instant.

    `animators` carry the tracks (several chain, so their extents add); `static` is a
    base transform whose values hold where no track does.
    """
    def extreme(tracks, name: str, default: float) -> float:
        track = tracks.get(name)
        if not track:
            return default
        return max(abs(v) for v in track_range(track))

    total = 0.0
    for tracks in [a.tracks for a in animators] or [{}]:
        base = static or Transform()
        total += _SIGMAS * extreme(tracks, "blur", base.blur)
        if extreme(tracks, "shadow_opacity", base.shadow_opacity) > 0:
            total += math.hypot(
                extreme(tracks, "shadow_x", abs(base.shadow_x)),
                extreme(tracks, "shadow_y", abs(base.shadow_y)),
            ) + _SIGMAS * extreme(tracks, "shadow_blur", base.shadow_blur)
    return total
