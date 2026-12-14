"""`title`: a styled title in one call, as a `title` layer with its content."""

from spell.contracts.title_anim import TITLE_ANIM, TitleAnimationSpec, frame_state
from spell.scene import (
    Animation,
    Background,
    Glow,
    Keyframe,
    Layer,
    RangeSelector,
    SolidFill,
    Stroke,
    Style,
    TextAnimator,
    TitleContent,
)

from ._grid import grid

ANIMATIONS = ("bounce", "fade", "slide", "typewriter")

# How each property combines when two animations target it: scales and opacity MULTIPLY,
# displacements ADD (the composition `frame_state` applies).
_MULTIPLICATIVE = ("scale_x", "scale_y", "opacity")


def _merge(a: Animation | None, b: Animation | None) -> Animation | None:
    """Compose two baked `Animation`s on the same grid.

    Raises:
        ValueError: both animate a property at different instants.
    """
    if a is None or b is None:
        return a or b
    tracks = {p: list(k) for p, k in a.tracks.items()}
    for prop, kb in b.tracks.items():
        ka = tracks.get(prop)
        if ka is None:
            tracks[prop] = list(kb)
            continue
        if [k.time for k in ka] != [k.time for k in kb]:
            raise ValueError(
                f"`animation` and `effect` do not have the same instants on `{prop}`: "
                "bake both with the same fps and the same start/end window"
            )
        op = (lambda u, v: u * v) if prop in _MULTIPLICATIVE else (lambda u, v: u + v)
        tracks[prop] = [Keyframe(x.time, op(x.value, y.value)) for x, y in zip(ka, kb)]
    return Animation(tracks=tracks)  # type: ignore[arg-type]


def _bake_entry(
    name: str, text: str, start: float, end: float, fps: float,
    ms: float | None, at: tuple[float, float, float, float],
    scene_size: tuple[float, float] | None,
) -> tuple[Animation | None, list[TextAnimator]]:
    """Bake an ENTRY animation `name` into keyframes, one `frame_state` call per frame.

    `frame_state` gives `dx` as FRACTIONS of the title box width; `Transform.dx` is
    PIXELS, hence `scene_size` for `slide`.

    Raises:
        ValueError: unknown `name`, or `slide` without `scene_size`.
    """
    if name not in ANIMATIONS:
        raise ValueError(f"unknown animation {name!r}; expected one of {ANIMATIONS}")
    if name == "slide" and scene_size is None:
        raise ValueError("`slide` moves in pixels: `scene_size=(width, height)` in PIXELS is required")
    ms = TITLE_ANIM["defaultInMs"] if ms is None else ms
    spec = TitleAnimationSpec(in_kind=name, in_duration_ms=ms)
    duration = end - start
    points = grid(start, end, fps)
    states = [frame_state(spec, None, 0.0, len(text), duration, rel) for _k, rel in points]
    # state = (reveal_chars, cursor_on, opacity, scale, dx_fraction, dy_fraction)
    if name == "typewriter":
        # A `Transform` cannot reveal characters, a text animator can: the `char` selector hides
        # (opacity 0) the units whose centre is past `start`, and `start` advances with the
        # number of revealed characters.
        n = max(1, len(text))
        reveal = [Keyframe(rel, (e[0] if e[0] is not None else len(text)) / n)
                  for (_k, rel), e in zip(points, states)]
        animator = TextAnimator(
            selector=RangeSelector(unit="char", shape="square", start=reveal),
            tracks={"opacity": [Keyframe(0.0, 0.0)]},
        )
        return None, [animator]
    width_px = at[2] / 100.0 * scene_size[0] if scene_size else 0.0
    series = {
        "opacity": [e[2] for e in states],
        "scale_x": [e[3] for e in states],
        "scale_y": [e[3] for e in states],
        "dx": [e[4] * width_px for e in states],
    }
    tracks = {
        prop: [Keyframe(rel, v) for (_k, rel), v in zip(points, vals)]
        for prop, vals in series.items()
        if any(v != vals[0] for v in vals)
    }
    return (Animation(tracks=tracks) if tracks else None), []  # type: ignore[arg-type]


def title(
    text: str,
    *,
    at: tuple[float, float, float, float],
    size: float,
    font: str,
    end: float,
    color: str = "#FFFFFF",
    stroke: float = 0.0,
    stroke_color: str = "#000000",
    glow: float = 0.0,
    glow_color: str | None = None,
    background: str | Background | None = None,
    align: str = "center",
    start: float = 0.0,
    z: int = 0,
    animation: str | None = None,
    animation_ms: float | None = None,
    effect: Animation | None = None,
    fps: float | None = None,
    scene_size: tuple[float, float] | None = None,
    id: str = "title",
) -> Layer:
    """Return a `title` layer: `text` in the box `at`, styled and optionally animated.

    Args:
        at: (x, y, width, height), percent of the SCENE.
        size: font size, percent of scene HEIGHT.
        stroke: outline width, percent of scene HEIGHT; 0 disables it.
        glow: outer halo blur, percent of scene HEIGHT; 0 disables it.
        font: id resolved in the fonts directory (`SPELL_FONTS_DIR`).
        color, stroke_color, glow_color: "#RRGGBB"; glow_color None = `color`.
        background: colour (default `Background`) or a ready `Background`; None = none.
        align: 'left' | 'center' | 'right'.
        start, end: scene seconds.
        animation: entry animation, "bounce" | "fade" | "slide" | "typewriter";
            baked one keyframe per frame, requires `fps`.
        animation_ms: its duration, milliseconds; None = 400.
        effect: pre-baked `Animation` (`zoom_punch(...)`, `shake(...)`); with
            `animation`, scales multiply and displacements add, so both must share
            window and `fps`.
        fps: required when `animation` is set.
        scene_size: (width, height) in PIXELS; required by `animation="slide"` only.

    `typewriter` reveals characters via a text animator; layout stays that of the
    full text and its cursor is not drawn.

    Raises:
        ValueError: `animation` without `fps`; unknown animation; `slide` without `scene_size`.
    """
    x, y, w, h = at
    strokes = [Stroke(width=stroke, fill=SolidFill(stroke_color))] if stroke > 0 else []
    glows = [Glow(blur=glow, fill=SolidFill(glow_color or color))] if glow > 0 else []
    if isinstance(background, str):
        background = Background(style=Style(fill=SolidFill(background)))
    animators: list[TextAnimator] = []
    baked: Animation | None = None
    if animation is not None:
        if fps is None:
            raise ValueError("`animation` is baked per frame: `fps` (frames/second) is required")
        baked, animators = _bake_entry(animation, text, start, end, fps, animation_ms, at, scene_size)
    return Layer(
        id=id, kind="title", z=z, start=start, end=end, x=x, y=y, width=w, height=h,
        content=TitleContent(
            text=text, font_id=font, font_size=size,
            style=Style(fill=SolidFill(color), strokes=strokes, glows=glows),
            horizontal_align=align,  # type: ignore[arg-type]
            background=background,
            animators=animators,
        ),
        animation=_merge(baked, effect),
    )
