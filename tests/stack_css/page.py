"""The HTML and CSS a `StackedTitleContent` case stands for."""

from dataclasses import fields, is_dataclass, replace

from spell import scene
from tests.stack_css.cases import BACKDROP, HEIGHT, WIDTH, Case


def color(value) -> str:
    if isinstance(value, str) and not value.startswith("#"):
        return value
    digits = value.lstrip("#")
    if len(digits) in (3, 4):
        digits = "".join(c * 2 for c in digits)
    rgb = [int(digits[i:i + 2], 16) for i in (0, 2, 4)]
    alpha = int(digits[6:8], 16) / 255 if len(digits) == 8 else 1
    return f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{alpha:.4f})"


def mixed(a, b, t: float):
    """Replace every colour of `a` that differs in `b` by the CSS `color-mix` of the two."""
    if a == b:
        return a
    if isinstance(a, str):
        return f"color-mix(in srgb, {color(a)} {100 - t * 100}%, {color(b)})"
    if isinstance(a, list):
        return [mixed(x, y, t) for x, y in zip(a, b)]
    return replace(a, **{f.name: mixed(getattr(a, f.name), getattr(b, f.name), t) for f in fields(a)
                         if is_dataclass(a)})


def size(value) -> str:
    if isinstance(value, scene.Len):
        if not value.em:
            # Chromium refuses `calc()` in some places a bare percentage is accepted.
            return f"{value.pct * 100}%"
        return f"calc({value.pct * 100}% + {value.em}em)"
    return f"{value}em"


def paint(value) -> str:
    if not is_dataclass(value):
        return f"linear-gradient({color(value)},{color(value)})"
    prefix = "repeating-" if value.repeat else ""
    conic = isinstance(value, scene.ConicGradient)

    def stop(s):
        if s.at is None:
            return color(s.color)
        return f"{color(s.color)} {s.at.pct * 100}%" if conic else f"{color(s.color)} {size(s.at)}"

    stops = ",".join(stop(s) for s in value.stops)
    if isinstance(value, scene.LinearGradient):
        return f"{prefix}linear-gradient({value.angle}deg,{stops})"
    at = f"at {size(value.center[0])} {size(value.center[1])}"
    if conic:
        return f"{prefix}conic-gradient(from {value.angle}deg {at},{stops})"
    shape = "circle" if value.circle else "ellipse"
    if value.size is not None:
        shape += " " + " ".join(size(v) for v in value.size[: 1 if value.circle else 2])
    return f"{prefix}radial-gradient({shape} {at},{stops})"


def background(fills) -> str:
    images = [f if isinstance(f, scene.ImageFill) else scene.ImageFill(f) for f in reversed(fills)]
    repeat = {(True, True): "repeat", (True, False): "repeat-x", (False, True): "repeat-y", (False, False): "no-repeat"}

    def tile(f):
        if f.size is None:
            return "auto"
        return " ".join("100%" if v is None else size(v) for v in f.size)

    return (
        f"background-image:{','.join(paint(f.paint) for f in images)};"
        f"background-size:{','.join(tile(f) for f in images)};"
        f"background-position:{','.join(f'{size(f.position[0])} {size(f.position[1])}' for f in images)};"
        f"background-repeat:{','.join(repeat[f.repeat_x, f.repeat_y] for f in images)};"
    )


def filters(items) -> str:
    out = []
    for f in items:
        if isinstance(f, scene.Blur):
            out.append(f"blur({size(f.sigma)})")
        elif isinstance(f, scene.DropShadow):
            out.append(f"drop-shadow({size(f.x)} {size(f.y)} {size(f.sigma)} {color(f.color)})")
        elif isinstance(f, scene.HueRotate):
            out.append(f"hue-rotate({f.degrees}deg)")
        else:
            out.append(f"{type(f).__name__.lower()}({f.amount})")
    return f"filter:{' '.join(out)};" if out else ""


def transform(ops) -> str:
    out = []
    for op in ops:
        if isinstance(op, scene.Translate):
            out.append(f"translate({size(op.x)},{size(op.y)})")
        elif isinstance(op, scene.Scale):
            out.append(f"scale({op.x},{op.y})")
        elif isinstance(op, scene.Skew):
            out.append(f"skew({op.x_degrees}deg,{op.y_degrees}deg)")
        elif isinstance(op, scene.Perspective):
            out.append(f"perspective({size(op.distance)})")
        else:
            out.append(f"{type(op).__name__[0].lower()}{type(op).__name__[1:]}({op.degrees}deg)")
    return f"transform:{' '.join(out)};" if out else ""


def polygon(points) -> str:
    if not points:
        return ""
    return "clip-path:polygon(" + ",".join(f"{size(x)} {size(y)}" for x, y in points) + ");"


def insets(name: str, value) -> str:
    return f"{name}:{value.top}em {value.right}em {value.bottom}em {value.left}em;"


def glyph(layer, spec, char: str) -> str:
    style = []
    if layer.padding is None:
        style.append("display:inline-block;" + insets("padding", spec.letter_padding)
                     + insets("margin", spec.letter_margin))
        if layer.z or layer.offset != (0.0, 0.0):
            style.append(f"position:relative;left:{layer.offset[0]}em;top:{layer.offset[1]}em;")
    else:
        style.append(f"position:absolute;left:{layer.offset[0]}em;top:{layer.offset[1]}em;"
                     + insets("padding", layer.padding))
    if layer.z:
        style.append(f"z-index:{layer.z};")
    solid = len(layer.fills) == 1 and not is_dataclass(layer.fills[0])
    if solid:
        style.append(f"color:{color(layer.fills[0])};")
    else:
        style.append("color:transparent;")
        if layer.fills:
            style.append(background(layer.fills) + "-webkit-background-clip:text;background-clip:text;")
    if layer.outline:
        style.append(f"-webkit-text-stroke:{size(layer.outline.width)} {color(layer.outline.color)};")
        if layer.outline.under_fill:
            style.append("paint-order:stroke fill;")
    if layer.shadows:
        style.append("text-shadow:" + ",".join(
            f"{size(s.x)} {size(s.y)} {size(s.blur)} {color(s.color)}" for s in reversed(layer.shadows)) + ";")
    if layer.opacity < 1:
        style.append(f"opacity:{layer.opacity};")
    style.append(filters(layer.filters) + transform(layer.transform) + polygon(layer.clip))
    return f'<span style="{"".join(style)}">{char}</span>'


def box(spec) -> str:
    def auto(value):
        return "auto" if value is None else size(value)

    style = [
        "position:absolute;box-sizing:border-box;", f"z-index:{spec.z};" if spec.z else "",
        f"top:{auto(spec.top)};right:{auto(spec.right)};bottom:{auto(spec.bottom)};left:{auto(spec.left)};",
        f"width:{auto(spec.width)};height:{auto(spec.height)};",
    ]
    if spec.fills:
        style.append(background(spec.fills))
    sides = spec.border if isinstance(spec.border, tuple) else (spec.border,) * 4
    for side, border in zip(("top", "right", "bottom", "left"), sides):
        if border:
            line_style = "dashed" if border.dashed else "solid"
            style.append(f"border-{side}:{size(border.width)} {line_style} {color(border.color)};")
    radius = spec.radius if isinstance(spec.radius, tuple) else (spec.radius,) * 4
    for corner, value in zip(("top-left", "top-right", "bottom-right", "bottom-left"), radius):
        style.append(f"border-{corner}-radius:{size(value)};")
    if spec.shadows:
        style.append("box-shadow:" + ",".join(
            f"{'inset ' if s.inset else ''}{size(s.x)} {size(s.y)} {size(s.blur)} {size(s.spread)} {color(s.color)}"
            for s in reversed(spec.shadows)) + ";")
    if spec.mask:
        style.append(f"mask-image:{','.join(paint(m) for m in spec.mask)};mask-composite:intersect;")
    if spec.opacity < 1:
        style.append(f"opacity:{spec.opacity};")
    if spec.backdrop_blur:
        style.append(f"backdrop-filter:blur({size(spec.backdrop_blur)});")
    style.append(filters(spec.filters) + transform(spec.transform) + polygon(spec.clip))
    return f'<span style="{"".join(style)}">{"".join(box(c) for c in spec.children)}</span>'


def line(spec, case: Case) -> str:
    level, css = (case.unit[0], case.unit[2]) if case.unit else (None, "")

    def unit(kind: str) -> str:
        return css if level == kind else ""

    words = spec.text.split(" ")
    out = []
    for w, word in enumerate(words):
        layers, alt = spec.layers, spec.alt_layers
        if w == len(words) - 1 and spec.last_word_layers is not None:
            layers, alt = spec.last_word_layers, spec.alt_last_word_layers
        if case.mix and alt is not None:
            layers = mixed(layers, alt, case.mix)
        letters = "".join(
            f'<span class=c style="{unit("letter")}"><span class=b>{"".join(glyph(layer, spec, c) for layer in layers)}'
            "</span></span>" for c in word
        )
        out.append(f'<span class=w style="{unit("word")}">{letters}</span>')
    font = (
        f"font-family:'{spec.font_id}';font-size:{spec.size * case.size_px}px;line-height:{spec.line_height};"
        f"letter-spacing:{spec.letter_spacing}em;margin:{spec.margin_top}em auto 0;"
    )
    padding, moved = insets("padding", spec.padding), transform(spec.transform)
    boxes = "".join(box(b) for b in spec.boxes)
    text = f'{boxes}<span class=tx style="{filters(spec.filters)}">{" ".join(out)}</span>'
    if unit("line") and moved:
        # An animated line is an element INSIDE the transformed one: two boxes of the same size.
        return f'<div class=l style="{font}{moved}"><div class=u style="{padding}{unit("line")}">{text}</div></div>'
    return f'<div class=l style="{font}{padding}{moved}{unit("line")}">{text}</div>'


def cell(name: str, case: Case, x: int, y: int) -> str:
    under = BACKDROP
    if case.striped:
        under = "repeating-linear-gradient(90deg,#d03040 0 12px,#2040a0 12px 24px)"
    lines = "".join(line(spec, case) for spec in case.lines)
    return (
        f'<div class=cell data-name="{name}" style="left:{x}px;top:{y}px;background:{under}">'
        f"<div class=t>{lines}</div></div>"
    )


STYLE = f"""
body{{margin:0}} span,div{{font-weight:inherit}}
.cell{{position:absolute;width:{WIDTH}px;height:{HEIGHT}px;overflow:hidden;display:flex;align-items:center;
justify-content:center;isolation:isolate}}
.t{{position:relative;isolation:isolate;flex:none}}
.u{{position:relative}}
.l{{display:block;position:relative;width:fit-content;white-space:nowrap;text-rendering:geometricPrecision}}
.tx,.w,.c,.b{{display:inline-block}} .b{{position:relative}}
"""
