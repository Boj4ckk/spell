"""The engine's picture of a case, and the measures that compare it with Chrome's."""

import numpy as np
import skia

from spell.render.compositor import render_frame
from spell.scene import (
    Keyframe,
    Layer,
    RangeSelector,
    Scene,
    SolidContent,
    SolidFill,
    StackedTitleContent,
    Style,
    TextAnimator,
)
from tests.stack_css.cases import BACKDROP, HEIGHT, WIDTH, Case

UNITS = {"letter": "char", "word": "word", "line": "line"}
RGBA = skia.kRGBA_8888_ColorType


def content(case: Case) -> StackedTitleContent:
    animators = []
    if case.unit:
        level, values, _ = case.unit
        for one in values if isinstance(values, list) else [values]:
            tracks = {name: [Keyframe(0.0, value)] for name, value in one.items()}
            animators.append(TextAnimator(RangeSelector(unit=UNITS[level]), tracks=tracks, box="box"))
    if case.mix:
        animators.append(TextAnimator(RangeSelector(unit="line"), tracks={"color_mix": [Keyframe(0.0, case.mix)]}))
    return StackedTitleContent(case.lines, case.size_px / HEIGHT * 100, animators=animators)


def layer(case: Case, **kwargs) -> Layer:
    return Layer(id="t", kind="title", z=1, start=0.0, end=4.0, x=0.0, y=0.0, width=100.0, height=100.0,
                 content=content(case), **kwargs)


def backdrop(case: Case) -> list[Layer]:
    def solid(z, x, w, color):
        return Layer(id=f"b{z}", kind="solid", z=z, start=0.0, end=4.0, x=x, y=0.0, width=w, height=100.0,
                     content=SolidContent(Style(SolidFill(color))))

    if not case.striped:
        return [solid(-100, 0.0, 100.0, BACKDROP)]
    return [solid(i - 100, i * 12 / WIDTH * 100, 12 / WIDTH * 100, "#d03040" if i % 2 == 0 else "#2040a0")
            for i in range(WIDTH // 12)]


def render(case: Case, t: float = 0.0, **kwargs) -> np.ndarray:
    scene = Scene(WIDTH, HEIGHT, 30, 4.0, [*backdrop(case), layer(case, **kwargs)])
    return render_frame(scene, t).toarray(colorType=RGBA)[..., :3].astype(int)


def under(case: Case) -> np.ndarray:
    scene = Scene(WIDTH, HEIGHT, 30, 4.0, backdrop(case))
    return render_frame(scene, 0.0).toarray(colorType=RGBA)[..., :3].astype(int)


def blurred(image: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(-5, 6)
    kernel = np.exp(-x * x / (2 * sigma * sigma))
    kernel /= kernel.sum()
    out = image.astype(float)
    for axis in (0, 1):
        pad = [(5, 5) if a == axis else (0, 0) for a in range(3)]
        padded = np.pad(out, pad, mode="edge")
        out = sum(w * np.take(padded, range(i, i + out.shape[axis]), axis=axis) for i, w in enumerate(kernel))
    return out


def mismatch(case: Case, got: np.ndarray, want: np.ndarray) -> float:
    """Return the share of the union of both inks that differs by more than 32/255 once blurred."""
    ground = under(case)
    ink = (np.abs(got - ground).max(axis=2) > 8) | (np.abs(want - ground).max(axis=2) > 8)
    wrong = np.abs(blurred(got) - blurred(want)).max(axis=2) > 32
    return float((wrong & ink).sum() / max(1, ink.sum()))


def _flat(image: np.ndarray, radius: int = 2) -> np.ndarray:
    """Return the pixels whose neighbourhood is one flat colour or a gentle gradient."""
    size = 2 * radius + 1
    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size), axis=(0, 1))
    return (windows.max(axis=(3, 4)) - windows.min(axis=(3, 4))).max(axis=2) <= 8


def interior_error(case: Case, got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Return the per pixel colour errors inside the flat parts of the ink."""
    inside = _flat(got) & _flat(want) & (np.abs(want - under(case)).max(axis=2) > 8)
    return np.abs(got - want).max(axis=2)[inside]
