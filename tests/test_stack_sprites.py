"""A letter that only moves, turns, scales or fades is painted once and its picture placed.

The reference is the same title painted as vectors at every frame (`stack.SPRITE_BYTES = 0`), with the
thresholds of the Chrome oracle: at most 1 % of the union of both inks differs by more than 32/255
once blurred by 1.5 px.
"""

import math
import os

import numpy as np
import pytest
import skia

from spell.render import cache, stack
from spell.render.compositor import render_frame
from spell.scene import (
    Blur,
    GlyphLayer,
    Keyframe,
    Layer,
    LinearGradient,
    Outline,
    RangeSelector,
    Scene,
    StackedTitleContent,
    Stop,
    TextAnimator,
    TextShadow,
    TitleLine,
)
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts
from tests.stack_css.render import blurred

W, H = 800, 400


@pytest.fixture(autouse=True)
def fonts():
    if os.environ.get("SPELL_FONTS_DIR"):
        set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    cache.cache().clear()
    stack.sprites().clear()


def _layers(color="#f4f1e8"):
    ring = [TextShadow(.07 * math.cos(i * math.pi / 4), .07 * math.sin(i * math.pi / 4), 0, "#102030")
            for i in range(8)]
    return [
        GlyphLayer(fills=[color], shadows=ring, z=-1),
        GlyphLayer(fills=[LinearGradient([Stop(color), Stop("#f08020")])], outline=Outline(.03, "#401060")),
    ]


def _layer(*animators, line=None) -> Layer:
    line = line or TitleLine("Wavy Jog", "anton", _layers())
    content = StackedTitleContent([line], 30.0, animators=list(animators))
    return Layer("t", "title", 1, 0, 9, 0, 0, 100, 100, content)


def _animator(unit="char", stagger=0.0, **tracks) -> TextAnimator:
    keys = {k: [Keyframe(*key) for key in (v if isinstance(v, list) else [(0, v)])] for k, v in tracks.items()}
    return TextAnimator(RangeSelector(unit), keys, stagger=stagger, box="box")


def _frame(layer, t=0.0) -> np.ndarray:
    return render_frame(Scene(W, H, 30, 9.0, [layer]), t).toarray(colorType=skia.kRGBA_8888_ColorType).astype(int)


def _direct(monkeypatch, layer, t=0.0) -> np.ndarray:
    with monkeypatch.context() as patched:
        patched.setattr(stack, "SPRITE_BYTES", 0)
        cache.cache().clear()
        return _frame(layer, t)


def _share(got, want) -> float:
    # The scene is black where the title paints nothing.
    ink = (got[..., :3].max(axis=2) > 8) | (want[..., :3].max(axis=2) > 8)
    return float((np.abs(blurred(got) - blurred(want)).max(axis=2)[ink] > 32).mean())


def _sharpness(image) -> float:
    """Return the mean step between neighbouring pixels of the ink: it falls when edges blur."""
    ink = (image[..., :3].max(axis=2) > 8).sum()
    return float(np.abs(np.diff(image[..., :3], axis=1)).sum() / max(1, ink))


MOVES = {
    "fraction of a pixel": {"dx": 10.5, "dy": -3.25},
    "enlarged": {"scale_x": 1.73, "scale_y": 1.73},
    "shrunk": {"scale_x": .37, "scale_y": .37},
    "turned": {"rotation": 17},
    "faded": {"opacity": .4},
    "tilted": {"rotate_y": 35, "perspective": 600},
    "filtered": {"blur": 2, "hue_rotate": 40, "shadow_x": 6, "shadow_opacity": 1},
}


@needs_fonts
@pytest.mark.parametrize("unit", ["char", "line"])
@pytest.mark.parametrize("move", MOVES)
def test_a_placed_picture_looks_like_the_vectors(monkeypatch, move, unit):
    layer = _layer(_animator(unit, **MOVES[move]))
    got, want = _frame(layer), _direct(monkeypatch, layer)
    assert want[..., 3].max() > 0 and _share(got, want) <= 0.01
    assert _sharpness(got) >= 0.9 * _sharpness(want)


@needs_fonts
def test_an_unmoved_letter_is_the_vectors_picture(monkeypatch):
    """Up to the rounding of compositing the letter's layers on their own first."""
    layer = _layer(_animator(dy=[(0, 0)]))
    assert np.abs(_frame(layer) - _direct(monkeypatch, layer)).max() <= 2


@needs_fonts
def test_a_moving_letter_is_painted_once():
    layer = _layer(_animator(stagger=.1, dy=[(0, 40), (1, 0)], rotation=[(0, 20), (1, 0)]))
    frames = [_frame(layer, k / 10) for k in range(5)]
    # Seven letters, each with its shadows below (z = -1) and its face.
    assert stack.sprites().painted == 14
    assert not np.array_equal(frames[0], frames[4])


@needs_fonts
def test_a_growing_letter_is_painted_again_but_not_at_every_frame(monkeypatch):
    scale = [(0, 1.0), (1, 3.0)]
    layer = _layer(_animator(scale_x=scale, scale_y=scale))
    for k in range(31):
        _frame(layer, k / 30)
    assert 14 * 3 <= stack.sprites().painted <= 14 * 9
    assert _sharpness(_frame(layer, 1.0)) >= 0.9 * _sharpness(_direct(monkeypatch, layer, 1.0))


@needs_fonts
def test_each_colour_of_a_mix_has_its_own_picture(monkeypatch):
    line = TitleLine("Wavy Jog", "anton", _layers(), alt_layers=_layers("#2060e0"))
    layer = _layer(_animator(color_mix=[(0, 0), (1, 1)]), line=line)
    for t in (0.0, 0.5, 1.0, 0.5):
        assert _share(_frame(layer, t), _direct(monkeypatch, layer, t)) <= 0.01


@needs_fonts
def test_pictures_stay_within_their_budget(monkeypatch):
    monkeypatch.setattr(stack, "SPRITE_BYTES", 200_000)
    layer = _layer(_animator(dy=[(0, 40), (1, 0)]))
    for k in range(4):
        _frame(layer, k / 10)
        assert 0 < stack.sprites().nbytes <= 200_000
    assert stack.sprites().painted > 14


@needs_fonts
def test_a_changed_title_does_not_reuse_a_picture():
    animator = _animator(dy=[(0, 40), (1, 0)])
    first = _frame(_layer(animator), .5)
    other = _frame(_layer(animator, line=TitleLine("Wavy Jog", "anton", _layers("#20e060"))), .5)
    assert not np.array_equal(first, other)


@needs_fonts
def test_a_filtered_layer_under_its_letter_keeps_its_picture(monkeypatch):
    under = GlyphLayer(fills=["#e04040"], filters=[Blur(.05)], offset=(.1, .1), z=-1)
    line = TitleLine("Wavy Jog", "anton", [under, GlyphLayer(fills=["#ffffff"])])
    layer = _layer(_animator(rotation=12), line=line)
    assert _share(_frame(layer), _direct(monkeypatch, layer)) <= 0.01
