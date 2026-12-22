"""Renders running in several threads share the caches of one process.

Both caches and the track memory are given budgets of a few entries and dictionaries that
hand the interpreter to another thread inside every operation: a read or a write left outside
its lock then meets an eviction, or loses a count.
"""

import hashlib
import os
import sys
import time
from collections import OrderedDict
from threading import Thread
from types import SimpleNamespace

import pytest

from spell.render import animation, cache, stack
from spell.render.compositor import render_frame
from spell.scene import (
    GlyphLayer,
    Keyframe,
    Layer,
    RangeSelector,
    Scene,
    StackedTitleContent,
    TextAnimator,
    TitleLine,
)
from spell.text.registry import set_fonts_dir
from tests.font_guard import needs_fonts

pytestmark = needs_fonts

_ROUNDS = 6
_TIMES = (0.1, 0.3, 0.5)


@pytest.fixture(autouse=True)
def fine_switching():
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(interval)


class _Yielding:
    """Mixin: another thread runs in the middle of every operation."""

    def get(self, *args):
        value = super().get(*args)
        time.sleep(1e-5)
        return value

    def pop(self, *args):
        time.sleep(1e-5)
        return super().pop(*args)

    def popitem(self, *args, **kwargs):
        time.sleep(1e-5)
        return super().popitem(*args, **kwargs)

    def move_to_end(self, *args, **kwargs):
        time.sleep(1e-5)
        return super().move_to_end(*args, **kwargs)


class _Entries(_Yielding, OrderedDict):
    pass


class _Counts(_Yielding, dict):
    pass


def _title(line: str, animated: bool = True) -> Layer:
    rise = TextAnimator(
        RangeSelector("char"), {"dy": [Keyframe(0.0, 30.0), Keyframe(0.4, 0.0)],
                                "opacity": [Keyframe(0.0, 0.0), Keyframe(0.2, 1.0)]},
        stagger=0.05, box="box")
    content = StackedTitleContent(
        [TitleLine(line, "anton", [GlyphLayer(fills=["#f4f1e8"])])], 12.0, animators=[rise] if animated else [])
    return Layer(line, "title", 1, 0.0, 2.0, 270.0, 300.0, 500.0, 200.0, content)


def _scenes() -> list:
    # Every scene carries the first two titles, so that two threads miss the same key together.
    return [Scene(540, 960, 30, 2.0, [_title("SHARED"), _title("STILL", False), _title(word)])
            for word in ("NORTH", "SOUTH", "EAST", "WEST")]


def _frames(scene: Scene) -> list:
    # Digests: pytest explaining the difference of two raw frames would exhaust the memory.
    return [hashlib.sha256(render_frame(scene, t).tobytes()).hexdigest() for t in _TIMES]


def _hammer(work) -> None:
    """Run `work(thread, turn)` in four threads and re-raise the first failure."""
    failures: list = []

    def run(thread: int) -> None:
        try:
            for turn in range(300):
                work(thread, turn)
        except BaseException as error:  # a thread's failure must reach the test
            failures.append(error)

    threads = [Thread(target=run, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures


class _Image:
    def width(self) -> int:
        return 10

    def height(self) -> int:
        return 10


# Painting a title takes milliseconds, so renders seldom meet inside a cache: these two do nothing else.
def test_raster_cache_under_contention():
    shared = cache.RasterCache(max_entries=3)
    shared._entries, shared.calls, shared.hits = _Entries(), _Counts(), _Counts()
    raster = SimpleNamespace(image=_Image())

    def work(thread: int, turn: int) -> None:
        key = ((thread + turn) // 2 % 5,)
        shared.note_call("title")
        if shared.lookup(key, "title") is None:
            shared.store(key, raster, "title")

    _hammer(work)
    assert shared.calls["title"] == 4 * 300
    assert shared.nbytes == sum(size for _, size in shared._entries.values())
    assert len(shared) <= 3


def test_letter_pictures_under_contention(monkeypatch):
    monkeypatch.setattr(stack, "SPRITE_BYTES", 3 * 400)
    sprites = stack._Sprites()
    sprites.entries = _Entries()

    def work(thread: int, turn: int) -> None:
        key = (thread + turn) // 2 % 5
        if sprites.get(key) is None:
            sprites.put(key, _Image())

    _hammer(work)
    assert sprites.nbytes == 400 * len(sprites.entries) <= 3 * 400


class _WrittenWhileCleared(OrderedDict):
    """Another thread writes between the emptying and the reset of the byte count."""

    write = None

    def clear(self):
        super().clear()
        self.writer = Thread(target=self.write)
        self.writer.start()
        self.writer.join(0.05)  # it waits for the lock, so this times out


def test_a_write_during_a_clear_is_counted():
    shared, sprites = cache.RasterCache(), stack._Sprites()
    shared._entries, sprites.entries = _WrittenWhileCleared(), _WrittenWhileCleared()
    shared._entries.write = lambda: shared.store(("key",), SimpleNamespace(image=_Image()), "title")
    sprites.entries.write = lambda: sprites.put("key", _Image())
    for held, entries in ((shared, shared._entries), (sprites, sprites.entries)):
        held.clear()
        entries.writer.join()
        assert len(entries) == 1
        assert held.nbytes == 400


@pytest.fixture
def crowded(monkeypatch, fine_switching):
    set_fonts_dir(os.environ["SPELL_FONTS_DIR"])
    shared, sprites = cache.cache(), stack.sprites()
    shared.clear()
    sprites.clear()
    scenes = _scenes()
    alone = [_frames(scene) for scene in scenes]
    shared.clear()
    sprites.clear()
    monkeypatch.setattr(shared, "_entries", _Entries())
    monkeypatch.setattr(shared, "calls", _Counts())
    monkeypatch.setattr(shared, "hits", _Counts())
    monkeypatch.setattr(shared, "max_entries", 2)
    monkeypatch.setattr(sprites, "entries", _Entries())
    monkeypatch.setattr(stack, "SPRITE_BYTES", 40_000)
    monkeypatch.setattr(animation, "_tracks", _Entries())
    monkeypatch.setattr(animation, "_MAX_TRACKS", 2)
    yield scenes, alone
    shared.clear()
    sprites.clear()


def test_four_threads_render_what_each_renders_alone(crowded):
    scenes, alone = crowded
    failures: list = []

    def run(scene: Scene, expected: list) -> None:
        try:
            for _ in range(_ROUNDS):
                assert _frames(scene) == expected
        except BaseException as error:  # a thread's failure must reach the test
            failures.append(error)

    threads = [Thread(target=run, args=pair) for pair in zip(scenes, alone)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    shared, sprites = cache.cache(), stack.sprites()
    assert not failures
    assert sum(shared.calls.values()) == len(scenes) * _ROUNDS * len(_TIMES) * 3
    assert sum(shared.hits.values()) > 0
    assert shared.nbytes == sum(size for _, size in shared._entries.values())
    assert len(shared) <= 2
    assert sprites.painted > len(sprites.entries)  # pictures were evicted
    assert sprites.nbytes == sum(i.width() * i.height() * 4 for i in sprites.entries.values())
    assert sprites.nbytes <= 40_000
