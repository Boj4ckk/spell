"""Rasterization cache: do not redraw what has not changed.

`render_frame` rasterizes every active layer every frame: a static 2 s title is
redrawn 60 times identically. This layer sits in FRONT of `rasterize`, keeps the
image keyed by everything that determines its pixels, and reserves it while the
key holds.

The cache is a CONTRACT, not an optimization: if two distinct states can yield
the same key the wrong image is shown and nothing raises. The key must be
EXHAUSTIVE: every field that can change a pixel enters the key (see `_token`) or
is documented as unable to.

Bounded in ENTRIES and BYTES with LRU eviction (2 min at 30 fps with 10 layers is
36,000 rasterizations). `functools.lru_cache` bounds entry count, never memory (a
full frame is 8.3 MB, a title a few hundred KB), and cannot be disabled or report
hit rates per content type.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import fields, is_dataclass
from typing import Dict, Optional, Tuple

from spell.io.decoder import image_decoder
from spell.render.rasterizer import (
    _active_span,
    _caret_state,
    background_transform,
    rasterize,
)
from spell.render.stack import animated_state
from spell.scene import (
    GroupContent,
    ImageContent,
    Layer,
    Raster,
    SolidContent,
    StackedTitleContent,
    VideoContent,
)

# Cache bounds, declared here only. 64 ENTRIES: a real edit has a handful of layers, mostly static;
# survive several dozen distinct layers without evicting live ones. 256 MB in BYTES: a full 1080x1920
# frame is 8.3 MB, so about 30 full-frame layers fit, well above what a composite keeps alive at once
# and far below the 7.4 GB an unbounded render would reach.
MAX_ENTRIES = 64
MAX_MEGABYTES = 256

# A Skia RGBA image (`kN32`, 8 bits per channel): 4 bytes per pixel, the only conversion eviction needs.
BYTES_PER_PIXEL = 4


def _image_bytes(image) -> int:
    """Return an image's memory weight in bytes, which is what eviction counts."""
    return image.width() * image.height() * BYTES_PER_PIXEL


def _freeze(value):
    """Return a HASHABLE projection of a model value, without modifying it.

    Dataclasses here are MUTABLE (not hashable; `frozen=True` would forbid the front
    end from setting them): each becomes a (type name, fields) tuple, structure AND
    values, never identity; lists, tuples, dicts likewise. A `Style` decides colours,
    so it MUST enter the key.
    """
    if is_dataclass(value) and not isinstance(value, type):
        return (type(value).__name__, tuple(
            (field.name, _freeze(getattr(value, field.name)))
            for field in fields(value)
        ))
    if isinstance(value, dict):
        return ("dict", tuple((dict_key, _freeze(dict_value)) for dict_key, dict_value in sorted(value.items())))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _geometry(scene_w: float, scene_h: float, scale: float, layer: Layer) -> tuple:
    """Return the PIXEL geometry that fixes the rasterized surface size.

    Replays `rasterize`'s computation (scene times `scale`, rounded, then the layer
    box). The RAW `scale` is in the key too: distinct (scene, scale) pairs can round
    alike, but `rasterize` stamps the RAW `scale` and the composite divides by it.
    """
    return (
        round(scene_w * scale),
        round(scene_h * scale),
        scale,
        layer.width,
        layer.height,
    )


def _classify(layer: Layer) -> str:
    """Return the content type, used for hit rates only, never for the key.

    The type changes no pixel; it lets hit rates be read PER KIND (a static title
    must hit, video must not).
    """
    content = layer.content
    if isinstance(content, ImageContent):
        return "image_animated" if image_decoder(content.path).animated else "image_static"
    if isinstance(content, VideoContent):
        return "video"
    if isinstance(content, GroupContent):
        return "group"
    if isinstance(content, SolidContent):
        return "solid"
    if isinstance(content, StackedTitleContent):
        return "title_stacked"
    if content.animators:
        return "title_animated"
    if content.words and content.active_style is not None:
        return "title_karaoke"
    return "title_static"


def _token(
    layer: Layer, scene_w: float, scene_h: float, t: float, scale: float
) -> Optional[tuple]:
    """Return a layer's content key, or `None` when it must NOT be cached.

    In the key: the whole frozen `content` (`_freeze`); the karaoke ACTIVE WORD span
    at `t` (`_active_span`) and the CARET STATE (`_caret_state`), the only time
    dependencies of a title without animators (same calls as the rasterizer), plus the
    BACKGROUND TRANSFORM at `t` (`background_transform`); pixel
    geometry (`_geometry`).

    Excluded: `x`, `y`, `z`, `transform`, `animation`, `opacity`, `blend`,
    `color_key` (applied by the composite AFTER `rasterize`, in matrix or paint:
    layers differing only by blend mode share an entry; keying them would waste cache
    and omitting them is a bug only if keying moves into the rasterizer); `start`
    (feeds `elapsed`, read only by text animators, which are not cached); `end`, `id`,
    `kind` (no effect on pixels).

    `None` when pixels change every frame (the key would never hit and an error
    would show stale pixels): VIDEO (every decoded frame differs); GROUPS (not
    rasterized, children are, each with its own key; also a cyclic group would loop
    `_freeze` forever); ANIMATED TITLES (pixels depend on `elapsed`). Karaoke stays
    cacheable: pixels change only with the active word, which is in the key.
    """
    content = layer.content
    if isinstance(content, ImageContent):
        # An image is neither "static" nor "animated" to the cache: it is one image per shown INDEX, and the
        # index suffices. The key carries the index the decoder returns at this instant (same call as the
        # rasterizer, `index_for`), like `_active_span` for karaoke. A still is the ideal case: its index is
        # always 0, so the key never moves and every frame hits.
        return (
            _freeze(content),
            image_decoder(content.path).index_for(t - layer.start, content.loop),
            _geometry(scene_w, scene_h, scale, layer),
        )
    if isinstance(content, (VideoContent, GroupContent)):
        return None
    if isinstance(content, SolidContent):
        # A solid depends on NEITHER time nor text: its `Style` and geometry decide every pixel. The most
        # favourable case: the key never moves, so every frame hits.
        return (_freeze(content), _geometry(scene_w, scene_h, scale, layer))
    if isinstance(content, StackedTitleContent):
        # The clock reaches the pixels only through the values it resolves to, so they enter the key: an
        # entrance that has settled, or a unit holding still, is served without being painted again.
        return (
            _freeze(content),
            _freeze(animated_state(content, t - layer.start)),
            _geometry(scene_w, scene_h, scale, layer),
        )
    if content.animators:
        return None
    return (
        _freeze(content),
        _active_span(content, t),
        # The caret MOVES and BLINKS: its pixels depend on the rendered instant, so its state enters the key
        # (same call as the rasterizer's `_caret_state`; a key ignoring it would serve a lagging cursor, never
        # raising). The state is the unit CROSSED, not the raw fraction, because the caret snaps: two instants
        # showing the same cursor must share a key or the cache would not help while typing. `_freeze` because
        # the state holds a mutable `Transform`; forgetting it raises on the first frame.
        _freeze(_caret_state(content, t - layer.start)) if content.caret else None,
        # An animated background paints differently at each instant, so its resolved transform enters the key
        # (same call as the rasterizer). The transform, not the raw time: instants where the animation holds
        # still share an entry, and a static background keeps a constant key.
        _freeze(background_transform(content.background, t - layer.start)) if content.background else None,
        _geometry(scene_w, scene_h, scale, layer),
    )


class RasterCache:
    """LRU cache bounded in entries AND bytes; the stricter bound wins.

    Insertion order is usage order (`move_to_end` on read, oldest popped on eviction).
    An entry cap ignores that one full frame is 8.3 MB; a byte cap does not limit
    reference count.
    """

    def __init__(
        self,
        max_entries: int = MAX_ENTRIES,
        max_bytes: int = MAX_MEGABYTES * 1024 * 1024,
    ) -> None:
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries: "OrderedDict[tuple, Tuple[Raster, int]]" = OrderedDict()
        self._bytes = 0
        # Per-content-type counters: the only way to prove the cache SERVES, and where it does not.
        self.calls: Dict[str, int] = {}
        self.hits: Dict[str, int] = {}

    def note_call(self, label: str) -> None:
        """Count a request even if uncached: the denominator of the hit rate."""
        self.calls[label] = self.calls.get(label, 0) + 1

    def lookup(self, token: tuple, label: str) -> Optional[Raster]:
        """Return the image of a key already seen, or `None`; counts a hit when found."""
        entry = self._entries.get(token)
        if entry is None:
            return None
        self._entries.move_to_end(token)
        self.hits[label] = self.hits.get(label, 0) + 1
        return entry[0]

    def store(self, token: tuple, raster: Raster, label: str) -> None:
        """Retain a fresh image; one heavier than the byte bound is skipped (it would evict everything)."""
        nbytes = _image_bytes(raster.image)
        if nbytes > self.max_bytes:
            return
        self._entries[token] = (raster, nbytes)
        self._bytes += nbytes
        self._evict()

    def _evict(self) -> None:
        while self._bytes > self.max_bytes or len(self._entries) > self.max_entries:
            _, (_, nbytes) = self._entries.popitem(last=False)
            self._bytes -= nbytes

    def clear(self) -> None:
        self._entries.clear()
        self._bytes = 0

    def report(self) -> list:
        """Return `(label, calls, hits, rate)` per content type."""
        return [
            (label, self.calls[label], self.hits.get(label, 0),
             self.hits.get(label, 0) / self.calls[label])
            for label in sorted(self.calls)
        ]

    @property
    def nbytes(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._entries)


# One cache per process: a render fills it, a render empties it. Global state is
# assumed: the compositor is already a de facto singleton.
_CACHE = RasterCache()

# ACTIVE by default; the environment can switch it off so the bit-exact check stays replayable.
_ENABLED = os.environ.get("RASTER_CACHE", "1") != "0"


def set_enabled(value: bool) -> None:
    """Enable or disable the cache (the before/after check lever)."""
    global _ENABLED
    _ENABLED = bool(value)


def is_enabled() -> bool:
    return _ENABLED


def cache() -> RasterCache:
    """Return the shared cache, for checks to read size and rates."""
    return _CACHE


def rasterize_cached(
    layer: Layer, scene_w: int, scene_h: int, t: float = 0.0, scale: float = 1.0
) -> Raster:
    """Return `rasterize(...)`, served from the cache when its key was seen.

    The direct path is unchanged: when the key is `None` (disabled, video, group,
    animated title) `rasterize` is called and its result returned as is. The cache
    is a shortcut, never a second truth.
    """
    label = _classify(layer)
    _CACHE.note_call(label)
    token = _token(layer, scene_w, scene_h, t, scale) if _ENABLED else None
    if token is not None:
        cached = _CACHE.lookup(token, label)
        if cached is not None:
            return cached
    raster = rasterize(layer, scene_w, scene_h, t, scale)
    if token is not None:
        _CACHE.store(token, raster, label)
    return raster
