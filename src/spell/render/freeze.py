"""Hashable projections of model values, for the cache keys."""

from dataclasses import fields, is_dataclass

from spell.render.animation import frame_memo, read
from spell.scene import Keyframe
from spell.scene.stack import TitleLine

# Most values of a model are these: returned as they are, before any other test.
_PLAIN = frozenset({float, int, str, bool, type(None)})


def _record(value) -> tuple:
    return (type(value).__name__, tuple((field.name, freeze(getattr(value, field.name))) for field in fields(value)))


def freeze(value):
    """Return a HASHABLE projection of a model value, without modifying it.

    Dataclasses here are MUTABLE (not hashable; `frozen=True` would forbid the front
    end from setting them): each becomes a (type name, fields) tuple, structure AND
    values, never identity; lists, tuples, dicts likewise. A `Style` decides colours,
    so it MUST enter the key.
    """
    if type(value) in _PLAIN:
        return value
    memo = frame_memo() if isinstance(value, TitleLine) else None
    if memo is not None:
        # The largest part of a stacked title's key, asked for twice in a frame.
        if id(value) not in memo:
            memo[id(value)] = _record(value)
        return memo[id(value)]
    if is_dataclass(value) and not isinstance(value, type):
        return _record(value)
    if isinstance(value, dict):
        return ("dict", tuple((dict_key, freeze(dict_value)) for dict_key, dict_value in sorted(value.items())))
    if isinstance(value, list) and value and isinstance(value[0], Keyframe):
        # A baked track is long: frozen once, not at every frame.
        track = read(value)
        if "key" not in track.derived:
            track.derived["key"] = Hashed(tuple(freeze(item) for item in value))
        return track.derived["key"]
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


class Hashed:
    """A long key part that computes its hash once."""

    __slots__ = ("_hash", "value")

    def __init__(self, value: tuple) -> None:
        self.value, self._hash = value, hash(value)

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other) -> bool:
        return self is other or isinstance(other, Hashed) and self.value == other.value
