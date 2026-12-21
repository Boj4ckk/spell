"""A keyframe track is read once, however long, and read again as soon as it changes."""

import pytest

from spell.render import animation, rasterizer
from spell.render.cache import _freeze
from spell.scene import Keyframe


def _track(n: int = 5) -> list:
    return [Keyframe(float(i), float(i % 3)) for i in reversed(range(n))]


@pytest.fixture
def built(monkeypatch):
    """Count the readings from scratch."""
    count, build = [], animation.Track.__init__
    monkeypatch.setattr(animation.Track, "__init__", lambda self, source: (count.append(1), build(self, source))[1])
    return count


def test_a_track_is_sorted_and_bounded_once(built, monkeypatch):
    track = _track(4000)
    assert animation._value_at(track, 1.5) == 1.5
    bounds, key = rasterizer._track_range(track), _freeze(track)
    monkeypatch.setattr(rasterizer, "_keys_range", None)
    for t in range(100):
        animation._value_at(track, t)
    assert rasterizer._track_range(track) == bounds == (0.0, 2.0)
    assert _freeze(track) is key and len(built) == 1


@pytest.mark.parametrize("edit", [
    lambda track: setattr(track[-1], "value", 9.0),
    lambda track: track.__setitem__(-1, Keyframe(0.0, 9.0)),
    lambda track: track.append(Keyframe(0.0, 9.0)),
])
def test_an_edited_track_is_read_again(edit):
    track = _track()
    before = animation._value_at(track, 0.0), rasterizer._track_range(track), _freeze(track)
    edit(track)
    assert animation._value_at(track, 0.0) == 9.0 != before[0]
    assert rasterizer._track_range(track)[1] == 9.0 and _freeze(track) != before[2]


def test_within_one_frame_a_track_is_checked_once(monkeypatch):
    checks = []

    class Snapshot(list):
        def __ne__(self, other):
            checks.append(1)
            return super().__ne__(other)

    track = _track()
    animation.read(track).snapshot = Snapshot(track)
    with animation.reading():
        for t in range(50):
            animation._value_at(track, t)
    assert len(checks) == 1


def test_equal_tracks_share_a_key():
    assert _freeze(_track()) == _freeze(_track()) and hash(_freeze(_track())) == hash(_freeze(_track()))
