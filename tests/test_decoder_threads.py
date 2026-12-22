"""Several renders in one process: each closes its own sources, and only those."""

import os
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest
import skia

from spell.io import close_all, close_sources, decoder
from spell.render import compositor, stack
from spell.render.compositor import frames, render_frame
from spell.scene import GroupContent, ImageContent, Layer, Scene, VideoContent

SIZE, FPS = 64, 10


@pytest.fixture(scope="module")
def sources(tmp_path_factory) -> dict:
    """Two videos whose every frame differs, and a still image."""
    folder = tmp_path_factory.mktemp("sources")
    out = {}
    for name, pattern in (("a", "testsrc"), ("b", "testsrc2")):
        out[name] = str(folder / f"{name}.mkv")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
             f"{pattern}=size={SIZE}x{SIZE}:rate={FPS}:duration=2", "-c:v", "ffv1", out[name]],
            check=True,
        )
    out["still"] = str(folder / "still.png")
    surface = skia.Surface(SIZE, SIZE)
    surface.getCanvas().clear(0xFF30A060)
    surface.makeImageSnapshot().save(out["still"], skia.kPNG)
    return out


@pytest.fixture(autouse=True)
def clean():
    close_all()
    yield
    close_all()
    assert _children() == []


def _children() -> list:
    """Return the pids of this process's ffmpeg children."""
    found = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            text = stat.read_text()
        except OSError:
            continue
        name, rest = text[text.index("(") + 1:text.rindex(")")], text[text.rindex(")") + 2:].split()
        if name == "ffmpeg" and int(rest[1]) == os.getpid():
            found.append(int(stat.parent.name))
    return found


def _scene(path: str, duration: float = 1.0, still: str = "") -> Scene:
    layers = [Layer("v", "video", 1, 0, 9, 0, 0, 100, 100, VideoContent(path))]
    if still:
        layers.append(Layer("i", "image", 2, 0, 9, 0, 0, 25, 25, ImageContent(still)))
    return Scene(SIZE, SIZE, FPS, duration, layers)


def _pixels(image) -> np.ndarray:
    return image.toarray().copy()


def _alone(scene: Scene) -> list:
    out = [_pixels(image) for image in frames(scene)]
    close_all()
    return out


def _run(*jobs) -> list:
    """Run the jobs in threads and re-raise what any of them raised."""
    results, errors = [None] * len(jobs), []

    def call(i, job):
        try:
            results[i] = job()
        except BaseException as error:  # noqa: BLE001  (carried back to the test)
            errors.append(error)

    threads = [threading.Thread(target=call, args=(i, job)) for i, job in enumerate(jobs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
        assert not thread.is_alive()
    if errors:
        raise errors[0]
    return results


@pytest.mark.parametrize("shared", [False, True])
def test_a_render_that_ends_leaves_the_other_one_running(sources, shared):
    long = _scene(sources["a"], 1.5)
    short = _scene(sources["a" if shared else "b"], 0.4, sources["still"])
    want_long, want_short = _alone(long), _alone(short)
    started, ended = threading.Event(), threading.Event()

    def walk():
        got, processes = [], []
        for image in frames(long):
            got.append(_pixels(image))
            processes.append(decoder._registry[sources["a"]]._proc)
            if len(got) == 3:
                started.set()
                assert ended.wait(30)
                # On a shared source the other walk moves the stream, which restarts the process.
                assert shared or processes[-1].poll() is None, "the other render killed this one's process"
        return got, processes

    def other():
        assert started.wait(30)
        try:
            return [_pixels(image) for image in frames(short)]
        finally:
            ended.set()

    (got, processes), got_short = _run(walk, other)
    assert all(np.array_equal(x, y) for x, y in zip(got, want_long, strict=True))
    assert all(np.array_equal(x, y) for x, y in zip(got_short, want_short, strict=True))
    if not shared:
        # One stream from start to end: it was never closed under the walk.
        assert len({p.pid for p in processes}) == 1
    assert _children() == []


@pytest.mark.parametrize("stop", ["break", "error"])
def test_stopping_early_closes_the_sources_of_that_render_only(sources, monkeypatch, stop):
    render_frame(_scene(sources["b"]), 0.0)
    [other] = _children()
    walk = frames(_scene(sources["a"], still=sources["still"]))
    next(walk)
    assert len(_children()) == 2
    if stop == "break":
        walk.close()
    else:
        def fail(*args):
            raise RuntimeError("boom")

        monkeypatch.setattr(compositor, "render_frame", fail)
        with pytest.raises(RuntimeError):
            next(walk)
    assert _children() == [other]
    assert sources["a"] not in decoder._registry and sources["still"] not in decoder._image_registry
    close_sources([sources["b"]])
    assert _children() == []


def test_the_last_walk_of_a_shared_source_closes_it(sources):
    scene = _scene(sources["a"])
    first, second = frames(scene), frames(scene)
    next(first), next(second)
    [process] = _children()
    first.close()
    assert _children() == [process]
    second.close()
    assert _children() == []


def test_sources_inside_groups_are_closed(sources):
    inner = _scene(sources["a"], still=sources["still"]).layers
    group = Layer("g", "group", 1, 0, 9, 0, 0, 100, 100, GroupContent(inner))
    list(frames(Scene(SIZE, SIZE, FPS, 0.3, [group])))
    assert _children() == [] and not decoder._registry and not decoder._image_registry


def test_close_sources_ignores_what_is_not_open_and_bears_two_callers(sources):
    close_sources(["/nowhere.mkv"])
    for _ in range(10):
        render_frame(_scene(sources["a"], still=sources["still"]), 0.0)
        barrier = threading.Barrier(4)

        def close(barrier=barrier):
            barrier.wait(10)
            close_sources([sources["a"], sources["still"], sources["b"]])

        _run(close, close, close, close)
        assert _children() == [] and not decoder._registry and not decoder._image_registry


def test_two_threads_creating_decoders_share_one_per_source(sources, monkeypatch):
    probe, together = decoder._probe, threading.Barrier(2)

    def slow(path):
        together.wait(10)
        return probe(path)

    monkeypatch.setattr(decoder, "_probe", slow)
    # The barrier makes both threads probe before either has registered anything.
    first, second = _run(*[lambda: decoder.video_decoder(sources["a"])] * 2)
    assert first is second
    close_all()
    a, b = _run(lambda: decoder.video_decoder(sources["a"]), lambda: decoder.video_decoder(sources["b"]))
    assert (a.path, b.path) == (sources["a"], sources["b"]) and a is decoder.video_decoder(sources["a"])


def test_two_threads_reading_one_source_get_their_own_frames(sources):
    reader = decoder.video_decoder(sources["a"])
    want = [_pixels(reader.image(k)) for k in range(reader.frames)]

    def read(order):
        def job():
            for k in order * 3:
                assert np.array_equal(_pixels(reader.image(k)), want[k]), f"frame {k}"

        return job

    _run(read(list(range(20))), read(list(range(19, -1, -1))), read([3, 17, 4, 16, 5, 15]))


def test_a_closed_decoder_still_in_hand_leaves_no_process(sources):
    reader, still = decoder.video_decoder(sources["a"]), decoder.image_decoder(sources["still"])
    want, picture = _pixels(reader.image(4)), _pixels(still.image(0))
    close_sources([sources["a"], sources["still"]])
    assert np.array_equal(_pixels(reader.image(4)), want) and np.array_equal(_pixels(still.image(0)), picture)
    assert _children() == []


def test_a_picture_being_painted_in_one_thread_does_not_change_another():
    """The flag that frees the baseline in a letter picture belongs to the thread painting it."""
    stack._painting.free_baseline = 1
    try:
        assert _run(lambda: getattr(stack._painting, "free_baseline", 0)) == [0]
    finally:
        stack._painting.free_baseline = 0
