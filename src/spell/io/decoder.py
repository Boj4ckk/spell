"""Decoders: the pixels of a source at a given instant.

`VideoDecoder` keeps one ffmpeg process open per SOURCE and reads a sequential
stream (one ffmpeg per frame would be correct and unusable); `ImageDecoder` uses
Skia's `Codec`. Both share `instants`, `index_at`, `image_at`, `image`.

`render_frame` is direct access (checks use it out of order) while `frames` walks
in order; the decoder's STATE, the index the process delivers next, bridges them.
Four regimes, cheapest first:

    frame already returned           -> the memo, no read
    next frame of the stream         -> one read (timeline walk)
    a little further                 -> read-and-discard up to it
    far ahead, or behind             -> restart the process

Opening a source scans the container into an INDEX: presentation time of each
frame and whether it is a keyframe. Time to frame is a bisection in it, not
`floor(time * fps)`, which holds only if frame `k` shows at `k / fps`: on variable
frame rate sources (screen recordings, paused games) it drifted SILENTLY (right
colours, wrong image). Measured on a 13 fps source announced at 30: at 0.30 s it
returned the frame of 0.867 s. Keyframes also price seeking (see `_worth_seeking`).

Format is `bgr0`, as the encoder pipe and Skia surfaces (`kBGRA_8888`, padding
4th byte): nothing to convert, and an unresized frame round-trips bit-exact.
"""

import atexit
import bisect
import json
import subprocess
import threading
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Optional

import skia

# Pipe format of decoding. Same as `encoder.PIXEL_FORMAT`, duplicated on purpose rather than imported: the
# compositor must not know the encoder (dependency runs encoder -> compositor), and a pixel format name is
# an ffmpeg constant, not a decision one side makes for the other.
PIXEL_FORMAT = "bgr0"
BYTES_PER_PIXEL = 4

# The three costs that arbitrate "read forward" against "seek", in milliseconds. Only their RATIOS
# matter. The index replaces a DISTANCE threshold with a cost model: `-ss` does not jump to the wanted
# frame, it restarts from the preceding KEYFRAME and decodes up to it, so a seek has a fixed price plus one
# proportional to the gap from that keyframe to the target.
#
# Measured on a 1080p H.264 (30 fps, keyframes every 250 frames), medians of 5 passes after warm-up:
#
#   discard through the PIPE   25/50/100/200 frames -> 121/212/396/771 ms, i.e. 3.7 ms per frame
#   seek                       keyframe +25/+50/+100/+200/+240 frames -> 210/247/287/372/397 ms,
#                              i.e. 190 ms fixed + 0.87 ms per frame
#
# Key fact: discarding INSIDE ffmpeg costs 4x less than through the pipe (0.87 versus 3.7 ms): no rawvideo
# conversion, no 8.3 MB through the pipe, no read on our side. So "no keyframe between us and the target,
# hence reading forward is right" is FALSE: reading 200 frames costs 771 ms where seeking and re-decoding
# 230 frames internally costs 390.
#
# A timeline walk depends on none of this: it always asks for the next frame, so the gap is zero and it
# takes the fast path whatever the values.
SEEK_STARTUP_COST = 190.0
PIPE_DISCARD_COST = 3.7
INTERNAL_DISCARD_COST = 0.87

# Tolerance of the instant search, the index's trap: a container QUANTIZES timestamps on its `time_base`
# while the requested instant comes from an exact division. Measured: our control Matroska has a 1 ms step, so
# frame 2 of a 30 fps source is dated 0.067 s when the timeline asks for 2/30 = 0.066667 s; a bare comparison
# would return frame 1, a one-frame offset on a perfectly regular source.
#
# The stored timestamp is the ROUND of the real instant, so the gap never exceeds HALF a `time_base` step: the
# right tolerance, which cannot reach the next frame while a frame interval exceeds one step (true below
# 1000 fps for a millisecond step).
#
# The floor below covers the opposite case, a `time_base` so fine that the half step vanishes against float
# error: `time` comes from a division (`k / fps`) and may arrive a billionth under the bound it equals.
TOLERANCE_MIN = 1e-6


class DecoderError(RuntimeError):
    """A decode failure naming the source and request (a short decode does not raise by itself)."""


def _fraction(text: str) -> float:
    """Return an ffprobe rational (`"30/1"`, `"1/15360"`) as a float."""
    num, den = (int(n) for n in text.split("/"))
    return num / den


def _timestamp(packet: dict) -> Optional[int]:
    """Return a packet's timestamp in `time_base` units: pts, else dts, else None.

    The dts fallback serves containers with pts absent or `N/A`; with B-frames pts
    is necessarily present. Rebuilding `k / fps` instead would reopen the defect silently.
    """
    for field in ("pts", "dts"):
        value = packet.get(field)
        if value not in (None, "N/A"):
            return int(value)
    return None


def _index(packets: list[dict], tick: float, path: str) -> tuple[list[float], list[int]]:
    """Return the index: SORTED presentation instants (seconds) and keyframe ranks.

    SORTING IS MANDATORY: demuxers return packets in DECODING order, and a B-frame
    decodes after the frame it precedes on screen. Measured on real H.264, the
    second packet carries the third's instant. Forgetting it breaks nothing visible:
    the search returns a neighbouring image with right colours.

    Instants come from the integer timestamp and `time_base`, not ffprobe's
    `pts_time` (rounded to the microsecond). Keyframe ranks are taken AFTER sorting.

    Raises:
        DecoderError: a packet has neither pts nor dts.
    """
    stamps = []
    for rank, packet in enumerate(packets):
        timestamp = _timestamp(packet)
        if timestamp is None:
            raise DecoderError(
                f"{path}: packet {rank} has neither pts nor dts — container without "
                "timestamps, the decoder cannot place its frames in "
                "time (and counting them would reopen the defect it fixes)"
            )
        stamps.append((timestamp, "K" in packet.get("flags", "")))
    stamps.sort()
    return (
        [timestamp * tick for timestamp, _ in stamps],
        [rank for rank, (_, is_keyframe) in enumerate(stamps) if is_keyframe],
    )


def _probe(path: str) -> dict:
    """Return `width`, `height`, `fps` and the frame INDEX (`pts`, `keyframe_ranks`, `tick`).

    Packet scan and header read are ONE ffprobe. Measured on a 1080p H.264 (46 s,
    1380 frames): 0.067 s, versus 7.4 s (114x) to get the same table by DECODING;
    `-show_entries packet=...` demuxes and never reads packet content. `nb_frames` is
    absent from ffv1 in Matroska (verified); the index counts for real (1380 packets
    for 1380 frames).

    Raises:
        DecoderError: no video stream, or no packet.
    """
    probed = json.loads(subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,time_base:packet=pts,dts,flags",
            "-of", "json",
            path,
        ],
        capture_output=True, check=True,
    ).stdout)
    if not probed.get("streams"):
        raise DecoderError(f"{path}: no video stream")
    stream = probed["streams"][0]
    tick = _fraction(stream["time_base"])
    pts, keyframe_ranks = _index(probed.get("packets", []), tick, path)
    if not pts:
        raise DecoderError(f"{path}: video stream with no packet — empty source?")
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": _fraction(stream["r_frame_rate"]),
        "pts": pts,
        "keyframe_ranks": keyframe_ranks,
        "tick": tick,
    }


class VideoDecoder:
    """An ffmpeg process open on a source, and the memory of its position.

    `_next_index` is the index of the frame delivered on the next read. The INDEX is
    built once at open and never modified: `_pts` (presentation time per frame, in
    order) and `_keyframe_ranks` (keyframe ranks); about 20 KB for 1380 frames (measured).
    """

    def __init__(self, path: str):
        self.path = str(path)
        infos = _probe(self.path)
        self.width = infos["width"]
        self.height = infos["height"]
        self.fps = infos["fps"]
        self._pts = infos["pts"]
        self._keyframe_ranks = infos["keyframe_ranks"]
        self.frames = len(self._pts)
        self._tolerance = max(TOLERANCE_MIN, infos["tick"] / 2)
        # One buffer, reused on every read: a 1080p frame is 8.3 MB and reallocating it per frame would burden
        # the allocator. Safe because `skia.Image.frombytes` COPIES by default (measured: mutating the buffer
        # afterwards leaves the image unchanged; with `copy=False` it would follow).
        self._frame_bytes = self.width * self.height * BYTES_PER_PIXEL
        self._buffer = bytearray(self._frame_bytes)
        # The padding byte to force, prebuilt once (see `_read`).
        self._opaque = b"\xff" * (self.width * self.height)
        self._proc: Optional[subprocess.Popen] = None
        self._next_index = 0
        # One stream, one position: two threads on the same source take turns.
        self._lock = threading.Lock()
        # Out of the registry: a caller still holding it is served, but no process stays behind.
        self._retired = False
        # Memo of the last frame returned, so two identical requests cost one read (several video layers on the
        # same source, or a check asking again).
        self._index = -1
        self._image: Optional[skia.Image] = None

    # ── position in time ──

    @property
    def instants(self) -> list[float]:
        """Return a copy of the frame presentation instants, IN ORDER (the module's central invariant)."""
        return list(self._pts)

    def index_at(self, time: float) -> int:
        """Return the index of the source frame visible at source time `time` (seconds).

        Bisection: the last frame whose presentation instant does not exceed `time`,
        whatever the frame rate. The former `floor(time * fps)` drifted on variable
        rate: on a 13-frame, one-second file announced at 30 fps, at 0.30 s it asked for
        frame 9 (0.867 s, 0.73 s ahead) instead of 4, and at 0.50 s for frame 15 of a file with 13.

        Clamped: past the end the source FREEZES on its last image (a black hole would
        read as a render bug; looping is out of scope).
        """
        index = bisect.bisect_right(self._pts, time + self._tolerance) - 1
        return max(0, min(index, self.frames - 1))

    def image_at(self, time: float) -> skia.Image:
        """Return the frame visible at source time `time` (seconds)."""
        return self.image(self.index_at(time))

    # ── stream ──

    def _restart(self, index: int) -> None:
        """(Re)start ffmpeg positioned to deliver frame `index` first.

        `-ss` BEFORE `-i` is input seeking: it jumps to the useful keyframe, then ffmpeg 6
        decodes and discards up to the instant. The target is the MIDDLE between the
        frame's instant and its predecessor's. Measured on ffmpeg 6.1.1: input `-ss`
        returns the first frame whose timestamp is >= the target; aiming at the timestamp
        itself is on the edge, and an instant rounded a hair above would deliver `index + 1`.
        The REAL interval is used (a constant half-step could land frames off on variable rate).

        Arguments are a LIST, never `shell=True`.
        """
        self._stop()
        seek_time = max(0.0, (
            self._pts[0] if index == 0
            else (self._pts[index - 1] + self._pts[index]) / 2
        ))
        self._proc = subprocess.Popen(
            [
                # `-nostdin` is a NECESSITY, not a precaution. Without it ffmpeg inherits the parent's
                # stdin and reads it
                # for keyboard commands: a `q` byte there makes it quit at once. The stream then closes
                # mid-way, `_fill_buffer`
                # sees an end of stream and `_read` blames the source as unreadable. Measured on a
                # 1673-frame source: empty
                # stdin 1673, stdin holding a `q` 1017 (TRUNCATED without a word), with `-nostdin` 1673.
                # The `stderr=DEVNULL`
                # below is what makes the defect invisible: the real reason for stopping is thrown away. In service the
                # render process's stdin can hold anything.
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-ss", f"{seek_time:.6f}",
                "-i", self.path,
                "-an",  # audio is out of scope; decoding it would cost time
                # The pipe must deliver the SOURCE's frames, one for one and in presentation order: nothing else makes
                # the n-th read match rank n of the index.
                #
                # That is NOT ffmpeg's default: in `auto` mode it outputs a CONSTANT frame rate,
                # DUPLICATING and DROPPING
                # frames to get there. Measured on the variable-rate pattern: the pipe returned the
                # 0.133 s frame six times
                # in a row to fill the gap up to 0.400 s, so a correct index still read the wrong image. `passthrough`
                # removes that conversion: it REMOVES a normalization ffmpeg did behind our back (the identity on a
                # constant-rate source, which is why it was never seen).
                "-fps_mode", "passthrough",
                "-f", "rawvideo",
                "-pix_fmt", PIXEL_FORMAT,
                "-",
            ],
            stdout=subprocess.PIPE,
            # stderr goes to the void because the process LIVES through the whole walk: an error pipe
            # nobody drains would
            # fill and block ffmpeg. Diagnostics are not lost: an unreadable source returns zero bytes and
            # `_read` raises naming the source.
            stderr=subprocess.DEVNULL,
        )
        self._next_index = index

    def _fill_buffer(self) -> bool:
        """Read ONE whole frame into the buffer; False at end of stream (loops: a pipe may return less)."""
        view = memoryview(self._buffer)
        pos = 0
        while pos < self._frame_bytes:
            n_read = self._proc.stdout.readinto(view[pos:])
            if not n_read:
                return False
            pos += n_read
        self._next_index += 1
        return True

    def _read(self, index: int) -> skia.Image:
        """Read frame `index`, which must be the one the stream delivers next.

        Raises:
            DecoderError: end of stream (source unreadable).
        """
        if not self._fill_buffer():
            raise DecoderError(
                f"{self.path}: end of stream at frame {index} "
                f"(source announced with {self.frames} frames) — unreadable source?"
            )
        # The 4th byte of `bgr0` is PADDING (the format says so) and ffmpeg does not guarantee its value: measured
        # 0xFF on H.264 decoding and lavfi, but 0x00 on ffv1, for an equally opaque image. Skia has no `kBGR_888x`, an
        # alpha must be announced, and zero padding would read as "transparent", so it is forced to 255 before building
        # the image.
        #
        # The most costly trap of the module, SILENT both ways: with `kPremul` and zero padding, an unresized image
        # keeps its colours (src-over on black gives `src + dst*(1-0)`) while the same image resized goes black. The
        # defect hides on exactly the path a round-trip check takes.
        #
        # Strided slice assignment runs as a C loop: 0.71 ms on a 1080p frame, versus ~5 ms to decode it.
        self._buffer[3::BYTES_PER_PIXEL] = self._opaque
        # `kPremul_AlphaType`: alpha is now 255 everywhere so premultiplied and straight coincide, and it is the
        # native alpha type of Skia surfaces: nothing for the composite to convert.
        self._index = index
        self._image = skia.Image.frombytes(
            bytes(self._buffer),
            (self.width, self.height),
            skia.kBGRA_8888_ColorType,
            skia.kPremul_AlphaType,
        )
        return self._image

    def _seek_keyframe(self, index: int) -> int:
        """Return the keyframe from which a seek to `index` restarts ffmpeg.

        STRICTLY before `index`: `_restart` aims between `index - 1` and `index`, even
        when `index` IS a keyframe. Verified: aiming at keyframe 250 restarts from frame
        0 and costs 472 ms, versus 210 ms for frame 275. No keyframe returns 0 (prudent:
        discourages seeking).
        """
        rank = bisect.bisect_right(self._keyframe_ranks, index - 1) - 1
        return self._keyframe_ranks[rank] if rank >= 0 else 0

    def _worth_seeking(self, index: int) -> bool:
        """Return True if seeking to `index` is cheaper than reading forward to it.

        Reading discards the gap THROUGH THE PIPE; seeking pays a process start plus the
        keyframe-to-target gap discarded INSIDE ffmpeg (4x cheaper per frame); see the
        cost constants. The old fixed 72-frame threshold was wrong both ways on the real
        source: it seeked at distance 80 when the keyframe was 230 behind (389 ms versus
        298 ms to read), and read at 70 when the keyframe was right there.
        """
        return (
            SEEK_STARTUP_COST
            + INTERNAL_DISCARD_COST * (index - self._seek_keyframe(index))
            < PIPE_DISCARD_COST * (index - self._next_index)
        )

    def image(self, index: int) -> skia.Image:
        """Return frame `index` at native size in `bgr0`; clamped to existing frames.

        One method serves in-order walks and direct access; regime choice is made here.
        """
        with self._lock:
            image = self._frame(index)
            if self._retired:
                self._stop()
            return image

    def _frame(self, index: int) -> skia.Image:
        index = max(0, min(index, self.frames - 1))
        if index == self._index and self._image is not None:
            return self._image
        if (
            self._proc is None
            # Backwards: a stream does not rewind, nothing to arbitrate.
            or index < self._next_index
            # Ahead: only if the seek is the cheapest (above).
            or self._worth_seeking(index)
        ):
            self._restart(index)
        while self._next_index < index:
            # A little further: decode-and-discard still beats a restart and bridges a gap of a few frames without
            # breaking sequentiality.
            if not self._fill_buffer():
                raise DecoderError(
                    f"{self.path}: end of stream while advancing to frame {index}"
                )
        return self._read(index)

    def close(self) -> None:
        """Terminate the ffmpeg process, if any."""
        with self._lock:
            self._stop()

    def retire(self) -> None:
        """Close for good: the registry no longer holds this decoder."""
        with self._lock:
            self._retired = True
            self._stop()

    def _stop(self) -> None:
        """`close`, the lock held.

        Close the output pipe BEFORE waiting: ffmpeg probably sleeps on a blocked write,
        and `wait` alone would wait for the whole source to decode.
        """
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.stdout.close()
        proc.terminate()
        proc.wait()
        # The memo dies with the process: serving an image from a closed stream would misstate the decoder's state,
        # which the "sequential versus shuffled" check exists to catch.
        self._index = -1
        self._image = None


# ── still and animated images ──
# An image does not decode like a video, and the difference is one sentence: Skia does everything. `Codec`
# exposes frame count, each duration and the dependency chain; it composes disposition itself (frame `k` over
# `k-1`, cleared or not per `fDisposalMethod`), so NO GIF disposition code is needed, the format's classic
# trap. No source to probe, no frames to reorder, no subprocess to hold.

# Floor and noise of frame durations, in milliseconds: any duration <= 10 ms becomes 100 ms. The browser
# convention (born in Internet Explorer, backed by no spec; the WebP spec says "implementation-defined"), and
# our conformance reference is the preview, a browser. Without it two identical entries in `instants` make a
# frame INVISIBLE, and a GIF with all-zero delays gives `loop_duration = 0`, hence a modulo by zero.
NOISE_DURATION_MS = 10.0
DURATION_FLOOR_MS = 100.0

# Timestamp step of a frame duration: whole milliseconds. The search tolerance follows as the video's does
# from `time_base`: half the step, because the requested instant comes from a division and may arrive a hair
# under the bound it equals.
TICK_MS = 1.0


class ImageError(RuntimeError):
    """An image open failure naming the source (`Codec.MakeFromData` returns `None` for an unknown format)."""


def _cumulative_instants(durations: list[float]) -> list[float]:
    """Return presentation instants in seconds: the cumulative sum of durations (ms), starting at zero.

    Same definition as the video index, but durations come from the file and are
    already in presentation order: nothing to sort.
    """
    instants = [0.0]
    for duration in durations[:-1]:
        instants.append(instants[-1] + duration / 1000.0)
    return instants


class ImageDecoder:
    """A Skia image codec and its frame instants.

    Simpler mirror of `VideoDecoder`: no probe (the codec gives durations), no sort,
    no pipe (in-memory decoding), disposition composed by Skia alone.
    """

    def __init__(self, path: str):
        self.path = str(path)
        # THE SEGFAULT TRAP, invisible in short tests: `Codec` does NOT retain its `Data`.
        # `MakeFromData(MakeFromFileName(f))` builds a TEMPORARY Data nothing keeps; the codec holds a bare pointer and
        # `getPixels` dereferences freed memory once a `gc.collect()` has run (measured: EXIT=139, SIGSEGV, on a long
        # render). The Data is an INSTANCE ATTRIBUTE, never a local: do not "simplify" it into a temporary.
        self._data = skia.Data.MakeFromFileName(self.path)
        if self._data is None or self._data.isEmpty():
            raise ImageError(f"{self.path}: file not found or empty")
        self._codec = skia.Codec.MakeFromData(self._data)
        if self._codec is None:
            raise ImageError(f"{self.path}: unrecognised image format")
        # `getInfo()`, not `imageInfo()` (which does not exist and raises). `width()`/`height()` are METHODS.
        self._info = self._codec.getInfo()
        self.width = self._info.width()
        self.height = self._info.height()
        self._origin = self._codec.getOrigin()
        self._durations = self._clamped_durations()
        self._instants = _cumulative_instants(self._durations)
        # Total duration of one cycle, the period of `loop`'s modulo. Clamping durations guarantees it is NEVER
        # zero (all-zero GIF delays would otherwise divide by zero).
        self.loop_duration = self._instants[-1] + self._durations[-1] / 1000.0
        self._tolerance = max(TOLERANCE_MIN, TICK_MS / 2 / 1000.0)
        # One buffer, reused per frame. The 2nd argument of `getPixels` is a BUFFER (a `bytearray`), never the integer
        # pointer `Bitmap.getPixels()` returns: passing the integer segfaults.
        self._buffer = bytearray(
            self._info.computeByteSize(self._info.minRowBytes())
        )
        self._options = skia.Codec.Options()
        # Memo of decoded frames: a 10-frame GIF shown for two seconds asks for the same ones sixty times. Bounded by
        # the file's frame count, so never a leak.
        self._decoded: dict[int, skia.Image] = {}
        # One codec and one buffer: decoding from two threads at once would corrupt both.
        self._lock = threading.Lock()

    # ── position in time ──

    def _clamped_durations(self) -> list[float]:
        """Return frame durations in milliseconds, CLAMPED before the sum.

        Clamped per duration, not on the cumulative sum: two zero durations would already
        make identical instants and hide the frame between them. `getFrameInfo()` is
        EMPTY for a still, which gets the floor (a zero would make `loop_duration` zero).
        """
        infos = self._codec.getFrameInfo()
        if not infos:
            return [DURATION_FLOOR_MS]
        return [
            float(info.fDuration)
            if info.fDuration > NOISE_DURATION_MS
            else DURATION_FLOOR_MS
            for info in infos
        ]

    @property
    def animated(self) -> bool:
        """Return True for more than one frame; a still is the TRIVIAL case, not a special one."""
        return self._codec.getFrameCount() > 1

    @property
    def instants(self) -> list[float]:
        """Return a copy of the frame presentation instants (seconds), IN ORDER."""
        return list(self._instants)

    def index_at(self, time: float) -> int:
        """Return the index of the frame visible at source time `time` (seconds).

        Bisection like video, clamped to existing frames; a still has one index, so this
        returns 0 with no special case.
        """
        index = bisect.bisect_right(self._instants, time + self._tolerance) - 1
        return max(0, min(index, len(self._instants) - 1))

    def index_for(self, elapsed: float, loop: str) -> int:
        """Return the index of the frame shown `elapsed` seconds after the layer opened.

        Args:
            elapsed: seconds since the layer's `start` (not scene time): the animation
                restarts from its FIRST frame when the layer window opens.
            loop: `'loop'` folds onto one cycle; `'hold'` freezes on the last frame.
        """
        u = elapsed % self.loop_duration if loop == "loop" else min(elapsed, self.loop_duration)
        return self.index_at(u)

    def image_for(self, elapsed: float, loop: str) -> skia.Image:
        """Return the image shown `elapsed` seconds after the layer opened (see `index_for`)."""
        return self.image(self.index_for(elapsed, loop))

    # ── stream ──

    def image_at(self, time: float) -> skia.Image:
        """Return the image visible at source time `time` (seconds)."""
        return self.image(self.index_at(time))

    def image(self, index: int) -> skia.Image:
        """Return frame `index` at NATIVE size and orientation-corrected; clamped to existing frames."""
        index = max(0, min(index, len(self._instants) - 1))
        with self._lock:
            if index not in self._decoded:
                self._decoded[index] = self._orient(self._decode(index))
            return self._decoded[index]

    def _decode(self, index: int) -> skia.Image:
        """Decode frame `index` into the reused buffer, then make a Skia image of it.

        Decoding order does not matter (verified: out-of-order frames give right colours
        to within quantization; Skia walks the disposition chain).

        Raises:
            ImageError: the codec fails on this frame.
        """
        self._options.fFrameIndex = index
        result = self._codec.getPixels(
            self._info, self._buffer, self._info.minRowBytes(), self._options
        )
        if result != skia.Codec.Result.kSuccess:
            raise ImageError(
                f"{self.path}: decoding of image {index} failed "
                f"({skia.Codec.ResultToString(result)})"
            )
        return skia.Image.frombytes(
            bytes(self._buffer),
            (self.width, self.height),
            self._info.colorType(),
            self._info.alphaType(),
        )

    def _orient(self, image: skia.Image) -> skia.Image:
        """Apply the EXIF orientation: the ONLY place that does.

        `Codec.getInfo()` does NOT apply it (measured: a 400x200 JPEG marked 6 still
        reports 400x200; `Image.MakeFromEncoded` gives 200x400). Stills go through here
        too so a rotated JPEG and a GIF agree. The identity (`kTopLeft`) returns the image
        AS IS: a surface pass would resample for nothing.
        """
        if self._origin == skia.EncodedOrigin.kTopLeft_EncodedOrigin:
            return image
        # Pass `self.width` (an integer), not `self._info.width` (a METHOD): the method itself raises an
        # unclear `TypeError`.
        matrix = skia.EncodedOriginToMatrix(self._origin, self.width, self.height)
        # Skia's matrix can place the rotated image at a NON-zero offset (measured: orientation 6 on 400x200 gives
        # bounds [200, 400]x[0, 400]): bring it back to the origin or a quarter of the image would leave the surface.
        # Oriented dimensions are those of the bounds.
        bounds = matrix.mapRect(skia.Rect.MakeWH(self.width, self.height))
        matrix.postTranslate(-bounds.left(), -bounds.top())
        surface = skia.Surface(round(bounds.width()), round(bounds.height()))
        canvas = surface.getCanvas()
        # EXIF rotations are quarter turns: resampling is exact, no interpolation alters colours.
        canvas.clear(skia.Color4f.kTransparent)
        canvas.concat(matrix)
        canvas.drawImage(image, 0, 0)
        return surface.makeImageSnapshot()

    def close(self) -> None:
        """Drop the decoded frames: rendering is done for this source.

        The codec and its `Data` go with the object, so that a thread still holding it can read.
        """
        with self._lock:
            self._decoded.clear()


# ── registry ──
# One decoder per PATH, shared by every layer citing the same source. Without sharing, two layers on one source
# (a background and its overlay) would open two processes and seek one after the other every frame. The registry
# also lets the process survive between `render_frame` calls, which is stateless.
#
# Two registries, one per kind: they close differently (a process to kill versus a pointer to release) and hold
# different state, but `close_all` closes both together so a walk leaves none behind.

_registry: dict[str, VideoDecoder] = {}
_image_registry: dict[str, ImageDecoder] = {}


def video_decoder(path: str) -> VideoDecoder:
    """Return the decoder of this source, created on demand and reused."""
    key = str(path)
    found = _registry.get(key)
    if found is None:
        # `setdefault` is atomic: of two threads opening one source, both get the first decoder. The other
        # one has only probed, it holds no process.
        found = _registry.setdefault(key, VideoDecoder(key))
    return found


def image_decoder(path: str) -> ImageDecoder:
    """Return the decoder of this image, created on demand and reused."""
    key = str(path)
    found = _image_registry.get(key)
    if found is None:
        found = _image_registry.setdefault(key, ImageDecoder(key))
    return found


def close_sources(paths: Iterable[str]) -> None:
    """Close the video and image decoders of `paths` and forget them; a path not open is ignored."""
    for path in paths:
        # `pop` is atomic: of two threads closing one source, one gets the decoder.
        video = _registry.pop(str(path), None)
        if video is not None:
            video.retire()
        image = _image_registry.pop(str(path), None)
        if image is not None:
            image.close()


# Walks in progress per source: the last one to end closes it.
_walks: Counter = Counter()
_walks_lock = threading.Lock()


@contextmanager
def reading_sources(paths: Iterable[str]) -> Iterator[None]:
    """Hold `paths` open for one walk, then close those no other walk holds."""
    held = {str(path) for path in paths}
    with _walks_lock:
        _walks.update(held)
    try:
        yield
    finally:
        # Under the lock to the end: a walk opening now must not lose a source it just took.
        with _walks_lock:
            _walks.subtract(held)
            close_sources([path for path in held if not _walks[path]])
            for path in held:
                if not _walks[path]:
                    del _walks[path]


def close_all() -> None:
    """Close every open decoder, whatever walk uses it: an explicit request, and the safety net at exit
    (an ffmpeg process outliving the render is a leak).
    """
    close_sources([*list(_registry), *list(_image_registry)])


atexit.register(close_all)
