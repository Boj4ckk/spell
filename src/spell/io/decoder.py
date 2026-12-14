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
returned the frame of 0.867 s. Keyframes also price seeking (see `_vaut_un_saut`).

Format is `bgr0`, as the encoder pipe and Skia surfaces (`kBGRA_8888`, padding
4th byte): nothing to convert, and an unresized frame round-trips bit-exact.
"""

import atexit
import bisect
import json
import subprocess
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
COUT_DEMARRAGE = 190.0
COUT_REJET_TUBE = 3.7
COUT_REJET_INTERNE = 0.87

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
# error: `temps` comes from a division (`k / fps`) and may arrive a billionth under the bound it equals.
TOLERANCE_MIN = 1e-6


class DecoderError(RuntimeError):
    """A decode failure naming the source and request (a short decode does not raise by itself)."""


def _fraction(texte: str) -> float:
    """Return an ffprobe rational (`"30/1"`, `"1/15360"`) as a float."""
    num, den = (int(n) for n in texte.split("/"))
    return num / den


def _marque(paquet: dict) -> Optional[int]:
    """Return a packet's timestamp in `time_base` units: pts, else dts, else None.

    The dts fallback serves containers with pts absent or `N/A`; with B-frames pts
    is necessarily present. Rebuilding `k / fps` instead would reopen the defect silently.
    """
    for champ in ("pts", "dts"):
        valeur = paquet.get(champ)
        if valeur not in (None, "N/A"):
            return int(valeur)
    return None


def _index(paquets: list[dict], tick: float, path: str) -> tuple[list[float], list[int]]:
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
    horloge = []
    for rang, paquet in enumerate(paquets):
        marque = _marque(paquet)
        if marque is None:
            raise DecoderError(
                f"{path} : le paquet {rang} n'a ni pts ni dts — conteneur sans "
                "horodatage, le décodeur ne peut pas situer ses images dans le "
                "temps (et les compter serait rouvrir le défaut qu'il corrige)"
            )
        horloge.append((marque, "K" in paquet.get("flags", "")))
    horloge.sort()
    return (
        [marque * tick for marque, _ in horloge],
        [rang for rang, (_, cle) in enumerate(horloge) if cle],
    )


def _sonde(path: str) -> dict:
    """Return `width`, `height`, `fps` and the frame INDEX (`pts`, `cles`, `tick`).

    Packet scan and header read are ONE ffprobe. Measured on a 1080p H.264 (46 s,
    1380 frames): 0.067 s, versus 7.4 s (114x) to get the same table by DECODING;
    `-show_entries packet=...` demuxes and never reads packet content. `nb_frames` is
    absent from ffv1 in Matroska (verified); the index counts for real (1380 packets
    for 1380 frames).

    Raises:
        DecoderError: no video stream, or no packet.
    """
    lu = json.loads(subprocess.run(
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
    if not lu.get("streams"):
        raise DecoderError(f"{path} : aucun flux vidéo")
    flux = lu["streams"][0]
    tick = _fraction(flux["time_base"])
    pts, cles = _index(lu.get("packets", []), tick, path)
    if not pts:
        raise DecoderError(f"{path} : flux vidéo sans aucun paquet — source vide ?")
    return {
        "width": int(flux["width"]),
        "height": int(flux["height"]),
        "fps": _fraction(flux["r_frame_rate"]),
        "pts": pts,
        "cles": cles,
        "tick": tick,
    }


class VideoDecoder:
    """An ffmpeg process open on a source, and the memory of its position.

    `_suivant` is the index of the frame delivered on the next read. The INDEX is
    built once at open and never modified: `_pts` (presentation time per frame, in
    order) and `_cles` (keyframe ranks); about 20 KB for 1380 frames (measured).
    """

    def __init__(self, path: str):
        self.path = str(path)
        infos = _sonde(self.path)
        self.width = infos["width"]
        self.height = infos["height"]
        self.fps = infos["fps"]
        self._pts = infos["pts"]
        self._cles = infos["cles"]
        self.frames = len(self._pts)
        self._tolerance = max(TOLERANCE_MIN, infos["tick"] / 2)
        # One buffer, reused on every read: a 1080p frame is 8.3 MB and reallocating it per frame would burden
        # the allocator. Safe because `skia.Image.frombytes` COPIES by default (measured: mutating the buffer
        # afterwards leaves the image unchanged; with `copy=False` it would follow).
        self._taille = self.width * self.height * BYTES_PER_PIXEL
        self._tampon = bytearray(self._taille)
        # The padding byte to force, prebuilt once (see `_lit`).
        self._opaque = b"\xff" * (self.width * self.height)
        self._proc: Optional[subprocess.Popen] = None
        self._suivant = 0
        # Memo of the last frame returned, so two identical requests cost one read (several video layers on the
        # same source, or a check asking again).
        self._index = -1
        self._image: Optional[skia.Image] = None

    # ── position in time ──

    @property
    def instants(self) -> list[float]:
        """Return a copy of the frame presentation instants, IN ORDER (the module's central invariant)."""
        return list(self._pts)

    def index_at(self, temps: float) -> int:
        """Return the index of the source frame visible at source time `temps` (seconds).

        Bisection: the last frame whose presentation instant does not exceed `temps`,
        whatever the frame rate. The former `floor(temps * fps)` drifted on variable
        rate: on a 13-frame, one-second file announced at 30 fps, at 0.30 s it asked for
        frame 9 (0.867 s, 0.73 s ahead) instead of 4, and at 0.50 s for frame 15 of a file with 13.

        Clamped: past the end the source FREEZES on its last image (a black hole would
        read as a render bug; looping is out of scope).
        """
        index = bisect.bisect_right(self._pts, temps + self._tolerance) - 1
        return max(0, min(index, self.frames - 1))

    def image_at(self, temps: float) -> skia.Image:
        """Return the frame visible at source time `temps` (seconds)."""
        return self.image(self.index_at(temps))

    # ── stream ──

    def _demarre(self, index: int) -> None:
        """(Re)start ffmpeg positioned to deliver frame `index` first.

        `-ss` BEFORE `-i` is input seeking: it jumps to the useful keyframe, then ffmpeg 6
        decodes and discards up to the instant. The target is the MIDDLE between the
        frame's instant and its predecessor's. Measured on ffmpeg 6.1.1: input `-ss`
        returns the first frame whose timestamp is >= the target; aiming at the timestamp
        itself is on the edge, and an instant rounded a hair above would deliver `index + 1`.
        The REAL interval is used (a constant half-step could land frames off on variable rate).

        Arguments are a LIST, never `shell=True`.
        """
        self.close()
        depart = max(0.0, (
            self._pts[0] if index == 0
            else (self._pts[index - 1] + self._pts[index]) / 2
        ))
        self._proc = subprocess.Popen(
            [
                # `-nostdin` is a NECESSITY, not a precaution. Without it ffmpeg inherits the parent's
                # stdin and reads it
                # for keyboard commands: a `q` byte there makes it quit at once. The stream then closes
                # mid-way, `_remplit`
                # sees an end of stream and `_lit` blames the source as unreadable. Measured on a
                # 1673-frame source: empty
                # stdin 1673, stdin holding a `q` 1017 (TRUNCATED without a word), with `-nostdin` 1673.
                # The `stderr=DEVNULL`
                # below is what makes the defect invisible: the real reason for stopping is thrown away. In service the
                # render process's stdin can hold anything.
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-ss", f"{depart:.6f}",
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
            # fill and block ffmpeg. Diagnostics are not lost: an unreadable source returns zero bytes and `_lit` raises
            # naming the source.
            stderr=subprocess.DEVNULL,
        )
        self._suivant = index

    def _remplit(self) -> bool:
        """Read ONE whole frame into the buffer; False at end of stream (loops: a pipe may return less)."""
        vue = memoryview(self._tampon)
        pos = 0
        while pos < self._taille:
            lu = self._proc.stdout.readinto(vue[pos:])
            if not lu:
                return False
            pos += lu
        self._suivant += 1
        return True

    def _lit(self, index: int) -> skia.Image:
        """Read frame `index`, which must be the one the stream delivers next.

        Raises:
            DecoderError: end of stream (source unreadable).
        """
        if not self._remplit():
            raise DecoderError(
                f"{self.path} : fin de flux à la frame {index} "
                f"(source annoncée à {self.frames} frames) — source illisible ?"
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
        self._tampon[3::BYTES_PER_PIXEL] = self._opaque
        # `kPremul_AlphaType`: alpha is now 255 everywhere so premultiplied and straight coincide, and it is the
        # native alpha type of Skia surfaces: nothing for the composite to convert.
        self._index = index
        self._image = skia.Image.frombytes(
            bytes(self._tampon),
            (self.width, self.height),
            skia.kBGRA_8888_ColorType,
            skia.kPremul_AlphaType,
        )
        return self._image

    def _cle_de_depart(self, index: int) -> int:
        """Return the keyframe from which a seek to `index` restarts ffmpeg.

        STRICTLY before `index`: `_demarre` aims between `index - 1` and `index`, even
        when `index` IS a keyframe. Verified: aiming at keyframe 250 restarts from frame
        0 and costs 472 ms, versus 210 ms for frame 275. No keyframe returns 0 (prudent:
        discourages seeking).
        """
        rang = bisect.bisect_right(self._cles, index - 1) - 1
        return self._cles[rang] if rang >= 0 else 0

    def _vaut_un_saut(self, index: int) -> bool:
        """Return True if seeking to `index` is cheaper than reading forward to it.

        Reading discards the gap THROUGH THE PIPE; seeking pays a process start plus the
        keyframe-to-target gap discarded INSIDE ffmpeg (4x cheaper per frame); see the
        cost constants. The old fixed 72-frame threshold was wrong both ways on the real
        source: it seeked at distance 80 when the keyframe was 230 behind (389 ms versus
        298 ms to read), and read at 70 when the keyframe was right there.
        """
        return (
            COUT_DEMARRAGE
            + COUT_REJET_INTERNE * (index - self._cle_de_depart(index))
            < COUT_REJET_TUBE * (index - self._suivant)
        )

    def image(self, index: int) -> skia.Image:
        """Return frame `index` at native size in `bgr0`; clamped to existing frames.

        One method serves in-order walks and direct access; regime choice is made here.
        """
        index = max(0, min(index, self.frames - 1))
        if index == self._index and self._image is not None:
            return self._image
        if (
            self._proc is None
            # Backwards: a stream does not rewind, nothing to arbitrate.
            or index < self._suivant
            # Ahead: only if the seek is the cheapest (above).
            or self._vaut_un_saut(index)
        ):
            self._demarre(index)
        while self._suivant < index:
            # A little further: decode-and-discard still beats a restart and bridges a gap of a few frames without
            # breaking sequentiality.
            if not self._remplit():
                raise DecoderError(
                    f"{self.path} : fin de flux en avançant vers la frame {index}"
                )
        return self._lit(index)

    def close(self) -> None:
        """Terminate the ffmpeg process, if any.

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
# frame INVISIBLE, and a GIF with all-zero delays gives `tour = 0`, hence a modulo by zero.
DUREE_BRUIT_MS = 10.0
DUREE_PLANCHER_MS = 100.0

# Timestamp step of a frame duration: whole milliseconds. The search tolerance follows as the video's does
# from `time_base`: half the step, because the requested instant comes from a division and may arrive a hair
# under the bound it equals.
TICK_MS = 1.0


class ImageError(RuntimeError):
    """An image open failure naming the source (`Codec.MakeFromData` returns `None` for an unknown format)."""


def _instants_cumules(durees: list[float]) -> list[float]:
    """Return presentation instants in seconds: the cumulative sum of durations (ms), starting at zero.

    Same definition as the video index, but durations come from the file and are
    already in presentation order: nothing to sort.
    """
    instants = [0.0]
    for duree in durees[:-1]:
        instants.append(instants[-1] + duree / 1000.0)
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
            raise ImageError(f"{self.path} : fichier introuvable ou vide")
        self._codec = skia.Codec.MakeFromData(self._data)
        if self._codec is None:
            raise ImageError(f"{self.path} : format d'image non reconnu")
        # `getInfo()`, not `imageInfo()` (which does not exist and raises). `width()`/`height()` are METHODS.
        self._info = self._codec.getInfo()
        self.width = self._info.width()
        self.height = self._info.height()
        self._origine = self._codec.getOrigin()
        self._durees = self._durees_bornees()
        self._instants = _instants_cumules(self._durees)
        # Total duration of one cycle, the period of `loop`'s modulo. Clamping durations guarantees it is NEVER
        # zero (all-zero GIF delays would otherwise divide by zero).
        self.tour = self._instants[-1] + self._durees[-1] / 1000.0
        self._tolerance = max(TOLERANCE_MIN, TICK_MS / 2 / 1000.0)
        # One buffer, reused per frame. The 2nd argument of `getPixels` is a BUFFER (a `bytearray`), never the integer
        # pointer `Bitmap.getPixels()` returns: passing the integer segfaults.
        self._tampon = bytearray(
            self._info.computeByteSize(self._info.minRowBytes())
        )
        self._options = skia.Codec.Options()
        # Memo of decoded frames: a 10-frame GIF shown for two seconds asks for the same ones sixty times. Bounded by
        # the file's frame count, so never a leak.
        self._decoded: dict[int, skia.Image] = {}

    # ── position in time ──

    def _durees_bornees(self) -> list[float]:
        """Return frame durations in milliseconds, CLAMPED before the sum.

        Clamped per duration, not on the cumulative sum: two zero durations would already
        make identical instants and hide the frame between them. `getFrameInfo()` is
        EMPTY for a still, which gets the floor (a zero would make `tour` zero).
        """
        infos = self._codec.getFrameInfo()
        if not infos:
            return [DUREE_PLANCHER_MS]
        return [
            float(info.fDuration)
            if info.fDuration > DUREE_BRUIT_MS
            else DUREE_PLANCHER_MS
            for info in infos
        ]

    @property
    def animee(self) -> bool:
        """Return True for more than one frame; a still is the TRIVIAL case, not a special one."""
        return self._codec.getFrameCount() > 1

    @property
    def instants(self) -> list[float]:
        """Return a copy of the frame presentation instants (seconds), IN ORDER."""
        return list(self._instants)

    def index_at(self, temps: float) -> int:
        """Return the index of the frame visible at source time `temps` (seconds).

        Bisection like video, clamped to existing frames; a still has one index, so this
        returns 0 with no special case.
        """
        index = bisect.bisect_right(self._instants, temps + self._tolerance) - 1
        return max(0, min(index, len(self._instants) - 1))

    def index_for(self, elapsed: float, loop: str) -> int:
        """Return the index of the frame shown `elapsed` seconds after the layer opened.

        Args:
            elapsed: seconds since the layer's `start` (not scene time): the animation
                restarts from its FIRST frame when the layer window opens.
            loop: `'loop'` folds onto one cycle; `'hold'` freezes on the last frame.
        """
        u = elapsed % self.tour if loop == "loop" else min(elapsed, self.tour)
        return self.index_at(u)

    def image_for(self, elapsed: float, loop: str) -> skia.Image:
        """Return the image shown `elapsed` seconds after the layer opened (see `index_for`)."""
        return self.image(self.index_for(elapsed, loop))

    # ── stream ──

    def image_at(self, temps: float) -> skia.Image:
        """Return the image visible at source time `temps` (seconds)."""
        return self.image(self.index_at(temps))

    def image(self, index: int) -> skia.Image:
        """Return frame `index` at NATIVE size and orientation-corrected; clamped to existing frames."""
        index = max(0, min(index, len(self._instants) - 1))
        if index not in self._decoded:
            self._decoded[index] = self._oriente(self._decode(index))
        return self._decoded[index]

    def _decode(self, index: int) -> skia.Image:
        """Decode frame `index` into the reused buffer, then make a Skia image of it.

        Decoding order does not matter (verified: out-of-order frames give right colours
        to within quantization; Skia walks the disposition chain).

        Raises:
            ImageError: the codec fails on this frame.
        """
        self._options.fFrameIndex = index
        resultat = self._codec.getPixels(
            self._info, self._tampon, self._info.minRowBytes(), self._options
        )
        if resultat != skia.Codec.Result.kSuccess:
            raise ImageError(
                f"{self.path} : décodage de l'image {index} en échec "
                f"({skia.Codec.ResultToString(resultat)})"
            )
        return skia.Image.frombytes(
            bytes(self._tampon),
            (self.width, self.height),
            self._info.colorType(),
            self._info.alphaType(),
        )

    def _oriente(self, image: skia.Image) -> skia.Image:
        """Apply the EXIF orientation: the ONLY place that does.

        `Codec.getInfo()` does NOT apply it (measured: a 400x200 JPEG marked 6 still
        reports 400x200; `Image.MakeFromEncoded` gives 200x400). Stills go through here
        too so a rotated JPEG and a GIF agree. The identity (`kTopLeft`) returns the image
        AS IS: a surface pass would resample for nothing.
        """
        if self._origine == skia.EncodedOrigin.kTopLeft_EncodedOrigin:
            return image
        # Pass `self.width` (an integer), not `self._info.width` (a METHOD): the method itself raises an
        # unclear `TypeError`.
        matrix = skia.EncodedOriginToMatrix(self._origine, self.width, self.height)
        # Skia's matrix can place the rotated image at a NON-zero offset (measured: orientation 6 on 400x200 gives
        # bounds [200, 400]x[0, 400]): bring it back to the origin or a quarter of the image would leave the surface.
        # Oriented dimensions are those of the bounds.
        bornes = matrix.mapRect(skia.Rect.MakeWH(self.width, self.height))
        matrix.postTranslate(-bornes.left(), -bornes.top())
        surface = skia.Surface(round(bornes.width()), round(bornes.height()))
        canvas = surface.getCanvas()
        # EXIF rotations are quarter turns: resampling is exact, no interpolation alters colours.
        canvas.clear(skia.Color4f.kTransparent)
        canvas.concat(matrix)
        canvas.drawImage(image, 0, 0)
        return surface.makeImageSnapshot()

    def close(self) -> None:
        """Release the codec and its `Data`: rendering is done for this source."""
        self._decoded.clear()
        self._codec = None
        self._data = None


# ── registry ──
# One decoder per PATH, shared by every layer citing the same source. Without sharing, two layers on one source
# (a background and its overlay) would open two processes and seek one after the other every frame. The registry
# also lets the process survive between `render_frame` calls, which is stateless.
#
# Two registries, one per kind: they close differently (a process to kill versus a pointer to release) and hold
# different state, but `ferme_tout` closes both together so a walk leaves none behind.

_registre: dict[str, VideoDecoder] = {}
_registre_images: dict[str, ImageDecoder] = {}


def decodeur(path: str) -> VideoDecoder:
    """Return the decoder of this source, created on demand and reused."""
    chemin = str(path)
    if chemin not in _registre:
        _registre[chemin] = VideoDecoder(chemin)
    return _registre[chemin]


def decodeur_image(path: str) -> ImageDecoder:
    """Return the decoder of this image, created on demand and reused."""
    chemin = str(path)
    if chemin not in _registre_images:
        _registre_images[chemin] = ImageDecoder(chemin)
    return _registre_images[chemin]


def ferme_tout() -> None:
    """Close every open decoder, at the end of a walk and at exit.

    Called by `frames()` and registered with `atexit` as a safety net: an ffmpeg
    process outliving the render is a leak.
    """
    for decodeur_ouvert in list(_registre.values()):
        decodeur_ouvert.close()
    _registre.clear()
    for decodeur_image_ouvert in list(_registre_images.values()):
        decodeur_image_ouvert.close()
    _registre_images.clear()


atexit.register(ferme_tout)
