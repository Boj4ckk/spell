# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `StackedTitleContent`: a column of centred lines painted like CSS boxes and layers (glyph layers
  with gradients, outline, shadows, filters, clip and transform; background boxes with fills, borders,
  shadows, masks, backdrop blur and their own animation). See `spell/scene/stack.py`.
- `color_mix` and `box_opacity` tracks on the units of a stacked title.
- `Outline(round_join=True)` rounds the corners of a stacked title's outline; mitred by default.
- `TitleLine.unit_box_radius` and `unit_box_overhang` round the box behind a stacked title's unit and
  widen it on the left and right, without moving the text; square and flush by default.
- A letter of a stacked title that only moves, turns, grows or fades is painted once and its picture
  placed, within a 64 MB budget (`spell.render.stack.SPRITE_BYTES`, 0 to paint vectors).
- `spell.io.close_sources(paths)`: close the decoders of some sources. `frames()` now closes only those
  of its own scene (and none another walk in progress still reads), so renders in several threads of one
  process no longer kill each other's ffmpeg; opening and reading a decoder are thread-safe.
- The raster cache, the letter pictures and the track memory can be shared by renders running in
  several threads; their locks are never held while something is drawn.
- `AudioClip.speed`: the source is consumed `speed x` faster than timeline time.
  Factors outside ffmpeg's 0.5..2.0 `atempo` range become a chain of legal ones.
- `encode(video_options=, mux_options=)`: extra ffmpeg output arguments (`Sequence[str]`, empty by
  default, so the command is unchanged) for the video-encoding pass and for the pass that writes
  the final container. A scene without audio has a single pass, which gets both.

### Changed

- Several `TextAnimator`s with `box='box'` on the same unit level are composed per property into one
  transform, one filter and one clip, instead of stacking their matrices and filters.
- A keyframe track is sorted and bounded once, not at every frame: a baked track of thousands of keys
  costs what a short one does. A list or a keyframe edited afterwards is read again.

- The audio graph applies the gain and MIXES: one uniform chain per clip
  (`aformat`, `atrim`, `asetpts`, `atempo`, `apad`, `adelay`, `volume`) then
  `amix=normalize=0`, instead of concatenating contiguous clips. Sounds can now
  be placed anywhere on the timeline and overlap; non-overlapping clips sum to
  what the concatenation produced, byte for byte (three PCM digests pin it).
  `aformat` comes FIRST because every window is counted in samples: conforming
  afterwards would rescale a 44.1 kHz source's window.
- Placement is sample-exact (`adelay=<n>S`), not rounded to the millisecond.
- A clip whose file is missing is dropped; the render goes on.
- `build_command` no longer raises on `gain != 1.0`.
- Test suite of 148 checks. Without `SPELL_FONTS_DIR`, 95 pass and 53 are
  skipped, none fails.

### Fixed

- Stacked titles, matched against Chromium under `text-rendering: geometricPrecision`: the baseline
  takes Blink's rounding (it sat one pixel low for about half the sizes) and glyphs are unhinted; a
  mask no longer leaves the antialiased rim of a turned box; an animated line moves inside the
  line's own transform; units, box animations and the whole layer compose `translate scale rotate
  skew` then the 3D tilt, under one perspective. Other contents keep their order.
- A variable font now opens at the weight its file name declares (`-bold`, `-700`), in shaping and
  drawing alike; it used to render its default instance. This changes the pixels of titles using one.
- The margin of an animated background no longer ignores a tilt on both axes without perspective.

## [0.1.0] - 2026-12-14

First versioned state. No git tag is attached yet.

### Added

- Declarative scene model: 25 dataclasses split across 6 modules (`scene/`),
  checked field by field (117 fields) against the code they were extracted
  from, plus the shared math in `contracts/` (`frame_state` identical on 6,720
  tuples).
- Rendering engine moved as is: `render/` (composition, Skia rasterisation,
  rasterisation cache bounded in bytes and in entries, grouping, easings,
  overlays), `text/` (HarfBuzz shaping, wrapping, placement, font registry) and
  `io/` (decoding through a long-lived ffmpeg process, encoding, audio tracks).
- Font registry driven by the `SPELL_FONTS_DIR` environment variable or
  `spell.text.registry.set_fonts_dir()`. No font is embedded. Without a fonts
  folder, a title is not drawn and a warning is logged; nothing raises.
- Eleven pure helpers in `build/`: `title`, `clip`, `image`, `solid`,
  `zoom_punch`, `zoom_in`, `zoom_out`, `shake`, `shake_zoom`, `pulse`, `stack`.
  Each returns the same object as the hand-built equivalent; one equality test
  per helper enforces it.
- Test suite of 136 checks (103 ported, 33 for the helpers). Without
  `SPELL_FONTS_DIR`, 83 pass and 53 are skipped, none fails. The full suite
  passes on Python 3.11, 3.12, 3.13, 3.14 and 3.15.
- `spell.__version__`, read from the installed package metadata (single source
  of truth in `pyproject.toml`); `0+unknown` when the package is not installed.
- `py.typed` marker (PEP 561), shipped in the wheel.
- Package metadata: readme, keywords, classifiers (Python 3.11 to 3.15),
  repository URL.
- GitHub Actions workflow with two jobs: the full suite on the Python matrix
  with fonts fetched from a pinned `google/fonts` commit, and the suite without
  fonts to prove the degradation path.

### Notes

- Pixel-identical output against the original compositor over 120 frames
  (0 divergences); the encoded mp4 of the reference scene is byte-identical.
- No benchmark exists, and no performance claim is made.
