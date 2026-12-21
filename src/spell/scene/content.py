"""What a layer SHOWS: title, video, image, group, solid fill, plus colour-keying.

`Word` lives here (re-exported by `scene.scene`): `TitleContent` needs it at
definition time, and defining it in `scene.scene` would create an import cycle.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Literal, Optional, Union

from .stack import StackedTitleContent
from .style import Background, Caret, Style

if TYPE_CHECKING:
    from .anim import TextAnimator
    from .layer import Layer


# Same values as `spell.text.model.WordBreak`, duplicated so the scene model depends on no text engine.
WordBreak = Literal['normal', 'break_word']

# In-word breaking, with CSS `word-break` values. A `Literal`, not a bool: scripts without
# separators (CJK) need `break_all` / `keep_all`, which a yes/no cannot express.
#   'normal'     a word is never split, it overflows whole
#   'break_word' split at the character, as a last resort


@dataclass
class Word:
    text:str
    start: float
    end: float


@dataclass
class SolidContent:
    """A flat fill in the layer's box, with everything a `Style` can do.

    It carries a `Style`, not a bare colour: gradients, multiple strokes and shadows,
    glows. `shape` is `'circle'` (inscribed ellipse) or `'rect'`. `radius` is PERCENT
    of the SCENE HEIGHT, like stroke width, not EM like `Background.radius` (no font).
    """
    style: Style
    shape: Literal['rect', 'circle'] = 'rect'
    radius: float = 0.0


@dataclass
class TitleContent:
    text: str
    font_id: str
    font_size: float
    style: Style
    horizontal_align: Literal['left','center','right'] = 'center'
    vertical_align: Literal['top','center','bottom'] = 'center'
    background: Optional[Background] = None
    box_mode: Literal['box','point'] = 'box'
    overflow: Literal['visible','clip','grow'] = 'visible'
    word_break: WordBreak = 'break_word'
    words: Optional[List[Word]] = None
    # Word-by-word karaoke: style of the ACTIVE word at the rendered instant. One alternate style for
    # the whole title (a `Word` carries only timing). None renders the title as one piece even when
    # `words` is set, so the front end can send only timings.
    active_style: Optional[Style] = None
    # Text animators: animated properties crossed with a range selector. A property of the TEXT, not
    # the layer. Empty by default: with no selector every title is drawn exactly as without animators
    # (the rasterizer's bit-exact gate).
    animators: List["TextAnimator"] = field(default_factory=list)
    # Caret at the boundary of the revealed text (see `Caret`). On the TITLE, since the text carries
    # the unit boundaries it snaps to. `None` is the bit-exact path: no stroke, no margin.
    caret: Optional[Caret] = None
    # Extra space after EVERY character, in EM of the font size (CSS `letter-spacing`, so it follows the title size).
    # The last character and spaces count too: n characters add n times the spacing. Negative tightens; 0 is bit-exact.
    letter_spacing: float = 0.0

@dataclass
class SourceZone:
    """The region of the source a video layer LOOKS AT, in PERCENT of the source frame.

    Cropping the output box afterwards cannot recover what was never read. PERCENTAGES
    like `Layer.x`, so it follows the source resolution. With
    `VideoContent.source_zone is None` the whole source is read, bit-identical to the
    zone-less behaviour.
    """
    x: float = 0.0
    y: float = 0.0
    width: float = 100.0
    height: float = 100.0


@dataclass
class VideoContent:
    """A video source placed in the layer's box.

    `source_start` is the offset BETWEEN THE TWO TIMES: a layer active on
    `[start, end)` shows the source at `source_start + (t - start)`. Explicit because
    the two coincide only by chance. No speed, no loop (each needs its own decision).

    No audio, measured: the parser makes one layer per (segment x zone pair), so the
    two layers of the normal camera+gameplay case share `(path, source_start)`; audio
    on the content would be mixed TWICE (+6.02 dB, a flanger if branches round
    differently), four times with four zones. Audio lives in `Scene.audio`.
    """
    path: str
    source_start: float = 0.0
    # How the image fills the box when aspect ratios differ, as CSS `object-fit`:
    #   'cover'   fills the box, overflow cropped and centred (portrait edit from a landscape source)
    #   'contain' the whole image fits, with bars
    #   'stretch' distorted to fill
    fit: Literal['cover', 'contain', 'stretch'] = 'cover'
    # Portion of the source to read (see `SourceZone`), or None for the whole frame. ORDER matters:
    # the zone is cut FIRST, then `fit` fits it to the box; the reverse would frame the whole image
    # before cutting and show part of the neighbouring zone when aspect ratios differ.
    source_zone: Optional[SourceZone] = None
    # Box mask. `'circle'` inscribes the ellipse (floating camera bubble); `'rect'` and `None` mask
    # nothing. On the content, not on `Layer`: it is a property of the source, and a title has none.
    shape: Optional[Literal['circle', 'rect']] = None


@dataclass
class ImageContent:
    """An image placed in the layer's box, still OR animated: one type.

    `fit` defaults to `'contain'`, not video's `'cover'`: a cut-out sticker would lose
    a corner. `loop` defaults to `'loop'`, not hold: a video has an INTENDED duration,
    a GIF an ACCIDENTAL one; looping matches the preview and the production chain
    (`stream_loop=-1`).
    """

    path: str
    fit: Literal['cover', 'contain', 'stretch'] = 'contain'
    loop: Literal['loop', 'hold'] = 'loop'
    # Box mask, same values as `VideoContent.shape`.
    shape: Optional[Literal['circle', 'rect']] = None


@dataclass
class GroupContent:
    """A GROUP layer: CHILDREN composed together, then attenuated.

    Like After Effects precomposition or an SVG `<g>`: composition comes FIRST, group
    opacity AFTER (two overlapping children at 50% show the background through the
    top one; in a 50% group they give their composition, uniformly attenuated).
    Children are FULL `Layer`s with geometry in PERCENT of the SCENE, not of the group
    box (a second grid would give `Layer.width` two meanings). A group has no pixels
    of its own; its box only locates the PIVOT of its `Transform`.
    """
    children: List["Layer"] = field(default_factory=list)


Content = Union[TitleContent, VideoContent, ImageContent, GroupContent, SolidContent, StackedTitleContent]


@dataclass
class ColorKey:
    """Make transparent whatever RESEMBLES a colour (green screen).

    ffmpeg's `chromakey` uses an ABSOLUTE radius in the chrominance plane, where every
    NEUTRAL pixel (grey, white, smoke) sits at the centre: its distance to the key is
    exactly the key's SATURATION, so one setting eats smoke under a weak key and spares
    it under a strong one. Production tuned similarity 0.12 and blend 0.15 by eye after
    a "careful" 0.22 / 0.08 reduced an explosion asset to a few orange spots.

    Here `tolerance` and `softness` are FRACTIONS of the key-to-neutral chroma
    distance, so a neutral pixel is at distance 1.0 from ANY key and a setting
    transposes between backdrops.

      - `tolerance`: below it the pixel is background, alpha 0.
      - `softness`: ramp width above `tolerance`; opaque from `tolerance + softness`.
        At 0 the edge snaps and the matte is stair-stepped.
      - `despill`: share of the residual colour cast removed from KEPT pixels, for the
        KEY'S hue at constant luminance (ffmpeg's `despill` knows only green and
        blue). 0 removes nothing, 1 all the part aligned with the key.

    Defaults (0.4 / 0.4 / 1.0) transpose the production settings: under the `0x00A000`
    key they targeted, absolute 0.12 and 0.15 are 0.36 and 0.45 of that distance.
    A NEUTRAL key (a grey) is rejected when the filter is built: no denominator.
    """
    color: str
    tolerance: float = 0.4
    softness: float = 0.4
    despill: float = 1.0
