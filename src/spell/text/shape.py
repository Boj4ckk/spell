"""Shaping: from a run's text to GLYPHS and their positions.

The step `drawString` skips: Skia reads only `cmap` and `hmtx` and ignores `GSUB`
(which drawings: ligatures, `ccmp`, flags, ZWJ families) and `GPOS` (where:
`kern`, `mark`, `mkmk`), giving correct but badly drawn text. HarfBuzz reads both
tables but draws nothing: it returns glyph ids that Skia pushes into a `TextBlob`.

No BiDi: Arabic and Hebrew come out reversed. It would go here (`buf.direction`
is already guessed); what remains is reordering a line's runs per UAX#9.
"""

import uharfbuzz as hb

from spell.text.model import Run


def shape(run: Run) -> Run:
    """Fill `glyphs`, `positions`, `clusters`, `offsets_y` and `width`; mutate and return the run.

    `info.cluster` traces each glyph to its source character, which lets wrapping
    split inside a run: the mapping is 1-to-1 in neither direction (a `fi` ligature
    is 1 glyph for 2 characters, a family emoji 1 glyph for 8).
    """
    buf = hb.Buffer()
    buf.add_str(run.text)
    buf.guess_segment_properties()  # script, direction and language inferred from the text
    # CSS turns ligatures off as soon as letters are spaced (they would glue what the spacing pulls apart).
    features = {"liga": False, "clig": False} if run.letter_spacing else None
    hb.shape(run.font.hb, buf, features)

    # `font.scale` stays (upem, upem): advances come out in font units, scaled to pixels by this
    # one float multiplication.
    scale = run.font.size / run.font.upem

    # Spacing in font units, added after the LAST glyph of each cluster (so after every character, the final
    # one and spaces included, as CSS does) and therefore inside the advances that wrapping reads.
    spacing = run.letter_spacing * run.font.upem
    infos = buf.glyph_infos

    glyphs, positions, clusters, offsets_y = [], [], [], []
    pen = 0
    for k, (info, pos) in enumerate(zip(infos, buf.glyph_positions)):
        # `codepoint` holds a GLYPH ID here, not a Unicode codepoint: after shaping the buffer changed nature.
        glyphs.append(info.codepoint)
        clusters.append(info.cluster)
        positions.append((pen + pos.x_offset) * scale)
        # HarfBuzz counts y upward, the Skia canvas downward.
        offsets_y.append(-pos.y_offset * scale)
        pen += pos.x_advance
        if k + 1 == len(infos) or infos[k + 1].cluster != info.cluster:
            pen += spacing

    run.glyphs, run.positions = glyphs, positions
    run.clusters, run.offsets_y = clusters, offsets_y
    run.width = pen * scale
    return run
