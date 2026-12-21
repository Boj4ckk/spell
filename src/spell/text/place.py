"""Placement: stack lines and set each run on its own.

Last engine layer and the only one the compositor calls: `layout()`. In the
output `y = 0` is the TOP of the text block and `x = 0` its left edge; placing the
block in a box (alignment, auto-fit) is the caller's job. Line spacing is not read
here but passed in: it is a contract shared with the front end's preview
(`line-height * font-size`).
"""

import skia

from spell.text.fonts import Font, base_font
from spell.text.model import Line, Run, TextLayout
from spell.text.runs import itemize
from spell.text.shape import shape
from spell.text.wrap import WordBreak, wrap


def _vmetrics(runs: list[Run], base: Font) -> tuple[float, float]:
    """Return (ascent, descent) of a line: the MAXIMUM over its runs.

    A line mixing Anton and Noto Color Emoji takes the taller font or the emoji would
    overflow its spacing. Skia's ascent is negative (ink rises above the baseline),
    hence `min`. An empty line has no run: it takes the base font's metrics.
    """
    metrics = [run.font.skia.getMetrics() for run in runs] or [base.skia.getMetrics()]
    return min(m.fAscent for m in metrics), max(m.fDescent for m in metrics)


def _run_ink(run: Run) -> skia.Rect:
    """Return a run's ink box, relative to its line origin.

    Bounds come from Skia (FreeType) because it draws: layout metrics would not
    do, as the background box and effect padding must hug where pixels REALLY fall.
    """
    ink = skia.Rect.MakeEmpty()
    for rect, x, dy in zip(
        run.font.skia.getBounds(run.glyphs), run.positions, run.offsets_y
    ):
        ink.join(rect.makeOffset(run.dx + x, dy))
    return ink


def _line_ink(runs: list[Run]) -> skia.Rect:
    ink = skia.Rect.MakeEmpty()
    for run in runs:
        ink.join(_run_ink(run))
    return ink


def _place_runs(runs: list[Run]) -> float:
    """Set runs end to end on their line and return the total advance."""
    dx = 0.0
    for run in runs:
        run.dx = dx
        dx += run.width
    return dx


def block_ink(layout: TextLayout) -> skia.Rect:
    """Return the ink of the whole block, lines taken at their CURRENT position.

    Call again after moving lines (alignment in a box): a block's ink is meaningless
    independent of where it sits.
    """
    ink = skia.Rect.MakeEmpty()
    for line in layout.lines:
        ink.join(line.ink.makeOffset(line.x, line.baseline))
    return ink


def place(lines: list[list[Run]], leading: float, base: Font) -> TextLayout:
    """Stack lines of shaped runs into a block whose top is `y = 0`.

    Args:
        leading: baseline-to-baseline spacing, pixels.
        letter_spacing: extra advance after every character, em.

    Baselines are evenly spaced by `leading`; font metrics only place the FIRST one
    and measure block height. Spacing by each line's ink would make leading jump as
    letters are typed; CSS `line-height` does not.
    """
    placed: list[Line] = []
    baseline = descent = 0.0
    for index, runs in enumerate(lines):
        ascent, descent = _vmetrics(runs, base)
        baseline = baseline + leading if index else -ascent
        placed.append(
            Line(
                runs=runs,
                x=0.0,
                baseline=baseline,
                width=_place_runs(runs),
                ink=_line_ink(runs),
            )
        )

    layout = TextLayout(lines=placed, ink=skia.Rect.MakeEmpty(), height=0.0)
    layout.ink = block_ink(layout)
    layout.height = baseline + descent
    return layout


def layout(
    text: str,
    font_id: str,
    size: float,
    max_width: float,
    leading: float,
    word_break: WordBreak = "break_word",
    letter_spacing: float = 0.0,
    isolate_letters: bool = False,
) -> TextLayout:
    """Return the laid-out block for raw text: the engine's six layers chained.

    Args:
        size: font size, pixels.
        max_width: pixels; `math.inf` gives "point text": no soft wrap, only newlines
            close a line, and the block is as wide as its text.
        leading: baseline-to-baseline spacing, pixels.
        isolate_letters: shape every letter on its own (no kerning nor ligature between letters), as
            CSS does when each is an `inline-block`. Break opportunities are unchanged.
    """
    runs = [shape(run) for run in itemize(text, font_id, size, letter_spacing, isolate_letters)]
    return place(wrap(runs, max_width, word_break), leading, base_font(font_id, size))
