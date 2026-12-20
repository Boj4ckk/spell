"""Line breaking: split SHAPED runs into lines that fit a width.

The paragraph is shaped ONCE then sliced, so kerning and ligatures stay those of
the full text and measuring a slice is a read of `positions`. Cuts are legal only
at cluster boundaries, the only places splitting breaks no drawing. Everything
here reasons in CHARACTER INDICES of the paragraph text: lines are `(start, end)`
intervals until the last step slices them into runs.
"""

import math
import re

from spell.text.model import Run, WordBreak

SEP = re.compile(r'([^\S\xa0]+)')
# Only after a hyphen: Chromium cuts there (UAX #14 class BA opens a break opportunity) but NOT after a slash (class SY
# opens none), so `a/b/c` is one unbreakable word that `break-word` then cuts anywhere.
SPLITABLE_SEP = re.compile(r'(?<=-)')

Span = tuple[int, int]


def _text(runs: list[Run]) -> str:
    return ''.join(run.text for run in runs)


def _spans(runs: list[Run]) -> list[Span]:
    """Return the extent of each run in the paragraph text."""
    return [(run.source, run.source + len(run.text)) for run in runs]


def _x(run: Run, index: int) -> float:
    """Return the pen x at character `index` of the run, read from `clusters`.

    Takes the FIRST glyph whose cluster reaches `index`: cutting inside a cluster is
    impossible, so any index lands on a boundary and the read is exact (`positions`
    includes `x_offset`, zero at a cluster start since only marks are offset).
    """
    if index >= len(run.text):
        return run.width
    for k, cluster in enumerate(run.clusters):
        if cluster >= index:
            return run.positions[k]
    return run.width


def _overlap(span: Span, run_span: Span) -> Span:
    """Return the intersection of `span` and the run, as indices LOCAL to the run."""
    start, end = span
    left, right = run_span
    return max(start, left) - left, min(end, right) - left


def _width(runs: list[Run], span: Span) -> float:
    """Return the pixel width of the character interval `span` (sum of per-run slices)."""
    total = 0.0
    for run, run_span in zip(runs, _spans(runs)):
        a, b = _overlap(span, run_span)
        if a < b:
            total += _x(run, b) - _x(run, a)
    return total


def _rstrip(text: str, span: Span) -> Span:
    """Return `span` minus trailing whitespace, which does not count in measurement."""
    start, end = span
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _units(text: str) -> list[Span]:
    """Return the unbreakable units of the text, as character indices.

    Latin segmentation: cut at breakable whitespace (never a NBSP) and after a hyphen
    (not a slash, see `SPLITABLE_SEP`). Scripts without separators (CJK) or needing contextual shaping (Arabic)
    would require a real layout engine; that is why the break mode is a `Literal`,
    not a bool. Newlines come out as units of their own: the HARD break is handled by
    the caller, which closes the line regardless.
    """
    units: list[Span] = []
    at = 0
    for paragraph in text.split("\n"):
        for chunk in SEP.split(paragraph):
            for unit in SPLITABLE_SEP.split(chunk):
                units.append((at, at + len(unit)))
                at += len(unit)
        units.append((at, at + 1))  # the newline itself
        at += 1
    return units[:-1]  # the last paragraph is not followed by a newline


def _breakpoints(runs: list[Run], span: Span) -> list[int]:
    """Return the indices where splitting `span` is legal: cluster boundaries.

    HarfBuzz guarantees no 1-to-1 mapping (a `fi` ligature is one glyph for two
    characters, a family emoji one for eight), so cluster starts are the only cuts
    that do not cut a drawing.
    """
    start, end = span
    points = {start, end}
    for run, (left, _) in zip(runs, _spans(runs)):
        points |= {left + c for c in run.clusters if start < left + c < end}
    return sorted(points)


def _break_word(runs: list[Run], span: Span, max_width: float) -> list[Span]:
    """Split a too-long word at the cluster: the last resort of `break-word`."""
    lines: list[Span] = []
    start = cut = span[0]
    for point in _breakpoints(runs, span)[1:]:
        # `cut == start`: the line is still empty, keep at least one cluster, or a cluster wider than the box
        # loops forever.
        if cut == start or _width(runs, (start, point)) <= max_width:
            cut = point
            continue
        lines.append((start, cut))
        start, cut = cut, point
    lines.append((start, cut))
    return lines


def _wrap_greedy(
    runs: list[Run],
    max_width: float,
    word_break: WordBreak = "break_word",
) -> list[Span]:
    """Return lines fitting `max_width` (pixels), greedily."""
    text = _text(runs)
    lines: list[Span] = []
    start = end = 0

    for unit in _units(text):
        if text[unit[0]:unit[1]] == "\n":
            # HARD break: each paragraph fills on its own, so the line closes here however much room is left.
            lines.append(_rstrip(text, (start, end)))
            start = end = unit[1]
            continue

        if _width(runs, _rstrip(text, (start, unit[1]))) <= max_width:
            end = unit[1]
            continue

        if end > start:
            lines.append(_rstrip(text, (start, end)))

        if text[unit[0]:unit[1]].isspace():
            start = end = unit[1]  # the breaking blank is eaten, as in CSS
            continue

        # The word is alone on its line and still overflows. Full pieces become lines, the remainder stays open
        # so following words attach to it (CSS behaviour).
        if word_break == "break_word":
            *filled, last = _break_word(runs, unit, max_width)
            lines += filled
            start, end = last
        else:  # normal: a word is never split, it overflows whole
            start, end = unit

    lines.append(_rstrip(text, (start, end)))
    return lines


def _wrap_scored(runs: list[Run], max_width: float, n: int) -> list[Span] | None:
    """Split the text into exactly `n` lines whose widths are closest to the mean, or None if impossible.

    Chrome's `text-wrap: balance` is not "greedy at a narrower width": it scores the candidate breaks and keeps the
    cheapest, so it moves words DOWN from a full line to a short one even when the greedy fill at the bisected width
    would have kept them (`Tout en MAJUSCULES / pour voir si la casse / change la coupe du texte`: the greedy-at-
    minimal-width answer puts `pour` on the first line and leaves the last one short). The cost of a line is its squared
    distance to the mean width (total / n), the last line included; no line may exceed `max_width`.
    Returns None when a single unit already overflows (a word to break) or when a hard newline is present: those stay
    with the greedy fill, where `break-word` and paragraph ends are handled.
    """
    text = _text(runs)
    if "\n" in text:
        return None
    units = [u for u in _units(text) if not text[u[0]:u[1]].isspace()]
    m = len(units)
    if m < n or any(_width(runs, u) > max_width for u in units):
        return None
    mean = _width(runs, (units[0][0], units[-1][1])) / n
    inf = math.inf
    # best[k][j]: cheapest cost of laying out the first j units on k lines; cut[k][j]: where the k-th line starts.
    best = [[inf] * (m + 1) for _ in range(n + 1)]
    cut = [[0] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for k in range(1, n + 1):
        for j in range(k, m + 1):
            for i in range(k - 1, j):
                if best[k - 1][i] == inf:
                    continue
                width = _width(runs, (units[i][0], units[j - 1][1]))
                if width > max_width:
                    continue
                cost = best[k - 1][i] + (width - mean) ** 2
                if cost < best[k][j]:
                    best[k][j], cut[k][j] = cost, i
    if best[n][m] == inf:
        return None
    lines: list[Span] = []
    j = m
    for k in range(n, 0, -1):
        i = cut[k][j]
        lines.append((units[i][0], units[j - 1][1]))
        j = i
    return lines[::-1]


def _wrap_balanced(
    runs: list[Run],
    max_width: float,
    word_break: WordBreak = "break_word",
) -> list[Span]:
    """Return lines spread as evenly as possible, like CSS `text-wrap: balance`.

    The line count is that of the greedy fill (balance never adds a line). Beyond six lines Chrome gives up (cost) and
    returns plain greedy; reproduced, or the preview and render would diverge. Within that, `_wrap_scored` picks the
    breaks; when it cannot (hard newline, a word wider than the box) the greedy fill is kept.
    """
    lines = _wrap_greedy(runs, max_width, word_break)
    n = len(lines)
    # An infinite width (`box_mode='point'`) needs no balancing: there is one line per paragraph anyway.
    if n <= 1 or n > 6 or math.isinf(max_width):
        return lines
    return _wrap_scored(runs, max_width, n) or lines


def _slice_run(run: Run, a: int, b: int) -> Run:
    """Return the sub-run of characters `[a, b)`, glyphs kept by cluster."""
    keep = [k for k, c in enumerate(run.clusters) if a <= c < b]
    x0 = _x(run, a)
    return Run(
        font=run.font,
        text=run.text[a:b],
        source=run.source + a,
        width=_x(run, b) - x0,
        glyphs=[run.glyphs[k] for k in keep],
        positions=[run.positions[k] - x0 for k in keep],
        clusters=[run.clusters[k] - a for k in keep],
        offsets_y=[run.offsets_y[k] for k in keep],
        letter_spacing=run.letter_spacing,
    )


def _slice(runs: list[Run], span: Span) -> list[Run]:
    """Return a line's runs: each original run reduced to its share of `span`."""
    out = []
    for run, run_span in zip(runs, _spans(runs)):
        a, b = _overlap(span, run_span)
        if a < b:
            out.append(_slice_run(run, a, b))
    return out


def wrap(
    runs: list[Run],
    max_width: float,
    word_break: WordBreak = "break_word",
) -> list[list[Run]]:
    """Return the lines of a shaped paragraph, each as a list of runs; `max_width` in pixels, `math.inf` for none."""
    return [_slice(runs, span) for span in _wrap_balanced(runs, max_width, word_break)]
