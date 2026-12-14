"""Placement — empile les lignes et pose chaque run sur la sienne.

Dernière couche du moteur, et la seule que le compositeur appelle : `layout()`.
En sortie, `y = 0` est le HAUT du bloc de texte et `x = 0` son bord gauche ;
placer ce bloc dans une boîte (alignement, auto-fit) est l'affaire de
l'appelant, qui seul connaît la boîte.

L'interligne n'est pas lu ici, il arrive en paramètre : c'est un contrat partagé
avec la preview du front (`line-height × font-size`), et le moteur de texte n'a
pas à connaître `config/` pour ça.
"""

import skia

from spell.text.fonts import Font, base_font
from spell.text.model import Line, Run, TextLayout
from spell.text.runs import itemize
from spell.text.shape import shape
from spell.text.wrap import WordBreak, wrap


def _vmetrics(runs: list[Run], base: Font) -> tuple[float, float]:
    """(ascendante, descendante) d'une ligne : le MAXIMUM sur ses runs.

    Une ligne qui mêle Anton et Noto Color Emoji prend la plus haute des deux
    polices, sinon l'emoji dépasserait de son interligne. L'ascendante est
    négative chez Skia (l'encre monte au-dessus de la baseline), d'où le `min`.

    Une ligne vide n'a aucun run : elle prend les métriques de la police de
    base, pour que sa hauteur reste celle d'une ligne de texte.
    """
    metrics = [run.font.skia.getMetrics() for run in runs] or [base.skia.getMetrics()]
    return min(m.fAscent for m in metrics), max(m.fDescent for m in metrics)


def _run_ink(run: Run) -> skia.Rect:
    """La boîte d'encre d'un run, relative à l'origine de sa ligne.

    Les bornes viennent de Skia (donc de FreeType) parce que c'est lui qui
    tracera. Les métriques de mise en page ne feraient pas l'affaire ici : on
    mesure où les pixels tombent VRAIMENT, pour que la boîte de fond et le
    padding des effets collent au texte.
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
    """Pose les runs bout à bout sur leur ligne et rend l'avance totale."""
    dx = 0.0
    for run in runs:
        run.dx = dx
        dx += run.width
    return dx


def block_ink(layout: TextLayout) -> skia.Rect:
    """L'encre de tout le bloc, lignes prises à leur position COURANTE.

    À rappeler après avoir déplacé les lignes (alignement dans une boîte) :
    l'encre d'un bloc n'a pas de sens indépendamment de là où il est posé.
    """
    ink = skia.Rect.MakeEmpty()
    for line in layout.lines:
        ink.join(line.ink.makeOffset(line.x, line.baseline))
    return ink


def place(lines: list[list[Run]], leading: float, base: Font) -> TextLayout:
    """Empile des lignes de runs shapés en un bloc dont le haut est `y = 0`.

    Les baselines sont régulièrement espacées de `leading` ; les métriques de la
    fonte ne servent qu'à poser la PREMIÈRE et à mesurer la hauteur du bloc.
    Espacer selon l'encre de chaque ligne ferait sauter l'interligne au fil des
    lettres tapées — le `line-height` du CSS n'a pas ce défaut, et le contrat
    partagé avec la preview le suit.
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
) -> TextLayout:
    """Du texte brut au bloc mis en page — les six couches du moteur enchaînées.

    `max_width = math.inf` donne du « point text » : plus de césure douce, seuls
    les `\\n` ferment une ligne, et le bloc fait la largeur de son texte.
    """
    runs = [shape(run) for run in itemize(text, font_id, size)]
    return place(wrap(runs, max_width, word_break), leading, base_font(font_id, size))
