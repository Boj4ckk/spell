"""Césure — découpe une suite de runs SHAPÉS en lignes tenant dans une largeur.

Le texte est shapé UNE fois pour tout le paragraphe, puis tranché : le crénage
et les ligatures restent donc ceux du texte complet, et mesurer une tranche ne
coûte qu'une lecture de `positions`. Le prix de ce choix est que la coupe n'est
légale qu'aux frontières de cluster — mais ce sont de toute façon les seuls
endroits où scinder ne casse pas un dessin.

Tout ce module raisonne en INDEX DE CARACTÈRES du texte du paragraphe : les
lignes sont des intervalles `(début, fin)` jusqu'à l'ultime étape, qui les
retranche en runs.
"""

import math
import re

from spell.text.model import Run, WordBreak

SEP = re.compile(r'([^\S\xa0]+)')
SPLITABLE_SEP = re.compile(r'(?<=[-/])')

Span = tuple[int, int]


def _text(runs: list[Run]) -> str:
    return ''.join(run.text for run in runs)


def _spans(runs: list[Run]) -> list[Span]:
    """L'étendue de chaque run dans le texte du paragraphe."""
    return [(run.source, run.source + len(run.text)) for run in runs]


def _x(run: Run, index: int) -> float:
    """Abscisse du pen au caractère `index` du run, lue dans `clusters`.

    On rend la position du PREMIER glyphe dont le cluster atteint `index` :
    couper à l'intérieur d'un cluster est impossible, donc tout index tombe sur
    une frontière et la lecture est exacte. (`positions` inclut `x_offset`, qui
    est nul sur un début de cluster — un `x_offset` ne décale que des marques,
    et une marque n'ouvre jamais un cluster.)
    """
    if index >= len(run.text):
        return run.width
    for k, cluster in enumerate(run.clusters):
        if cluster >= index:
            return run.positions[k]
    return run.width


def _overlap(span: Span, run_span: Span) -> Span:
    """L'intersection de `span` et du run, ramenée en index LOCAUX au run."""
    start, end = span
    left, right = run_span
    return max(start, left) - left, min(end, right) - left


def _width(runs: list[Run], span: Span) -> float:
    """Largeur en pixels de l'intervalle de caractères `span`.

    Les runs sont adjacents et chacun porte ses propres avances : la largeur
    d'une tranche est donc la somme des tranches par run.
    """
    total = 0.0
    for run, run_span in zip(runs, _spans(runs)):
        a, b = _overlap(span, run_span)
        if a < b:
            total += _x(run, b) - _x(run, a)
    return total


def _rstrip(text: str, span: Span) -> Span:
    """`span` privé de ses blancs de fin — ils ne comptent pas dans la mesure."""
    start, end = span
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _units(text: str) -> list[Span]:
    """Les unités insécables du texte, en index de caractères.

    Segmentation latine : on coupe aux blancs sécables (jamais sur une NBSP)
    et après un tiret ou un slash. Les écritures sans séparateurs (CJK) et
    celles qui demandent un shaping contextuel (arabe) réclameraient un vrai
    moteur de layout — c'est pour les accueillir que le mode de césure est un
    `Literal` et non un booléen.

    Les `\\n` ressortent comme des unités à part : la césure DURE est traitée
    par l'appelant, qui ferme la ligne quoi qu'il arrive.
    """
    units: list[Span] = []
    at = 0
    for paragraph in text.split("\n"):
        for chunk in SEP.split(paragraph):
            for unit in SPLITABLE_SEP.split(chunk):
                units.append((at, at + len(unit)))
                at += len(unit)
        units.append((at, at + 1))  # le '\n' lui-même
        at += 1
    return units[:-1]  # le dernier paragraphe n'est suivi d'aucun '\n'


def _breakpoints(runs: list[Run], span: Span) -> list[int]:
    """Les index où scinder `span` est légal : les frontières de cluster.

    HarfBuzz ne garantit aucune correspondance 1-pour-1 : `fi` ligaturé est un
    glyphe pour deux caractères, `👨‍👩‍👧` un glyphe pour huit. Les débuts de
    cluster sont donc les seuls points de coupe qui ne coupent pas un dessin.
    """
    start, end = span
    points = {start, end}
    for run, (left, _) in zip(runs, _spans(runs)):
        points |= {left + c for c in run.clusters if start < left + c < end}
    return sorted(points)


def _break_word(runs: list[Run], span: Span, max_width: float) -> list[Span]:
    """Scinde un mot trop long, au cluster — le dernier recours de `break-word`."""
    lines: list[Span] = []
    start = cut = span[0]
    for point in _breakpoints(runs, span)[1:]:
        # `cut == start` : la ligne est encore vide, on garde au moins un
        # cluster, sinon un cluster plus large que la boîte boucle sans fin.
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
    """Découpe en lignes tenant dans ``max_width``, gloutonnement."""
    text = _text(runs)
    lines: list[Span] = []
    start = end = 0

    for unit in _units(text):
        if text[unit[0]:unit[1]] == "\n":
            # Césure DURE : chaque paragraphe se remplit pour son compte, donc
            # la ligne se ferme ici quoi qu'il reste de place.
            lines.append(_rstrip(text, (start, end)))
            start = end = unit[1]
            continue

        if _width(runs, _rstrip(text, (start, unit[1]))) <= max_width:
            end = unit[1]
            continue

        if end > start:
            lines.append(_rstrip(text, (start, end)))

        if text[unit[0]:unit[1]].isspace():
            start = end = unit[1]  # le blanc de césure est mangé, comme en CSS
            continue

        # Le mot est seul sur sa ligne et déborde encore. Les morceaux pleins
        # deviennent des lignes, le reliquat reste ouvert pour que les mots
        # suivants s'y accrochent (comportement CSS).
        if word_break == "break_word":
            *filled, last = _break_word(runs, unit, max_width)
            lines += filled
            start, end = last
        else:  # normal — un mot ne se coupe jamais, il déborde entier
            start, end = unit

    lines.append(_rstrip(text, (start, end)))
    return lines


def _wrap_balanced(
    runs: list[Run],
    max_width: float,
    word_break: WordBreak = "break_word",
) -> list[Span]:
    """Répartit les lignes aussi également que possible, comme `text-wrap: balance`.

    Chrome ne calcule pas les césures : il cherche par dichotomie la plus
    PETITE largeur qui ne force pas de ligne supplémentaire, puis wrappe
    gloutonnement à cette largeur — ce qui redistribue les mots et supprime le
    mot orphelin. Au-delà de six lignes il abandonne (coût), et rend du glouton
    pur : on reproduit, sinon la preview et le rendu divergeraient.
    """
    lines = _wrap_greedy(runs, max_width, word_break)
    n = len(lines)
    lo, hi = 0, max_width
    # Une largeur infinie (`box_mode='point'`) n'a pas de dichotomie à faire :
    # il n'y a de toute façon qu'une ligne par paragraphe.
    if n <= 1 or n > 6 or math.isinf(max_width):
        return lines
    while hi - lo > 1:
        mid = (lo + hi) / 2
        # `hi` reste toujours une largeur qui TIENT en n lignes, `lo` jamais :
        # c'est l'invariant qui fait qu'on renvoie `hi` à la fin.
        if len(_wrap_greedy(runs, mid, word_break)) <= n:
            hi = mid
        else:
            lo = mid
    return _wrap_greedy(runs, hi, word_break)


def _slice_run(run: Run, a: int, b: int) -> Run:
    """Le sous-run des caractères `[a, b)` — glyphes retenus par leur cluster."""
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
    )


def _slice(runs: list[Run], span: Span) -> list[Run]:
    """Les runs d'une ligne : chaque run d'origine réduit à sa part de `span`."""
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
    """Les lignes d'un paragraphe shapé, chacune sous forme de runs."""
    return [_slice(runs, span) for span in _wrap_balanced(runs, max_width, word_break)]
