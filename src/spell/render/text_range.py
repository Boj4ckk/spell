"""Le poids d'un sélecteur de plage — SUR QUELLE PORTION du texte un animateur agit.

After Effects, Lottie et Skottie décrivent tous la même chose, et ce n'est pas une
liste d'effets : c'est le PRODUIT de deux atomes — des propriétés animées
(position, échelle, rotation, opacité) et un sélecteur de plage qui dit sur quelle
portion du texte elles s'appliquent. Le départ en cascade n'est pas une
fonctionnalité : c'est l'animation du champ `offset` du sélecteur, dont la fenêtre
balaie alors le texte. Un seul mécanisme produit toute la typographie cinétique —
d'où l'absence totale, ici, de `stagger`, de `typewriter` ou de tout preset nommé.

La valeur animée n'est jamais appliquée par tout ou rien : elle l'est EN PROPORTION
du poids `w ∈ [0, 1]` qu'une unité reçoit du sélecteur,

    valeur = base + (valeur_animée − base) × w,

ce qui est exactement ce qui rend les bords du sélecteur progressifs au lieu de
claquer, et fait d'un poids de 0,5 la moitié de l'effet.

Ce module ne dessine rien et ne connaît ni Skia ni la mise en page : il réduit un
texte, un sélecteur et un instant à des étendues de caractères et à des poids.
C'est la même séparation qu'`easing.py` / `animation.py`, et c'est ce qui permet de
l'éprouver sans monter une frame. Le pivot de chaque unité — sa PROPRE encre — est
de la géométrie : il ne vit donc pas ici, mais dans le rastériseur, seul à
connaître les glyphes.

    cd backend && PYTHONPATH=src uv run python -m spell.render.checks
"""

import math
import re
from bisect import bisect_right

from spell.render.animation import _value_at
from spell.scene import (
    Keyframe,
    RangeSelector,
    TextAnimator,
    Transform,
)
from spell.scene.anim import NEUTRAL


def _line_spans(text: str) -> list[tuple[int, int]]:
    """Les lignes DURES : un `\\n` en ouvre une, la césure DOUCE n'existe pas ici.

    Ce module ne connaît pas la largeur de la boîte, donc ne sait rien des lignes
    refluées par la mise en page. Une unité `line` est donc une ligne écrite, pas
    une ligne composée — ce que le monteur tape, pas ce que le wrap en fait.
    """
    spans, at = [], 0
    for paragraphe in text.split("\n"):
        spans.append((at, at + len(paragraphe)))
        at += len(paragraphe) + 1  # +1 pour le `\n` consommé
    return spans


# Les unités du sélecteur, ramenées à des étendues d'INDEX DE CARACTÈRES — la clé
# qui relie une unité aux glyphes (`Run.clusters` donne l'index source de chacun).
# Un dictionnaire de petites fonctions plutôt qu'une cascade `if/elif` : chaque
# unité reste vérifiable seule, et aucune fonction ne porte les quatre.
_UNITS = {
    "char": lambda text: [(i, i + 1) for i in range(len(text))],
    "char_no_space": lambda text: [
        (i, i + 1) for i, c in enumerate(text) if not c.isspace()
    ],
    "word": lambda text: [(m.start(), m.end()) for m in re.finditer(r"\S+", text)],
    "line": _line_spans,
}


def spans(text: str, unit: str) -> list[tuple[int, int]]:
    """Les étendues de caractères de chaque unité du sélecteur.

    « UN DEUX TROIS » donne 13 unités en `char`, 11 en `char_no_space` (les deux
    espaces), 3 en `word` et 1 en `line` — la granularité est tout ce qui distingue
    un pop mot-à-mot d'un pop lettre par lettre.
    """
    return _UNITS[unit](text)


# ── le profil du poids au travers de la fenêtre ─────────────────────────────


def _part(v: float, span: float) -> float:
    """La fraction de `v` dans un intervalle de largeur `span`, bornée à [0, 1].

    Un intervalle de largeur nulle n'a pas de ramp : rendre 0 évite la division
    par zéro des deux rampes sans les caser autour d'un `if` particulier.
    """
    return 0.0 if span <= 0 else max(0.0, min(1.0, v / span))


def _square(x: float, f0: float, f1: float) -> float:
    return 1.0 if f0 <= x <= f1 else 0.0


def _ramp_up(x: float, f0: float, f1: float) -> float:
    return _part(x - f0, f1 - f0)


def _ramp_down(x: float, f0: float, f1: float) -> float:
    return _part(f1 - x, f1 - f0)


def _triangle(x: float, f0: float, f1: float) -> float:
    """Un pic au milieu de la fenêtre : les deux rampes s'y rejoignent."""
    mid = (f0 + f1) / 2
    return _part(x - f0, mid - f0) if x < mid else _part(f1 - x, f1 - mid)


# Le profil, choisi par son nom : une table et non un `if/elif`, pour la même
# raison que `_UNITS`. `square` seul suffirait à la machine à écrire ; les rampes
# sont ce qui donne des bords doux là où `square` les ferait claquer.
_SHAPES = {
    "square": _square,
    "ramp_up": _ramp_up,
    "ramp_down": _ramp_down,
    "triangle": _triangle,
}


def _center(index: int, count: int) -> float:
    """Le centre de l'unité `index` sur `count`, dans [0, 1] — `(i + 0,5) / N`.

    Le CENTRE, et non l'indice brut : il pose la première unité à mi-case et la
    dernière à l'autre mi-case, si bien que la fenêtre balaie les unités sans
    jamais coller aux bornes et que `start = 0, end = 0,5` en retient EXACTEMENT
    la moitié, quelle que soit leur parité.
    """
    return (index + 0.5) / count


def weights(
    count: int, start: float, end: float, offset: float, shape: str
) -> list[float]:
    """Le poids de CHAQUE unité sous une fenêtre donnée, dans [0, 1].

    `offset` DÉCALE la fenêtre : une unité de centre `c` est évaluée en `c −
    offset`. C'est ce seul champ qui produit le départ en cascade — balayer le
    texte de gauche à droite, c'est animer `offset`, pas activer un mode.

    Une fenêtre à l'envers (`start > end`) est remise à l'endroit : `f0` et `f1`
    croissants, comme le fait Lottie. Des bornes hors de [0, 1] sont bornées
    d'elles-mêmes — `square` retient `[f0, f1]`, les rampes clamps à [0, 1] : une
    fenêtre ouverte recouvre alors tout le texte, ce que veut un `start` qui part
    de moins l'infini.
    """
    f0, f1 = (start, end) if start <= end else (end, start)
    profil = _SHAPES[shape]
    return [profil(_center(i, count) - offset, f0, f1) for i in range(count)]


# ── le sélecteur et l'animateur à un instant ────────────────────────────────


def _track(piste: list[Keyframe] | None, t: float, defaut: float) -> float:
    """La valeur d'une piste de sélecteur à l'instant `t`, ou son défaut si None.

    Même interpolateur que les pistes d'un `Animation` : une keyframe de sélecteur
    et une keyframe de `dx` ne diffèrent que par ce qu'elles écrivent, jamais par
    la façon dont elles s'interpolent.
    """
    return _value_at(piste, t) if piste else defaut


def selector_at(selector: RangeSelector, t: float) -> tuple[float, float, float]:
    """`(start, end, offset)` du sélecteur à l'instant `t` — relatif au calque."""
    return (
        _track(selector.start, t, 0.0),
        _track(selector.end, t, 1.0),
        _track(selector.offset, t, 0.0),
    )


def unit_weights(
    text: str, animator: TextAnimator, t: float
) -> list[tuple[tuple[int, int], float]]:
    """Les `(étendue, poids)` de chaque unité de l'animateur à l'instant `t`.

    C'est la réponse complète du sélecteur : sur QUELS caractères chaque unité
    porte, et de combien. Le rastériseur s'en sert pour regrouper les glyphes, et
    c'est lui SEUL qui y ajoute le pivot — l'encre, qui est de la géométrie.
    """
    bordures = spans(text, animator.selector.unit)
    start, end, offset = selector_at(animator.selector, t)
    poids = weights(len(bordures), start, end, offset, animator.selector.shape)
    return list(zip(bordures, poids))


def animated_values(animator: TextAnimator, t: float) -> dict[str, float]:
    """La valeur ANIMÉE de chaque piste de l'animateur à l'instant `t`."""
    return {
        prop: _value_at(piste, t)
        for prop, piste in animator.tracks.items()
        if piste
    }


def unit_transform(values: dict[str, float], weight: float) -> Transform:
    """Le `Transform` d'UNE unité : chaque propriété animée réduite par son poids.

    La formule centrale du modèle vit ici, et nulle part ailleurs :

        valeur = base + (valeur_animée − base) × poids

    où `base` est la valeur de REPOS de la propriété (`NEUTRAL` : l'identité du
    `Transform`). Un poids de 0 rend le `Transform` de repos, 1 la valeur animée
    entière, 0,5 la moitié du chemin — c'est ce qui interdit d'en faire un booléen.

    Le pivot n'apparaît pas : c'est l'encre de l'unité, et seul le rastériseur la
    connaît. Les ancres d'un `Transform` ne sont donc pas ici — un animateur de
    texte n'en porte pas, il n'anime que ce que le pivot de l'unité entoure.
    """
    tf = Transform()
    for prop, animee in values.items():
        base = NEUTRAL.get(prop)
        if base is not None:
            setattr(tf, prop, base + (animee - base) * weight)
    return tf


# ── la frontière où se pose un caret ────────────────────────────────────────


def caret_unit(text: str, unit: str, position: float) -> int:
    """Le NOMBRE d'unités franchies à la fraction `position` — dans [0, N].

    Le caret se pose à la frontière entre l'unité `k − 1` et l'unité `k`, et ce
    `k` doit être le MÊME que celui qu'un sélecteur de plage voit : une machine à
    écrire cache le texte en animant `RangeSelector.start`, et le curseur doit
    tomber exactement sur la première unité cachée, pas une avant ni une après.

    D'où le comptage par les CENTRES, la convention de `_center` : une unité est
    franchie quand son centre `(i + 0,5) / N` précède `position`, soit
    `i < position·N − 0,5`, soit `k = ⌈position·N − 0,5⌉`. Une convention
    différente ici — les débuts d'unités, par exemple — ferait dériver le caret
    du texte qu'il est censé suivre d'une demi-unité, et l'écart serait invisible
    sur un texte court.

    Rend 0 sur un texte sans unité : il n'y a alors qu'une frontière, l'origine.
    """
    count = len(spans(text, unit))
    if count == 0:
        return 0
    return max(0, min(count, math.ceil(position * count - 0.5)))


def caret_char(text: str, unit: str, index: int) -> int | None:
    """L'index de CARACTÈRE devant lequel se pose le caret de l'unité `index`.

    Prend l'INDEX D'UNITÉ et non la fraction : c'est `caret_unit` qui a déjà
    tranché le snap, et le repasser par une fraction pour le retrouver serait
    une seconde chance d'arrondir autrement.

    `None` n'est pas une absence mais une position : celle d'APRÈS la dernière
    unité, qu'aucun caractère ne désigne et que seule l'avance de la ligne peut
    donner. C'est au rastériseur, seul à connaître les glyphes, de la traduire.
    """
    bordures = spans(text, unit)
    return bordures[index][0] if index < len(bordures) else None


def caret_position(caret, t: float) -> float:
    """La fraction du texte franchie par le caret à l'instant `t`, relatif au calque.

    Une piste de keyframes comme les trois du sélecteur, et lue au même
    interpolateur : `None` fige 1,0 — le caret attend à la fin du texte.
    """
    return _track(caret.position, t, 1.0)


def glyph_units(
    indices: list[int], span_list: list[tuple[tuple[int, int], float]]
) -> list[int | None]:
    """Pour chaque index-source de `indices`, l'unité qui le contient, ou None.

    Les étendues sont disjointes et croissantes : une dichotomie sur leurs débuts
    suffit, et c'est elle qui distingue un caractère d'un espace hors de toute
    unité (`char_no_space`, `word`) — ce dernier reste alors au repos.
    """
    debuts = [span[0] for span, _ in span_list]
    chosen: list[int | None] = []
    for index in indices:
        i = bisect_right(debuts, index) - 1
        inside = i >= 0 and index < span_list[i][0][1]
        chosen.append(i if inside else None)
    return chosen
