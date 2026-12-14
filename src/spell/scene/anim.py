"""L'ANIMATION : transformation, keyframes, pistes, sélecteurs, animateurs de texte."""

from dataclasses import dataclass, field
from typing import Literal, Optional, Union


@dataclass
class Transform:
    """L'état géométrique d'un calque à l'instant rendu.

    Séparé de `Layer` parce que la position de base (`x`, `y`) est du MONTAGE
    alors que ceci est de l'ANIMATION : un écart du moment, que les keyframes
    recalculeront à chaque frame sans toucher au montage.

    L'ancre est une fraction de la BOÎTE du calque (0,5 = son centre), pas des
    pixels : elle suit donc le calque quand il change de taille. `dx`/`dy`, eux,
    sont en pixels de sortie — c'est un déplacement, pas un redimensionnement.
    """
    anchor_x: float = 0.5
    anchor_y: float = 0.5
    scale_x:float = 1.0
    scale_y: float = 1.0
    dx: float = 0.0
    dy: float = 0.0
    rotation: float = 0.0
    opacity: float = 1.0


# Les huit champs de `Transform`, et eux seuls, s'animent. Un `Literal` plutôt
# qu'un `str` libre : le contrat est écrit quelque part, et un nom fautif se voit
# à la relecture au lieu de créer en silence un attribut que le composite ignore.
Property = Literal[
    'anchor_x', 'anchor_y', 'scale_x', 'scale_y', 'dx', 'dy', 'rotation', 'opacity'
]

# La valeur de REPOS de chaque propriété : celle d'un `Transform()` par défaut.
# C'est la « base » de la formule de proportion d'un sélecteur — une unité de
# poids 0 la garde à l'identique, une unité de poids 1 prend la valeur animée. Les
# ancres n'y figurent pas : le pivot d'un texte n'est pas un réglage animable mais
# la propre encre de son unité, que seul le rastériseur connaît.
NEUTRAL: dict[str, float] = {
    'scale_x': 1.0, 'scale_y': 1.0,
    'dx': 0.0, 'dy': 0.0, 'rotation': 0.0, 'opacity': 1.0,
}

# L'easing d'un segment, à la manière de CSS : un mot-clé, ou un Bézier cubique
# explicite. `linear` interpole, `hold` saute à l'arrivée (palier) ; `ease`,
# `ease-in`, `ease-out` et `ease-in-out` sont les courbes nommées de CSS, qui ne
# sont que des Béziers — les noms évitent au monteur de retenir quatre nombres.
# Un Bézier explicite s'écrit `(x1, y1, x2, y2)`, dans l'ordre de
# `cubic-bezier()` : `x1` et `x2` restent dans [0, 1] (sinon la courbe cesse
# d'être une fonction du temps), mais `y1` et `y2` en sortent librement — c'est
# ce qui produit le dépassement des effets « back ». Un tuple, et non un objet :
# un mot-clé et un quadruplet restent alors des valeurs simples et hachables,
# que les keyframes peuvent porter sans import supplémentaire.
Easing = Union[
    Literal['linear', 'hold', 'ease', 'ease-in', 'ease-out', 'ease-in-out'],
    tuple[float, float, float, float],
]


@dataclass
class Keyframe:
    """Un couple (instant, valeur) sur UNE propriété — l'atome de l'animation.

    L'easing porté ici est celui du segment qui PART de cette keyframe, pas de
    celui qui y arrive. C'est la règle de CSS comme de Lottie, et c'est la
    keyframe de GAUCHE qui décide : une même keyframe sert donc d'arrivée au
    segment de gauche et de départ à celui de droite, sans rien dupliquer. Porter
    l'easing sur l'arrivée, ou l'appliquer globalement, est l'erreur classique —
    et elle reste invisible tant qu'on ne teste que deux keyframes.

    `time` est en secondes RELATIVES au `start` du calque : l'animation appartient
    au calque, son horloge commence donc quand lui commence. Voir `Layer.animation`.
    """
    time: float
    value: float
    easing: Easing = 'linear'


@dataclass
class Animation:
    """Les pistes d'un calque : une liste de keyframes par propriété animée.

    Indexé par le NOM de la propriété (les huit champs de `Transform`) plutôt
    qu'une keyframe portant un `Transform` entier : un monteur règle l'échelle
    sur trois keyframes et l'opacité sur deux, sans que l'une force l'autre à se
    prononcer. Une piste absente ou vide laisse la valeur de `Layer.transform` en
    place, si bien qu'une propriété non animée reste celle du montage.

    Hors de la plage des keyframes on MAINTIENT la valeur de la plus proche : on
    n'extrapole jamais, sinon un montage qui dépasse d'une frame la dernière
    keyframe ferait sortir le calque de l'écran.
    """
    tracks: dict[Property, list[Keyframe]] = field(default_factory=dict)


# Les unités d'un sélecteur de plage, aux unités de Lottie et de Skottie. Un
# `Literal` plutôt qu'un entier : le vocabulaire est arrêté quelque part, et un
# nom fautif se voit à la relecture au lieu de ne rien sélectionner en silence.
#   'char'          — un code point = une unité (les espaces comptent)
#   'char_no_space' — idem, espaces exclus : « UN DEUX TROIS » en a 11, pas 13
#   'word'          — un mot = une unité, les espaces n'appartiennent à aucune
#   'line'          — une ligne DURE (`\n`) = une unité
RangeUnit = Literal['char', 'char_no_space', 'word', 'line']

# Le profil du poids au travers de la fenêtre [start, end], comme le `shape` de
# Lottie. `square` est le bord franc ; les trois autres rendent les bords
# progressifs, ce qui est précisément ce qu'un poids dans [0, 1] achète.
RangeShape = Literal['square', 'ramp_up', 'ramp_down', 'triangle']


@dataclass
class RangeSelector:
    """SUR QUELLE PORTION du texte un animateur agit — le second des deux atomes.

    Un animateur de texte est le PRODUIT de deux choses : des propriétés animées
    et ce sélecteur. Le départ en cascade n'est PAS une fonctionnalité : c'est
    l'animation du champ `offset`, qui décale la fenêtre le long du texte. Un seul
    mécanisme produit toute la typographie cinétique — c'est pourquoi il n'y a
    ici ni `stagger` ni liste d'effets, et aucune option nommée.

    `start`, `end` et `offset` sont des PISTES DE KEYFRAMES comme les autres
    propriétés : `None` fige la valeur par défaut (`end = 1` couvre tout le
    texte), sinon la liste s'anime avec les mêmes `Keyframe`, le même `Easing` et
    la même horloge relative au calque que `Animation.tracks`. Il n'y a pas un
    second mécanisme parallèle.
    """
    unit: RangeUnit = 'char'
    shape: RangeShape = 'square'
    start: Optional[list[Keyframe]] = None   # None → 0.0
    end: Optional[list[Keyframe]] = None     # None → 1.0
    offset: Optional[list[Keyframe]] = None  # None → 0.0


@dataclass
class TextAnimator:
    """(des propriétés animées) × (un sélecteur de plage) — l'animateur de texte.

    Les pistes sont indexées par `Property`, exactement comme `Animation` : on
    réutilise le même `Keyframe`, le même interpolateur et la même horloge. Un
    animateur ne porte que la GÉOMÉTRIE d'un `Transform` (`dx`, `dy`, `scale_x`,
    `scale_y`, `rotation`, `opacity`) — le point d'ancrage, lui, n'est pas un
    réglage animable mais la PROPRE encre de chaque unité, que seul le rastériseur
    connaît (« Anchor Point Grouping » d'After Effects).

    Sa valeur s'applique EN PROPORTION du poids rendu par le sélecteur ; plusieurs
    animateurs sur un même titre se composent sans se contaminer.
    """
    selector: RangeSelector
    tracks: dict[Property, list[Keyframe]] = field(default_factory=dict)
