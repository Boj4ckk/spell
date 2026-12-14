"""Le vocabulaire d'HABILLAGE : remplissages, contours, ombres, halos, fond, curseur.

Tout ce qui répond à « comment une forme est peinte », indépendamment de ce
qu'elle dessine. Ces classes sont des feuilles : elles ne dépendent d'aucune
autre partie du modèle (les noms entre guillemets de `Caret` sont des
références avant, résolues par `anim` seulement pour les vérificateurs de types).
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Optional, Union

if TYPE_CHECKING:
    from .anim import Animation, Keyframe, RangeUnit


@dataclass
class SolidFill:
    color: str
    opacity: float=1.0


@dataclass
class GradientFill:
    stops: list[tuple[float, str]]
    angle: float = 90.0
    kind: Literal['linear','radial'] = 'linear'
    opacity: float = 1.0

Fill = Union[SolidFill, GradientFill]

@dataclass
class Glow:
    blur: float
    fill: Fill
    spread: float = 0.0
    kind: Literal['outer','inner'] = 'outer'

@dataclass 
class Stroke:
    width: float
    fill: Fill

@dataclass
class Shadow:
    dx: float
    dy: float
    blur: float
    fill: Fill

@dataclass
class Style:
    """Comment une forme est habillée — indépendant de ce qu'elle dessine.

    Les « layer styles » de Photoshop / Premiere s'appliquent aussi bien à du
    texte qu'à une forme : un même jeu d'effets sert donc au titre et à sa
    boîte de fond. Les listes sont des piles, peintes dans l'ordre.
    """
    fill: Fill
    strokes: list[Stroke] = field(default_factory=list)
    shadows: list[Shadow] = field(default_factory=list)
    glows: list[Glow] = field(default_factory=list)


@dataclass
class Background:
    """La boîte peinte derrière le texte — une forme habillée comme une autre.

    `mode` dit sur QUOI le fond se dimensionne, là où `box-decoration-break` du
    web fait le même arbitrage :
      'box'   — la boîte entière du calque, de bord à bord. C'est le bandeau
                d'avant, et le seul mode qui peint un décor quand le texte est
                vide (`backdrop`, `cadre`).
      'block' — l'encre de TOUT le bloc de texte, plus le padding : l'équivalent
                de `slice`.
      'line'  — une forme PAR LIGNE, plus le padding : l'équivalent de `clone`,
                la pastille arrondie qui suit chaque ligne du sous-titre.
      'word'  — une forme pour le DERNIER mot seul, plus le padding : la
                pastille du mot qui vient d'apparaître dans un sous-titre
                mot-à-mot (`boxBounceOnly`), là où la preview la pose sur le
                `<span>` qui rebondit. Un seule forme, jamais une par mot — la
                mise en avant est le dernier mot, et les autres n'en portent pas.

    `pad_x` et `pad_y` sont en EM de la taille de police courante, comme
    `radius` : régler un padding en pixels de sortie le figerait à une échelle,
    alors que le fond, lui, suit la police.
    """
    style: Style
    radius: float = 0.2
    pad_x: float = 0.4
    pad_y: float = 0.06
    mode: Literal['box', 'block', 'line', 'word'] = 'box'


@dataclass
class Caret:
    """Le TRAIT posé à la frontière d'une portion de texte — rien de plus.

    L'implémentation naïve d'un curseur de machine à écrire ajoute un
    `blink_hz`. C'est une faute de couche : le clignotement est de
    l'ANIMATION, et le modèle en a déjà une (`Animation`, `Keyframe`, les
    courbes de `easing`). Ce qui manquait n'était que le trait à dessiner.
    D'où un objet qui ne sait que DEUX choses : où se poser, et de quoi il a
    l'air.

    `position` est la fraction du texte déjà franchie, dans [0, 1], et c'est
    une PISTE DE KEYFRAMES comme `RangeSelector.start` : une machine à écrire
    anime `position` de 0 à 1, exactement comme elle anime le `start` du
    sélecteur qui cache le texte à révéler. `None` fige 1.0 — le caret attend
    à la fin du texte. Le caret SNAPPE sur les frontières d'unités (`unit`,
    le même vocabulaire que les sélecteurs) : un curseur ne se pose jamais au
    milieu d'un glyphe.

    `animation` est le clignotement, et c'est le seul moyen de le faire sans
    faire clignoter le texte : `Transform.opacity` est une propriété du CALQUE
    ENTIER, donc l'animer éteindrait le titre avec son curseur. Le caret porte
    donc sa PROPRE horloge de `Transform`, lue au même interpolateur et sur la
    même horloge relative au calque — un clignotement à 2 Hz est une suite de
    keyframes `hold` à 0 et à 1, pas un champ de fréquence. Les huit propriétés
    s'appliquent, autour du centre du caret lui-même, comme une unité de texte
    tourne autour de sa propre encre.

    `width` et `height` sont en EM de la police, comme les paddings de
    `Background` : un curseur suit la taille du texte, jamais la définition de
    sortie. `height = 1.0` dresse le trait d'un em au-dessus de la ligne de
    base ; `width = 0.6` donne le bloc plein des terminaux.
    """
    style: Style
    width: float = 0.08
    height: float = 1.0
    unit: "RangeUnit" = 'char'
    position: Optional[list["Keyframe"]] = None  # None → 1.0
    animation: Optional["Animation"] = None
