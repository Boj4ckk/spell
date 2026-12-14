"""Le CALQUE : une boîte, un contenu, une animation, un mode de fusion."""

from dataclasses import dataclass, field
from typing import Literal, Optional

from .anim import Animation, Transform
from .content import ColorKey, Content

# ── la fusion d'un calque sur ce qui est déjà peint ─────────────────────────
#
# Jusqu'ici un calque ne savait se composer que par TRANSPARENCE (`source-over`
# de PDF, le `normal` de CSS) : son alpha décidait seul de ce qu'on voyait du
# dessous. C'est un cas particulier d'une famille, pas la famille entière.
#
# Les seize modes ci-dessous sont exactement ceux de `mix-blend-mode` en CSS et
# du dictionnaire `/BM` de PDF — donc ceux que Photoshop, Figma et After Effects
# nomment pareil, et que Skia implémente NATIVEMENT (vérifié par introspection
# de `skia.BlendMode` : les treize séparables et les quatre non séparables y
# sont tous). Le front n'en envoie que deux (`screen`, `multiply`), et seulement
# pour retirer le fond d'un overlay opaque ; en conclure que le modèle n'a
# besoin que de deux serait prendre un client pour une spécification.
#
# `plus` mérite sa place à lui seul. C'est l'ADDITION, et c'est le modèle
# PHYSIQUEMENT juste d'un élément ÉMISSIF — une flamme, une explosion, une
# fuite de lumière — posé sur une image : deux sources lumineuses s'additionnent.
# Un `screen` en approche le résultat mais sature doucement ; une incrustation
# par alpha, elle, ASSOMBRIT le fond derrière les flammes, ce qui est faux.
Blend = Literal[
    'normal',
    # Les treize séparables : chaque canal se calcule indépendamment des autres.
    'multiply', 'screen', 'overlay', 'darken', 'lighten',
    'color-dodge', 'color-burn', 'hard-light', 'soft-light',
    'difference', 'exclusion', 'plus',
    # Les quatre NON séparables : ils décomposent la couleur en teinte,
    # saturation et luminosité, donc les canaux se mêlent. Ils ne figuraient pas
    # dans la consigne — qui ne demandait que les séparables — mais ils sont
    # dans CSS, dans PDF et dans ce binding, et un agent qui veut recolorer un
    # calque sans toucher à son relief demande `color` ou `luminosity`.
    'hue', 'saturation', 'color', 'luminosity',
]


@dataclass
class Layer:
    id: str
    kind: Literal['title','video','image','group','solid']
    z: int
    start: float
    end: float
    x: float
    y: float
    width: float
    height: float
    content: Content
    # Les keyframes du calque, ou None. Absent, le calque est figé et lit son
    # `transform` tel quel — le composite n'interpole alors rien, donc le chemin
    # d'avant l'animation reste identique au bit. `time` des keyframes est
    # RELATIF au `start` du calque : c'est ce qui permet de faire glisser un
    # calque dans le montage sans réécrire toutes ses keyframes, exactement
    # comme `VideoContent.source_start` sépare les deux horloges.
    animation: Optional[Animation] = None
    # Le `Transform` de référence du calque : les propriétés qu'aucune piste
    # n'anime, et le socle (ancre, par exemple) que l'interpolation recopie.
    transform: Transform = field(default_factory=Transform)
    # Comment les pixels du calque se MÊLENT à ce qui est déjà peint (voir
    # `Blend`). Sur le CALQUE et non sur un type de contenu : un titre en
    # `screen` sur de la vidéo est un effet légitime, et un modèle universel n'a
    # pas à décréter que seules les images se fusionnent. C'est d'ailleurs la
    # place qu'occupent déjà `opacity` et le `Transform` — la famille de « ce
    # qu'il advient des pixels en arrivant sur la frame », que `Content` ne
    # connaît pas. `'normal'` emprunte exactement le chemin d'avant.
    blend: Blend = 'normal'
    # L'incrustation par couleur (voir `ColorKey`), ou `None`. Sur le CALQUE pour
    # la même raison, et pour une de plus : posée sur un type de contenu, elle
    # aurait fallu la déclarer DEUX fois (vidéo et image) pour le seul cas qui
    # l'emploie aujourd'hui, et un GROUPE précomposé — un fond vert monté en
    # plusieurs morceaux — n'aurait eu aucun moyen de se faire incruster. `None`
    # est la porte bit-exacte : aucun filtre n'est construit, aucun pinceau n'est
    # créé.
    color_key: Optional[ColorKey] = None
