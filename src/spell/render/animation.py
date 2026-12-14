"""L'interpolation d'un calque à l'instant rendu — le pont entre les keyframes
et le `Transform` que le composite sait peindre.

Le composite compose, il n'interpole pas : cette séparation tient le rôle de
chaque module net, et surtout elle laisse l'interpolation se vérifier seule,
sans monter une frame. La règle du modèle est celle de CSS, de Lottie et
d'After Effects à la fois :

  - une keyframe est un couple (instant, valeur), jamais un couple (début, fin) ;
  - hors de la plage on MAINTIENT, on n'extrapole jamais ;
  - l'easing d'un segment est celui de la keyframe de GAUCHE ;
  - chaque propriété s'anime indépendamment des autres.

    cd backend && PYTHONPATH=src uv run python -m spell.render.checks
"""

from bisect import bisect_right
from dataclasses import replace

from spell.render.easing import ease
from spell.scene import Keyframe, Layer, Transform


def transform_at(layer: Layer, t: float) -> Transform:
    """Le `Transform` d'un calque à l'instant `t` — le temps ABSOLU de la scène.

    Le paramètre reste absolu, comme partout en aval : c'est ICI que l'on
    convertit vers l'horloge du calque (`t - layer.start`), pour que `render_frame`
    n'ait qu'un appel à faire et que le reste du monde continue de raisonner en
    temps de scène. Sans animation, on rend le `transform` figé TEL QUEL — le même
    objet, pas une copie — afin que le court-circuit d'identité du composite reste
    bit-exact.
    """
    return apply_tracks(layer.transform, layer.animation, t - layer.start)


def apply_tracks(base: Transform, animation, t: float) -> Transform:
    """`base`, dont chaque piste d'`animation` réécrit sa propriété à l'instant `t`.

    Extrait de `transform_at` pour qu'un animé qui n'est PAS un calque — le
    clignotement d'un caret, qui porte sa propre `Animation` parce que
    `Transform.opacity` est une propriété du calque entier — soit lu par le MÊME
    interpolateur, et non par une seconde copie qui finirait par en diverger.
    `t` est ici déjà relatif : c'est l'appelant qui connaît l'horloge.

    Sans animation on rend `base` TEL QUEL — le même objet, pas une copie — pour
    que le court-circuit d'identité du composite reste bit-exact.
    """
    if animation is None:
        return base
    out = replace(base)
    for prop, track in animation.tracks.items():
        if track:
            setattr(out, prop, _value_at(track, t))
    return out


def _value_at(track: list[Keyframe], t: float) -> float:
    """La valeur d'UNE propriété à l'instant `t` (déjà relatif au calque).

    Le tri est refait à chaque appel et sur une COPIE : un montage peut livrer
    ses keyframes dans n'importe quel ordre, et le modèle ne doit pas s'en
    souvenir ni muter ce qu'on lui donne. À instant égal, la dernière keyframe
    fournie l'emporte — `sorted` étant stable, `bisect_right` désigne le dernier
    de la série, comme CSS où la déclaration tardive gagne.
    """
    kfs = sorted(track, key=lambda k: k.time)
    index = bisect_right([k.time for k in kfs], t) - 1
    if index < 0:
        return kfs[0].value
    if index == len(kfs) - 1:
        return kfs[-1].value
    return _eased(kfs[index], kfs[index + 1], t)


def _eased(gauche: Keyframe, droite: Keyframe, t: float) -> float:
    """La valeur entre deux keyframes voisines, l'easing lu sur celle de GAUCHE.

    `hold` tient la valeur de gauche jusqu'à l'arrivée, où elle saute d'un coup ;
    les autres courbes donnent, à la fraction de temps écoulée, la fraction de
    parcours — `ease` la calcule, ce module ne sait que l'appliquer. `linear`
    garde exactement l'interpolation d'avant. `droite.time > gauche.time` est
    garanti par l'appelant, donc la division est toujours définie.
    """
    if gauche.easing == 'hold':
        return gauche.value
    avancee = (t - gauche.time) / (droite.time - gauche.time)
    return gauche.value + (droite.value - gauche.value) * ease(gauche.easing, avancee)
