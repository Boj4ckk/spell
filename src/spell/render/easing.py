"""La résolution d'une courbe d'assouplissement — de la fraction de TEMPS à la
fraction de PARCOURS.

CSS, Lottie et After Effects décrivent tous une accélération par la même Bézier
cubique : deux points de contrôle `(x1, y1)` et `(x2, y2)`, les extrémités étant
fixées à `(0, 0)` et `(1, 1)`. C'est le `cubic-bezier(x1, y1, x2, y2)` de CSS,
dont les mots-clés `ease`, `ease-in`, `ease-out` et `ease-in-out` ne sont que des
raccourcis — relevés sur MDN, ils valent `(0.25, 0.1, 0.25, 1)`, `(0.42, 0, 1, 1)`,
`(0, 0, 0.58, 1)` et `(0.42, 0, 0.58, 1)`.

Le point délicat est que la courbe est PARAMÉTRIQUE : elle rend `(x(s), y(s))`
pour un paramètre `s`, alors que ce qu'on a est `x` — la fraction de temps
écoulée — et ce qu'on veut est `y`. Il faut donc RÉSOUDRE `x(s) = x` pour `s`,
puis évaluer `y(s)`. Évaluer `y(x)` en passant directement la fraction de temps
comme paramètre rend une courbe plausible mais fausse, sauf justement là où les
deux coïncident. C'est le piège central de ce module, et le seul module qui le
connaît : `animation.py` interpole, il ne résout pas de Bézier.

    cd backend && PYTHONPATH=src uv run python -m spell.render.checks
"""

import math

from spell.scene.anim import Easing

# Les mots-clés de CSS sont des Béziers, pas des cas à part : cette table les
# ramène à leurs quatre nombres, et c'est le SEUL endroit du dépôt qui connaît
# leurs noms. En exposer un nouveau n'ajoute aucun mécanisme, juste une ligne.
_NAMED: dict[str, tuple[float, float, float, float]] = {
    'linear': (0.0, 0.0, 1.0, 1.0),
    'ease': (0.25, 0.1, 0.25, 1.0),
    'ease-in': (0.42, 0.0, 1.0, 1.0),
    'ease-out': (0.0, 0.0, 0.58, 1.0),
    'ease-in-out': (0.42, 0.0, 0.58, 1.0),
}

# La tolérance porte sur le RÉSIDU `x(s) − x`, pas sur la valeur de `y` : c'est
# `x` qu'on inverse, et une fois `s` juste à 1e-9, `y(s)` l'est au même ordre.
# Une tolérance plus lâche (1e-2) ferait tomber les égalités exactes que la
# Bézier impose — c'est précisément l'un des défauts injectés pour l'éprouver.
_TOLERANCE = 1e-9
# Newton converge en trois ou quatre pas là où la dérivée ne s'annule pas ; le
# repli dichotomique, lui, divise l'intervalle par deux à chaque tour. 40 tours
# garantissent 2⁻⁴⁰ ≈ 1e-12 même quand TOUS les pas retombent sur la dichotomie
# — le cas des bords où la dérivée s'effondre, comme `ease-out` en `s = 0`.
_MAX_PAS = 40
# En deçà, la dérivée est traitée comme nulle : diviser par elle ferait diverger
# Newton au lieu de le faire reculer, et c'est exactement le bord des courbes
# dont `x1 = 0` ou `x2 = 1`.
_DERIVEE_MIN = 1e-12


def _cubique(p1: float, p2: float, s: float) -> float:
    """La cubique de Bézier à extrémités 0 et 1 : `3(1-s)²s·p1 + 3(1-s)s²·p2 + s³`.

    Une seule formule pour `x` et pour `y` : elles ne diffèrent que par leurs
    points de contrôle, donc par `(p1, p2)`. La factoriser empêche les deux
    évaluations de diverger à la première retouche.
    """
    return 3.0 * (1.0 - s) ** 2 * s * p1 + 3.0 * (1.0 - s) * s**2 * p2 + s**3


def _derivee(p1: float, p2: float, s: float) -> float:
    """La dérivée en `s` : `3(1-s)²·p1 + 6(1-s)s·(p2-p1) + 3s²·(1-p2)`."""
    return (
        3.0 * (1.0 - s) ** 2 * p1
        + 6.0 * (1.0 - s) * s * (p2 - p1)
        + 3.0 * s**2 * (1.0 - p2)
    )


def _parametre(x: float, x1: float, x2: float) -> float:
    """Le `s` tel que `x(s) = x`, par Newton-Raphson avec repli dichotomique.

    Newton-Raphson parce que `x(s)` est lisse et monotone (voir `_control_points`)
    et qu'il y converge en quelques pas quadratiques. Mais sa dérivée s'annule aux
    bords dès que `x1 = 0` ou `x2 = 1` — `ease-out`, par exemple — et le pas
    partirait alors à l'infini. On garde donc un BRACKET `[bas, haut]` que Newton
    resserre, et dès qu'un pas en sort (ou que la dérivée s'effondre) on retombe
    sur la dichotomie, qui converge toujours. C'est l'algorithme des navigateurs
    (WebKit `UnitBezier`), pas une approximation.
    """
    bas, haut = 0.0, 1.0
    s = x
    for _ in range(_MAX_PAS):
        ecart = _cubique(x1, x2, s) - x
        if abs(ecart) < _TOLERANCE:
            break
        if ecart > 0.0:
            haut = s
        else:
            bas = s
        derivee = _derivee(x1, x2, s)
        suivant = s - ecart / derivee if abs(derivee) > _DERIVEE_MIN else (bas + haut) / 2
        s = suivant if bas < suivant < haut else (bas + haut) / 2
    return s


def _control_points(easing: Easing) -> tuple[float, float, float, float]:
    """Les quatre nombres d'une courbe, noms résolus, bornes de `x` vérifiées.

    Un Bézier explicite est un quadruplet `(x1, y1, x2, y2)`, dans l'ordre de
    `cubic-bezier()` — la même position que CSS, pour qu'un monteur recopie sans
    réordonner. `x1` et `x2` DOIVENT rester dans `[0, 1]` : hors de là, `x(s)`
    cesse d'être monotone, plusieurs `s` rendent le même `x`, et la courbe n'est
    plus une fonction du temps. CSS invalide alors la déclaration ; on lève donc
    ici plutôt que de borner en silence, sinon une faute de frappe donnerait une
    courbe qui « marche » sans être celle qu'on croit. `y`, lui, reste libre :
    c'est lui qui produit le dépassement des effets « back ».

    La monotonie de `x` pour `x1, x2 ∈ [0, 1]` se prouve en une ligne : sa
    dérivée `3·f(s)` est affine en `x1` et en `x2`, donc son minimum sur le carré
    `[0,1]²` est atteint à un coin, où `f` vaut un carré (`s²`, `(1-2s)²`,
    `2s(1-s)` ou `(1-s)²`) — toujours ≥ 0. Donc `x` ne recule jamais et la
    résolution rend un `s` unique.
    """
    points = easing if isinstance(easing, tuple) else _NAMED.get(easing)
    if points is None:
        raise ValueError(f"courbe d'assouplissement inconnue : {easing!r}")
    if not (0.0 <= points[0] <= 1.0 and 0.0 <= points[2] <= 1.0):
        raise ValueError(f"x1 et x2 doivent rester dans [0, 1] : {points!r}")
    return points


def ease(easing: Easing, x: float) -> float:
    """La fraction de PARCOURS à la fraction de TEMPS `x`, sous la courbe `easing`.

    `x` est la position relative dans le segment, dans `[0, 1]`. Les extrémités
    sont rendues EXACTEMENT (`0` et `1`) sans passer par le solveur : c'est la
    seule façon de garantir `y(0) = 0` et `y(1) = 1` au bit près, ce que la
    convergence approchée ne donnerait que dans la tolérance. `hold` n'arrive
    jamais ici : un palier n'est pas une courbe, et c'est l'appelant qui le rend.
    """
    x1, y1, x2, y2 = _control_points(easing)
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return _cubique(y1, y2, _parametre(x, x1, x2))


def _racines(a: float, b: float, c: float) -> list[float]:
    """Les racines RÉELLES de ``a s² + b s + c``, liste vide s'il n'y en a pas.

    Le cas dégénéré ``a = 0`` (dérivée linéaire) est traité à part : diviser par
    zéro est le seul piège de la formule, et les courbes de CSS l'atteignent
    (`linear` et `ease-in` ont une dérivée du second degré, mais un futur appel
    avec des points alignés ne doit pas lever).
    """
    if abs(a) < 1e-12:
        return [] if abs(b) < 1e-12 else [-c / b]
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return []
    racine = math.sqrt(discriminant)
    return [(-b - racine) / (2.0 * a), (-b + racine) / (2.0 * a)]


def ease_range(easing: Easing) -> tuple[float, float]:
    """Le minimum et le maximum RÉELS de la courbe sur ``[0, 1]``.

    Une courbe dont ``y1`` ou ``y2`` sort de ``[0, 1]`` — un Bézier « back » —
    DÉPASSE sa keyframe d'arrivée : c'est ce franchissement qui fait vivre un
    « pop » ou un « bounce ». Une borne prise sur les seules valeurs des
    keyframes le manquerait donc, et rognerait précisément l'effet qu'on veut
    garder. On rend l'excursion de la courbe elle-même : les extrémités ``0`` et
    ``1`` sont exactes, et les extremums viennent des racines de la dérivée de
    la cubique — un calcul fermé, pas un échantillonnage qui laisserait passer
    le pic entre deux pas.

    ``hold`` n'arrive jamais ici : un palier n'est pas une courbe, et c'est
    l'appelant qui le rend (voir `_track_range` dans le rastériseur).
    """
    _, y1, _, y2 = _control_points(easing)
    # y'(s)/3 = A s² + B s + C : les coefficients de la cubique de contrôle
    # `y1`, `y2`, développés une fois pour toutes (voir `_cubique`).
    a = 1.0 + 3.0 * (y1 - y2)
    b = 2.0 * (y2 - 2.0 * y1)
    c = y1
    bornes = [0.0, 1.0]
    bornes.extend(
        _cubique(y1, y2, s) for s in _racines(a, b, c) if 0.0 < s < 1.0
    )
    return min(bornes), max(bornes)
