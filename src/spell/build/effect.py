"""Les effets de mouvement, cuits en keyframes — UNE PAR FRAME rendue.

Chaque fonction rend une `Animation` ordinaire de `spell.scene`. La math n'est
PAS écrite ici : `contracts.curves.eval_title_effect_transform` en est l'unique
source (vérifiée identique à l'original et au front), on ne fait que
l'échantillonner sur la grille de rendu.

Pourquoi une keyframe par frame et non une courbe : le `shake` est une somme de
sinus, aucune Bézier ne le reproduit. Une règle uniforme vaut mieux que deux
chemins dont un seul serait exact ; et comme chaque keyframe tombe sur un instant
de rendu, l'interpolation ne travaille jamais.

UNITÉS (celles du cœur, rien n'est converti sauf ce que dit `box`) :
  - `start`, `end`      : secondes de scène — la fenêtre du calque visé ;
  - `fps`               : images par seconde du rendu ;
  - `intensity`         : sans unité, bornée à [0, 1] ;
  - `box`               : (largeur, hauteur) en PIXELS de sortie de la boîte qui
                          bouge. `eval_title_effect_transform` rend `dx`/`dy` en
                          FRACTIONS de la boîte, alors que `Transform.dx`/`dy`
                          sont en pixels : sans `box`, le calque glisserait
                          d'une fraction de pixel au lieu de bouger.
  - `Keyframe.time`     : secondes, relatif au `start` du calque.
"""

from spell.contracts.curves import eval_title_effect_transform
from spell.scene import Animation, Keyframe

from ._grille import grille

# Défaut du front (`intensity ?? 0.6`) : le même que l'original.
INTENSITE = 0.6


def _cuire(
    nom: str,
    start: float,
    end: float,
    fps: float,
    intensity: float,
    box: tuple[float, float] | None,
    pistes: tuple[str, ...],
) -> Animation:
    """Échantillonne l'effet `nom` sur la grille et range le résultat en pistes.

    `pistes` dit lesquelles émettre : un zoom n'a pas de `dx`, et une piste
    constante à 0 mentirait sur « ce qui bouge ».
    """
    if ("dx" in pistes) and box is None:
        raise ValueError(
            f"{nom} déplace le calque : `box=(largeur, hauteur)` en PIXELS est requis"
        )
    bw, bh = box if box is not None else (0.0, 0.0)
    duree = end - start
    points = grille(start, end, fps)
    valeurs: dict[str, list[Keyframe]] = {p: [] for p in pistes}
    for _k, rel in points:
        echelle, fx, fy = eval_title_effect_transform(nom, intensity, duree, rel)
        calcule = {"scale_x": echelle, "scale_y": echelle, "dx": fx * bw, "dy": fy * bh}
        for p in pistes:
            valeurs[p].append(Keyframe(time=rel, value=calcule[p]))
    return Animation(tracks=dict(valeurs))  # type: ignore[arg-type]


_ECHELLE = ("scale_x", "scale_y")
_MOUVEMENT = ("dx", "dy")


def zoom_punch(start: float, end: float, *, fps: float, intensity: float = INTENSITE) -> Animation:
    """Montée rapide, plateau, descente — l'effet « zoom dézoom ».

    `start`, `end` : fenêtre du calque, en secondes. `fps` : images/seconde.
    `intensity` : [0, 1]. Anime `scale_x` et `scale_y` (sans unité, 1.0 = neutre).
    """
    return _cuire("zoomPunch", start, end, fps, intensity, None, _ECHELLE)


def zoom_in(start: float, end: float, *, fps: float, intensity: float = INTENSITE) -> Animation:
    """Zoom lent et lissé de 1.0 vers `1 + 0.5 * intensity`. Unités : voir `zoom_punch`."""
    return _cuire("zoomIn", start, end, fps, intensity, None, _ECHELLE)


def zoom_out(start: float, end: float, *, fps: float, intensity: float = INTENSITE) -> Animation:
    """Dézoom lent et lissé, de `1 + 0.5 * intensity` vers 1.0. Unités : voir `zoom_punch`."""
    return _cuire("zoomOut", start, end, fps, intensity, None, _ECHELLE)


def shake(
    start: float, end: float, *, fps: float, box: tuple[float, float], intensity: float = INTENSITE
) -> Animation:
    """Secousse : bruit déterministe sur `dx`/`dy`, enveloppe douce aux bords.

    `box` : (largeur, hauteur) en PIXELS de la boîte qui tremble (pour un titre,
    sa boîte `at` convertie en pixels). `dx`/`dy` émis sont en PIXELS. Le calque
    n'est pas agrandi : sur une vidéo, la secousse découvre son bord. Le reste :
    voir `zoom_punch`.
    """
    return _cuire("shake", start, end, fps, intensity, box, _MOUVEMENT)


def shake_zoom(
    start: float, end: float, *, fps: float, box: tuple[float, float], intensity: float = INTENSITE
) -> Animation:
    """Secousse avec un zoom qui retombe. `box` en PIXELS ; anime l'échelle et `dx`/`dy`."""
    return _cuire("shakeZoom", start, end, fps, intensity, box, _ECHELLE + _MOUVEMENT)


def pulse(start: float, end: float, *, fps: float, intensity: float = INTENSITE) -> Animation:
    """Battement régulier de l'échelle (|sin|). Unités : voir `zoom_punch`."""
    return _cuire("pulse", start, end, fps, intensity, None, _ECHELLE)
