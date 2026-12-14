"""Contrôles des quatre primitives de DESSIN — fusion, incrustation, aplat, caret.

    uv run pytest tests/oracles/test_primitive.py -s

Des assertions pures, sans framework ni fixture, sur le modèle d'`image_checks.py`
et de `video_checks.py`. Aucune source extérieure : les quatre primitives se
jugent sur des couleurs et des géométries que la suite fabrique elle-même, ce qui
rend chaque échec reproductible sur une machine neuve.

Chaque contrôle imprime ses NOMBRES même quand il passe. C'est la règle de la
maison : le jour où il casse, les nombres désignent le coupable sans qu'on ait à
chercher. Un composite qui vaut 128 au lieu de 192 dit « mode de fusion
remplacé » ; un gris qui meurt sous une clef et survit sous l'autre dit « seuil
redevenu absolu » ; un caret à la colonne 0 dit « frontière jamais calculée ».

Le contrôle le plus dur est `test_fusion_arithmetique` : il ne juge rien, il
VÉRIFIE UNE ÉGALITÉ. `multiply(a, b) = a·b`, `screen(a, b) = 1 − (1−a)(1−b)`,
`plus(a, b) = min(1, a+b)` sont des formules, pas des avis — et elles tiennent au
niveau de quantification près, parce que Skia compose en RGB encodé en gamma
(mesuré : `screen(0,5 ; 0,5)` rend 192, soit 191,7 arrondi, et non les ~218
qu'une composition linéaire donnerait).
"""

import math

import numpy as np
import skia

from spell.render import cache as raster_cache
from spell.render.color_key import chroma, distance_relative
from spell.render.compositor import BLEND_MODES, render_frame
from spell.render.rasterizer import LINE_HEIGHT, _align
from spell.scene import (
    Animation,
    Caret,
    ColorKey,
    GradientFill,
    GroupContent,
    Keyframe,
    Layer,
    Scene,
    SolidContent,
    SolidFill,
    Stroke,
    Style,
    TitleContent,
)
from spell.scene.layer import Blend
from spell.text.place import layout as text_layout
from tests.polices import necessite_polices

WIDTH, HEIGHT = 540, 960
FPS = 30.0

# La tolérance de couleur, en niveaux sur 255. 1 et non 0 : la composition de
# Skia arrondit au niveau le plus proche (`screen(128, 128)` rend 192 pour 191,7
# exacts), et exiger l'égalité stricte ferait échouer une arithmétique juste sur
# le dernier bit. Au-delà de 1, l'égalité cesserait d'être une égalité : deux
# modes de fusion voisins s'écartent de dizaines de niveaux.
TOLERANCE = 1

# La tolérance d'un DÉGRADÉ, plus large : ses extrémités sont interpolées et
# anti-aliasées sur le bord de la forme, donc le premier pixel n'est jamais tout
# à fait la couleur déclarée.
TOLERANCE_DEGRADE = 3

POLICE = "anton"


# ── briques de mesure ───────────────────────────────────────────────────────


def _pixels(image: skia.Image) -> np.ndarray:
    """Les pixels d'une frame en (H, W, 3), canaux R, V, B.

    La surface du compositeur est `kBGRA_8888` (vérifié par introspection) : on
    retourne donc les trois premiers canaux, sinon tout contrôle sur une couleur
    asymétrique en rouge/bleu jugerait l'inverse de ce qu'il croit.
    """
    octets = np.frombuffer(image.tobytes(), np.uint8).reshape(
        image.height(), image.width(), 4
    )
    return octets[:, :, [2, 1, 0]]


def _en(image: skia.Image, x: int, y: int) -> tuple[int, int, int]:
    """La couleur (R, V, B) d'UN pixel — le témoin d'une égalité arithmétique."""
    return tuple(int(v) for v in _pixels(image)[y, x])


def _rgb(hexa: str) -> tuple[int, int, int]:
    d = hexa.lstrip("#")
    return tuple(int(d[i:i + 2], 16) for i in (0, 2, 4))


def _ecart(a, b) -> int:
    return max(abs(int(x) - int(y)) for x, y in zip(a, b))


def _scene(layers: list[Layer], duration: float = 1.0) -> Scene:
    return Scene(
        width=WIDTH, height=HEIGHT, fps=FPS, duration=duration, layers=layers
    )


def _aplat(
    identifiant: str, z: int, couleur: str, x: float, y: float,
    w: float, h: float, **reglages,
) -> Layer:
    """Un calque d'aplat uni — la brique de tous les contrôles de fusion.

    L'aplat EST la primitive qui rend les autres mesurables : avant lui, poser
    une couleur connue sur une surface connue demandait un titre vide au
    remplissage invisible plus un `Background`, c'est-à-dire de faire reposer le
    contrôle du mode de fusion sur tout le chemin du texte.
    """
    return Layer(
        id=identifiant, kind="solid", z=z, start=0.0, end=99.0,
        x=x, y=y, width=w, height=h,
        content=SolidContent(style=Style(fill=SolidFill(color=couleur))),
        **reglages,
    )


def _duo(fond: str, dessus: str, blend: str) -> skia.Image:
    """Deux aplats pleine boîte, le second fusionné sur le premier.

    Pleine boîte et non plein cadre : la boîte laisse une marge de fond nu
    autour, ce qui permet de lire au même rendu la couleur composée ET la
    couleur du fond seul — et donc d'attraper le cas où la fusion déborde.
    """
    return render_frame(
        _scene([
            _aplat("fond", 0, fond, 0.0, 0.0, 100.0, 100.0),
            _aplat("dessus", 1, dessus, 20.0, 20.0, 60.0, 60.0, blend=blend),
        ]),
        0.0,
    )


# Le centre de la zone composée, et un point de fond nu — en pixels.
CENTRE = (WIDTH // 2, HEIGHT // 2)
HORS = (WIDTH // 20, HEIGHT // 20)


# ── 1. la fusion : une égalité arithmétique ─────────────────────────────────


def _separable(mode: str, a: float, b: float) -> float:
    """La formule CSS/PDF d'un mode séparable, sur un canal dans [0, 1].

    `a` est le FOND (le backdrop), `b` la source. L'asymétrie compte : `overlay`
    et `hard-light` sont le même calcul avec les rôles échangés, et les
    confondre est l'erreur classique — invisible tant qu'on ne teste qu'avec
    `a == b`, ce que les couleurs de cette suite évitent donc soigneusement.
    """
    formules = {
        'multiply': lambda: a * b,
        'screen': lambda: 1 - (1 - a) * (1 - b),
        'plus': lambda: min(1.0, a + b),
        'darken': lambda: min(a, b),
        'lighten': lambda: max(a, b),
        'difference': lambda: abs(a - b),
        'exclusion': lambda: a + b - 2 * a * b,
        'overlay': lambda: _separable('hard-light', b, a),
        'hard-light': lambda: (
            2 * a * b if b <= 0.5 else 1 - 2 * (1 - a) * (1 - b)
        ),
        'color-dodge': lambda: 1.0 if b >= 1.0 else min(1.0, a / (1 - b)),
        'color-burn': lambda: 0.0 if b <= 0.0 else 1 - min(1.0, (1 - a) / b),
    }
    return formules[mode]()


def _compose_attendu(mode: str, fond: str, dessus: str) -> tuple[int, int, int]:
    """La couleur composée PRÉDITE, canal par canal, en 8 bits."""
    return tuple(
        round(255 * _separable(mode, f / 255, d / 255))
        for f, d in zip(_rgb(fond), _rgb(dessus))
    )


# Deux couleurs franchement ASYMÉTRIQUES, et distinctes sur les trois canaux.
# `a == b` rendrait `multiply`, `darken` et `color-burn` indiscernables de
# plusieurs voisins, et une couleur grise laisserait passer une inversion R↔B.
FOND_ESSAI = "#4080C0"
DESSUS_ESSAI = "#C06020"


def test_fusion_arithmetique() -> None:
    """Le composite DOIT valoir la formule — au niveau de quantification près.

    C'est le meilleur oracle des quatre primitives : il ne dépend d'aucun
    jugement, d'aucune image de référence et d'aucun seuil choisi. Les onze
    modes séparables dont la formule est close y passent ; les trois autres
    (`soft-light` et les quatre non séparables) ont des formules à cas que
    `test_fusion_catalogue` couvre autrement.
    """
    for mode in (
        'multiply', 'screen', 'plus', 'darken', 'lighten',
        'difference', 'exclusion', 'overlay', 'hard-light',
        'color-dodge', 'color-burn',
    ):
        attendu = _compose_attendu(mode, FOND_ESSAI, DESSUS_ESSAI)
        obtenu = _en(_duo(FOND_ESSAI, DESSUS_ESSAI, mode), *CENTRE)
        print(f"  {mode:<12} attendu {attendu}  obtenu {obtenu}")
        assert _ecart(attendu, obtenu) <= TOLERANCE, (
            f"{mode} : le composite vaut {obtenu} au lieu de {attendu} — "
            "mode de fusion mal câblé, ou composition en LINÉAIRE au lieu du "
            "gamma (une composition linéaire rendrait sensiblement plus clair)"
        )


def test_fusion_catalogue() -> None:
    """Les seize modes du modèle existent, et aucun n'est un synonyme d'un autre.

    Deux pannes qu'aucune formule n'attraperait : un nom du `Literal` absent de
    la table (le rendu lèverait un `KeyError` au premier montage qui l'emploie)
    et deux noms pointant sur le même `skia.BlendMode` — un copier-coller dans
    la table, qui rendrait `color-burn` à la place de `color-dodge` sans que
    rien ne lève.
    """
    noms = [n for n in Blend.__args__ if n != 'normal']
    assert set(noms) == set(BLEND_MODES), (
        f"le modèle et la table divergent : {set(noms) ^ set(BLEND_MODES)}"
    )
    assert len(set(BLEND_MODES.values())) == len(BLEND_MODES), (
        "deux modes du modèle désignent le MÊME mode Skia"
    )
    rendus = {
        mode: _en(_duo(FOND_ESSAI, DESSUS_ESSAI, mode), *CENTRE) for mode in noms
    }
    nu = _en(_duo(FOND_ESSAI, DESSUS_ESSAI, 'normal'), *CENTRE)
    print(f"  {len(noms)} modes, 'normal' rend {nu}")
    print("  non séparables : " + "  ".join(
        f"{m}={rendus[m]}" for m in ('hue', 'saturation', 'color', 'luminosity')
    ))
    assert nu == _rgb(DESSUS_ESSAI), (
        f"'normal' rend {nu} au lieu de la source {_rgb(DESSUS_ESSAI)} — un "
        "calque opaque non fusionné doit recouvrir, pas se mêler"
    )
    for mode, valeur in rendus.items():
        assert _ecart(valeur, nu) > TOLERANCE, (
            f"{mode} rend la même chose que 'normal' — il n'est pas appliqué"
        )


def test_fusion_hors_zone() -> None:
    """La fusion ne touche QUE la boîte du calque.

    Un mode de fusion posé sur un pinceau s'applique au tracé ; posé par erreur
    sur le canvas ou sur la toile, il repeindrait toute la frame. Le fond nu doit
    donc rester EXACTEMENT la couleur du fond, sous les seize modes.
    """
    attendu = _rgb(FOND_ESSAI)
    for mode in BLEND_MODES:
        obtenu = _en(_duo(FOND_ESSAI, DESSUS_ESSAI, mode), *HORS)
        assert obtenu == attendu, (
            f"{mode} : le fond nu vaut {obtenu} au lieu de {attendu} — la "
            "fusion déborde de la boîte du calque"
        )
    print(f"  fond nu intact sous les {len(BLEND_MODES)} modes : {attendu}")


def test_fusion_groupe() -> None:
    """Un groupe fusionne sa COMPOSITION, pas chacun de ses enfants.

    C'est toute la différence entre un groupe et une boucle, et elle ne se voit
    QUE là où deux enfants se recouvrent. Deux aplats gris OPAQUES posés chacun à
    `plus` s'ajoutent DEUX fois au fond, l'un après l'autre. Les mêmes réunis
    dans un groupe à `plus` se composent d'abord ENTRE EUX — par transparence,
    donc le gris du dessus recouvre simplement celui du dessous — et le résultat,
    un seul gris, s'ajoute UNE fois au fond. Un gris d'écart, et c'est le nombre
    qu'on lit.
    """
    gris = "#303030"
    enfants = [
        _aplat("a", 1, gris, 20.0, 20.0, 50.0, 50.0),
        _aplat("b", 2, gris, 30.0, 30.0, 50.0, 50.0),
    ]
    groupe = Layer(
        id="g", kind="group", z=1, start=0.0, end=99.0,
        x=0.0, y=0.0, width=100.0, height=100.0,
        content=GroupContent(children=enfants),
        blend='plus',
    )
    fond = _aplat("fond", 0, FOND_ESSAI, 0.0, 0.0, 100.0, 100.0)
    par_groupe = _en(render_frame(_scene([fond, groupe]), 0.0), *CENTRE)

    separes = [
        _aplat("a", 1, gris, 20.0, 20.0, 50.0, 50.0, blend='plus'),
        _aplat("b", 2, gris, 30.0, 30.0, 50.0, 50.0, blend='plus'),
    ]
    par_calque = _en(render_frame(_scene([fond, *separes]), 0.0), *CENTRE)

    base = _rgb(FOND_ESSAI)
    g = _rgb(gris)
    attendu_groupe = tuple(min(255, b + v) for b, v in zip(base, g))
    attendu_calque = tuple(min(255, b + v + v) for b, v in zip(base, g))
    print(f"  groupe {par_groupe} (attendu {attendu_groupe})  "
          f"calques séparés {par_calque} (attendu {attendu_calque})")
    assert _ecart(par_groupe, attendu_groupe) <= TOLERANCE, (
        f"le groupe rend {par_groupe} au lieu de {attendu_groupe} — le mode "
        "est-il appliqué à chaque enfant plutôt qu'à leur composition ?"
    )
    assert _ecart(par_calque, attendu_calque) <= TOLERANCE, (
        f"les calques séparés rendent {par_calque} au lieu de {attendu_calque}"
    )
    assert par_groupe != par_calque, (
        "le groupe et deux calques séparés rendent la même chose — le mode est "
        "appliqué enfant par enfant, et la précomposition ne sert à rien"
    )


def test_fusion_court_circuit() -> None:
    """`normal` sans incrustation emprunte EXACTEMENT le chemin d'avant.

    Non pas « rend la même chose » : rend le MÊME objet `None` à la place du
    pinceau. Un `skia.Paint()` nu, même sans réglage, engage son propre chemin de
    rendu, et la frame cesserait d'être identique au bit — c'est la discipline du
    dépôt, celle du `Transform` rendu tel quel et du groupe neutre qui n'alloue
    rien.
    """
    from spell.render.compositor import _est_neutre, _pinceau

    calque = _aplat("x", 0, "#FFFFFF", 0.0, 0.0, 10.0, 10.0)
    assert _est_neutre(calque), "un calque sans fusion ni clef n'est pas neutre"
    assert _pinceau(calque, 1.0) is None, (
        "un calque plein et neutre construit un pinceau — le chemin bit-exact "
        "est rompu"
    )
    assert _pinceau(calque, 0.5) is not None, "l'opacité doit encore peser"
    calque.blend = 'screen'
    assert not _est_neutre(calque)
    assert _pinceau(calque, 1.0) is not None
    print("  pinceau None sans fusion ni clef, non-None dès qu'il y a de quoi")


# ── 2. l'incrustation par couleur ───────────────────────────────────────────


CLE_SATUREE = "#00FF00"
CLE_MOYENNE = "#00A000"


def _incruste(couleur: str, key: ColorKey) -> tuple[int, int, int]:
    """La couleur d'un aplat incrusté, posée sur du NOIR.

    Sur du noir parce que le résultat y vaut alors `source × couverture` : la
    couverture se relit directement, sans avoir à démêler une composition.
    """
    return _en(
        render_frame(
            _scene([
                _aplat("patch", 1, couleur, 20.0, 20.0, 60.0, 60.0, color_key=key)
            ]),
            0.0,
        ),
        *CENTRE,
    )


def _couverture_attendue(couleur: str, cle: str, tol: float, doux: float) -> float:
    """La couverture prédite par le modèle, à partir de la distance RELATIVE."""
    d = distance_relative(couleur, cle)
    return max(0.0, min(1.0, (d - tol) / max(doux, 1e-6)))


def test_incrustation_courbe() -> None:
    """L'alpha après incrustation suit la courbe annoncée, patch par patch.

    `despill = 0` ici, et c'est délibéré : on isole la RAMPE. Le despill modifie
    la couleur des pixels gardés, donc il brouillerait la lecture de la
    couverture, qu'on relit justement comme un rapport de couleurs.
    """
    tol, doux = 0.2, 0.4
    key = lambda c: ColorKey(color=c, tolerance=tol, softness=doux, despill=0.0)
    cas = [
        (CLE_SATUREE, "la clef elle-même : tout part"),
        ("#00A000", "même teinte, moins saturée : à mi-rampe"),
        ("#00D000", "même teinte, presque la clef"),
        ("#808080", "neutre : distance 1,0, tout reste"),
        ("#FF0000", "teinte opposée : tout reste"),
    ]
    for couleur, propos in cas:
        attendue = _couverture_attendue(couleur, CLE_SATUREE, tol, doux)
        obtenue = _incruste(couleur, key(CLE_SATUREE))
        prevue = tuple(round(v * attendue) for v in _rgb(couleur))
        print(f"  {couleur}  d={distance_relative(couleur, CLE_SATUREE):.3f}  "
              f"couverture attendue {attendue:.3f}  {prevue} vs {obtenue}  "
              f"— {propos}")
        assert _ecart(prevue, obtenue) <= TOLERANCE + 1, (
            f"{couleur} : {obtenue} au lieu de {prevue} — la rampe "
            f"(tolerance={tol}, softness={doux}) n'est pas celle du modèle"
        )


def test_cle_saturee_ou_non() -> None:
    """LA preuve : le même réglage se comporte pareil sur deux clefs de saturations
    différentes.

    C'est le défaut d'ffmpeg mis en cage. `vf_chromakey` mesure un rayon ABSOLU,
    et tout pixel neutre est au centre du plan de chrominance : sa distance à la
    clef vaut donc la SATURATION DE LA CLEF, et pas autre chose. Un même réglage
    mange alors la fumée sous une clef moyenne et l'épargne sous une clef franche.

    Le cas est fabriqué exprès : le MÊME patch gris, la MÊME tolérance, deux
    clefs qui ne diffèrent que par leur saturation. Avec des seuils relatifs le
    gris survit des deux côtés, à l'identique ; avec des seuils absolus il
    mourrait d'un seul. On imprime les deux distances — relative et absolue —
    pour que l'asymétrie corrigée reste lisible dans la sortie.
    """
    gris = "#808080"
    key = lambda c: ColorKey(color=c, tolerance=0.4, softness=0.4, despill=0.0)
    sous_saturee = _incruste(gris, key(CLE_SATUREE))
    sous_moyenne = _incruste(gris, key(CLE_MOYENNE))

    absolues = [
        math.hypot(*(p - k for p, k in zip(chroma(gris), chroma(cle))))
        for cle in (CLE_SATUREE, CLE_MOYENNE)
    ]
    relatives = [distance_relative(gris, c) for c in (CLE_SATUREE, CLE_MOYENNE)]
    print(f"  distances ABSOLUES du gris : {absolues[0]:.3f} (clef saturée) vs "
          f"{absolues[1]:.3f} (clef moyenne) — rapport {absolues[0]/absolues[1]:.2f}")
    print(f"  distances RELATIVES        : {relatives[0]:.3f} vs {relatives[1]:.3f}")
    print(f"  gris rendu : {sous_saturee} vs {sous_moyenne}")

    assert abs(relatives[0] - relatives[1]) < 1e-6, (
        "les distances relatives diffèrent — la normalisation par la norme de "
        "la chroma de la clef n'est pas appliquée"
    )
    assert absolues[0] / absolues[1] > 1.4, (
        "les distances absolues ne diffèrent pas assez : le cas d'essai ne "
        "démontre plus rien, choisir deux clefs plus contrastées"
    )
    assert sous_saturee == sous_moyenne, (
        f"le gris rend {sous_saturee} sous la clef saturée et {sous_moyenne} "
        "sous la clef moyenne — les seuils sont redevenus ABSOLUS"
    )
    assert _ecart(sous_saturee, _rgb(gris)) <= TOLERANCE, (
        f"le gris est entamé ({sous_saturee}) alors que sa distance vaut 1,0 et "
        "que tolerance + softness = 0,8"
    )


def _luma(couleur) -> float:
    """La luminance BT.601 d'une couleur — ce que le despill doit préserver."""
    r, v, b = couleur
    return 0.299 * r + 0.587 * v + 0.114 * b


def test_despill() -> None:
    """La dominante résiduelle part, et la clarté du pixel reste.

    La fumée d'une explosion sur fond vert garde un voile vert que l'incrustation
    seule ne retire pas : elle est trop loin de la clef pour être découpée, assez
    près pour en être teintée. Le despill retire la part de chroma ALIGNÉE sur la
    clef, ce qui ramène ici un blanc verdâtre au neutre — et il le fait dans le
    plan de chrominance, donc À LUMINANCE CONSTANTE : une fumée dévertie ne
    s'assombrit pas.

    L'oracle est double, parce qu'un despill qui assombrit « marche » aussi : on
    vérifie la NEUTRALITÉ (R ≈ V ≈ B) *et* la conservation de la luminance.
    """
    verdatre = "#C0FFC0"
    sans = _incruste(verdatre, ColorKey(
        color=CLE_SATUREE, tolerance=0.2, softness=0.3, despill=0.0))
    avec = _incruste(verdatre, ColorKey(
        color=CLE_SATUREE, tolerance=0.2, softness=0.3, despill=1.0))
    print(f"  {verdatre} : sans despill {sans} (écart canaux "
          f"{max(sans) - min(sans)})  avec despill {avec} (écart "
          f"{max(avec) - min(avec)})")
    print(f"  luminance {_luma(sans):.1f} → {_luma(avec):.1f}")
    assert max(sans) - min(sans) > 40, (
        "le patch d'essai n'est plus assez teinté pour démontrer quoi que ce soit"
    )
    assert max(avec) - min(avec) <= 2, (
        f"après despill le pixel vaut encore {avec} — la dominante alignée sur "
        "la clef n'est pas retirée"
    )
    assert abs(_luma(avec) - _luma(sans)) <= 2.0, (
        f"la luminance passe de {_luma(sans):.1f} à {_luma(avec):.1f} — le "
        "despill touche à la luma au lieu de la seule chrominance"
    )


def test_incrustation_opposee() -> None:
    """Une teinte OPPOSÉE à la clef n'est ni découpée, ni « despillée ».

    La projection de la chroma sur la direction de la clef est NÉGATIVE pour une
    teinte opposée (du magenta sous une clef verte). Sans la borne à zéro du
    shader, le despill la RENFORCERAIT au lieu de la retirer — un défaut qui ne
    se voit pas sur un plateau vert, où rien n'est magenta, et qui saute aux yeux
    sur le premier sujet rouge.
    """
    magenta = "#FF00FF"
    key = ColorKey(color=CLE_SATUREE, tolerance=0.2, softness=0.3, despill=1.0)
    obtenu = _incruste(magenta, key)
    print(f"  {magenta} sous une clef verte, despill plein → {obtenu}")
    assert _ecart(obtenu, _rgb(magenta)) <= TOLERANCE, (
        f"{obtenu} au lieu de {_rgb(magenta)} — la projection sur la direction "
        "de la clef n'est pas bornée à zéro"
    )


def test_cle_neutre_refusee() -> None:
    """Une clef grise est refusée par un MESSAGE, pas par une division par zéro.

    C'est la limite assumée du modèle relatif : la distance clef-neutre sert de
    dénominateur, donc une clef sans chroma n'a pas de seuil qui veuille dire
    quelque chose. Laisser passer rendrait des `inf` et des `NaN` dans le shader,
    c'est-à-dire des pixels arbitraires et aucune plainte.
    """
    from spell.render.color_key import color_filter

    for neutre in ("#808080", "#FFFFFF", "#000000"):
        try:
            color_filter(ColorKey(color=neutre))
        except ValueError as faute:
            assert "NEUTRE" in str(faute)
        else:
            raise AssertionError(f"la clef neutre {neutre} a été acceptée")
    print("  #808080, #FFFFFF et #000000 refusées avec un message")


# ── 3. l'aplat ──────────────────────────────────────────────────────────────


# Des pourcentages choisis pour tomber sur des ENTIERS : 20 % de 540 = 108,
# 30 % de 960 = 288. Un bord fractionnaire serait anti-aliasé et le compte de
# pixels exacts cesserait d'être exact — l'oracle se diluerait en « à peu près ».
APLAT_X, APLAT_Y, APLAT_W, APLAT_H = 20.0, 30.0, 40.0, 25.0


def test_aplat_geometrie() -> None:
    """Un aplat de taille connue : compte de pixels EXACT et couleur EXACTE.

    Le piège qu'un simple « il y a du blanc » laisserait passer est le décalage
    d'un pixel — bord inclus en trop, origine prise sur la surface rastérisée au
    lieu de la boîte. On compte donc les pixels à la couleur voulue, et on
    compare à `largeur × hauteur` sans la moindre marge.
    """
    couleur = "#FFD60A"
    frame = render_frame(
        _scene([_aplat("a", 1, couleur, APLAT_X, APLAT_Y, APLAT_W, APLAT_H)]), 0.0
    )
    pixels = _pixels(frame)
    attendu_w = round(APLAT_W / 100 * WIDTH)
    attendu_h = round(APLAT_H / 100 * HEIGHT)
    masque = np.all(pixels == np.array(_rgb(couleur), np.uint8), axis=2)
    ys, xs = np.nonzero(masque)
    boite = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    attendue = (
        round(APLAT_X / 100 * WIDTH), round(APLAT_Y / 100 * HEIGHT),
        round(APLAT_X / 100 * WIDTH) + attendu_w,
        round(APLAT_Y / 100 * HEIGHT) + attendu_h,
    )
    print(f"  {int(masque.sum())} pixels exacts (attendu "
          f"{attendu_w * attendu_h})  boîte {boite} (attendue {attendue})")
    assert int(masque.sum()) == attendu_w * attendu_h, (
        f"{int(masque.sum())} pixels à la couleur exacte au lieu de "
        f"{attendu_w * attendu_h} — bord rogné, débordé, ou couleur altérée"
    )
    assert boite == attendue, f"l'aplat est posé en {boite} au lieu de {attendue}"


def test_aplat_degrade() -> None:
    """Un dégradé : les deux EXTRÉMITÉS valent les couleurs déclarées.

    L'aplat réutilise le `Style` du texte, donc il hérite des dégradés sans une
    ligne de plus — encore faut-il que l'axe traverse bien la boîte. À 0° le
    dégradé va de gauche à droite : on relit le premier et le dernier pixel de la
    ligne médiane, les deux seuls endroits où la couleur déclarée est censée
    apparaître telle quelle.
    """
    depart, arrivee = "#FF2A00", "#0A5CFF"
    calque = Layer(
        id="d", kind="solid", z=1, start=0.0, end=99.0,
        x=APLAT_X, y=APLAT_Y, width=APLAT_W, height=APLAT_H,
        content=SolidContent(style=Style(fill=GradientFill(
            stops=[(0.0, depart), (1.0, arrivee)], angle=0.0
        ))),
    )
    frame = render_frame(_scene([calque]), 0.0)
    x0 = round(APLAT_X / 100 * WIDTH)
    x1 = x0 + round(APLAT_W / 100 * WIDTH) - 1
    y = round((APLAT_Y + APLAT_H / 2) / 100 * HEIGHT)
    gauche, droite = _en(frame, x0, y), _en(frame, x1, y)
    print(f"  gauche {gauche} (attendu {_rgb(depart)})  "
          f"droite {droite} (attendu {_rgb(arrivee)})")
    assert _ecart(gauche, _rgb(depart)) <= TOLERANCE_DEGRADE, (
        f"l'extrémité gauche vaut {gauche} au lieu de {_rgb(depart)}"
    )
    assert _ecart(droite, _rgb(arrivee)) <= TOLERANCE_DEGRADE, (
        f"l'extrémité droite vaut {droite} au lieu de {_rgb(arrivee)}"
    )


def test_aplat_rond() -> None:
    """`shape='circle'` inscrit l'ELLIPSE dans la boîte, coins compris.

    Une forme ronde se prouve par son AIRE autant que par ses coins : un
    `drawOval` oublié laisserait un rectangle (aire 1,0 au lieu de π/4 ≈ 0,785),
    et un masque appliqué après le tracé laisserait les coins pleins. On mesure
    les deux.
    """
    couleur = "#FFFFFF"
    calque = Layer(
        id="r", kind="solid", z=1, start=0.0, end=99.0,
        x=APLAT_X, y=APLAT_Y, width=APLAT_W, height=APLAT_H,
        content=SolidContent(
            style=Style(fill=SolidFill(color=couleur)), shape="circle"
        ),
    )
    pixels = _pixels(render_frame(_scene([calque]), 0.0))
    x0, y0 = round(APLAT_X / 100 * WIDTH), round(APLAT_Y / 100 * HEIGHT)
    w, h = round(APLAT_W / 100 * WIDTH), round(APLAT_H / 100 * HEIGHT)
    peints = int((pixels.max(axis=2) > 127).sum())
    part = peints / (w * h)
    coin = tuple(int(v) for v in pixels[y0 + 1, x0 + 1])
    centre = tuple(int(v) for v in pixels[y0 + h // 2, x0 + w // 2])
    print(f"  aire {peints}/{w * h} = {part:.3f} (π/4 = {math.pi / 4:.3f})  "
          f"coin {coin}  centre {centre}")
    assert abs(part - math.pi / 4) < 0.01, (
        f"l'aire peinte vaut {part:.3f} de la boîte au lieu de π/4 — la forme "
        "n'est pas l'ellipse inscrite"
    )
    assert coin == (0, 0, 0), f"le coin vaut {coin} : la forme déborde de l'ellipse"
    assert centre == _rgb(couleur), f"le centre vaut {centre}"


def test_aplat_habille() -> None:
    """L'aplat hérite de TOUTE la pipeline d'effets du `Style`.

    C'est la raison d'être du choix de modèle : un `SolidContent` qui porterait
    une simple couleur aurait réclamé un second vocabulaire pour les contours,
    les ombres et les halos. On vérifie donc qu'un contour DÉBORDE réellement de
    la boîte — ce qui prouve au passage que la marge de la surface rastérisée est
    calculée, et non laissée à zéro comme elle le serait pour un rectangle nu.
    """
    calque = Layer(
        id="h", kind="solid", z=1, start=0.0, end=99.0,
        x=APLAT_X, y=APLAT_Y, width=APLAT_W, height=APLAT_H,
        content=SolidContent(style=Style(
            fill=SolidFill(color="#101010"),
            strokes=[Stroke(width=1.0, fill=SolidFill(color="#FF00FF"))],
        )),
    )
    pixels = _pixels(render_frame(_scene([calque]), 0.0))
    x0, y0 = round(APLAT_X / 100 * WIDTH), round(APLAT_Y / 100 * HEIGHT)
    epaisseur = 1.0 / 100 * HEIGHT
    dehors = tuple(int(v) for v in pixels[y0 + 10, x0 - round(epaisseur / 3)])
    print(f"  contour d'épaisseur {epaisseur:.1f} px : pixel hors boîte {dehors}")
    assert dehors[0] > 100 and dehors[2] > 100, (
        f"rien de peint hors de la boîte ({dehors}) — le contour est rogné, "
        "donc la marge de la surface n'a pas été calculée"
    )


# ── 4. le caret ─────────────────────────────────────────────────────────────


CARET_TEXTE = "ABCDEF"
CARET_COULEUR = "#FF00FF"
CARET_X, CARET_Y, CARET_W, CARET_H = 5.0, 40.0, 90.0, 12.0
CARET_TAILLE = 5.0


def _titre_caret(position: float, animation=None) -> Layer:
    """Un titre blanc, aligné à gauche en haut, et son caret magenta.

    Aligné à gauche et en haut parce que l'oracle compare une COLONNE DE PIXELS à
    une avance du moteur de texte : un centrage ferait dépendre l'attendu de
    l'encre du texte, donc des lettres tapées, et le contrôle cesserait de parler
    du caret.
    """
    return Layer(
        id="t", kind="title", z=1, start=0.0, end=99.0,
        x=CARET_X, y=CARET_Y, width=CARET_W, height=CARET_H,
        content=TitleContent(
            text=CARET_TEXTE, font_id=POLICE, font_size=CARET_TAILLE,
            style=Style(fill=SolidFill(color="#FFFFFF")),
            horizontal_align="left", vertical_align="top",
            caret=Caret(
                style=Style(fill=SolidFill(color=CARET_COULEUR)),
                width=0.06,
                position=[Keyframe(0.0, position)],
                animation=animation,
            ),
        ),
    )


def _avances() -> list[float]:
    """L'avance de plume devant CHAQUE caractère, mesurée par le moteur de texte.

    C'est l'instrument de mesure indépendant du contrôle : on refait la mise en
    page avec les mêmes paramètres que le rastériseur et l'on relit les positions
    de plume que HarfBuzz a produites. La dernière valeur est l'avance de la
    ligne entière — la position du caret quand tout le texte est franchi.
    """
    font_px = CARET_TAILLE / 100 * HEIGHT
    box_w = round(CARET_W / 100 * WIDTH)
    box_h = round(CARET_H / 100 * HEIGHT)
    layout = text_layout(
        CARET_TEXTE, POLICE, font_px, box_w, LINE_HEIGHT * font_px, "break_word"
    )
    _align(_titre_caret(0.0).content, layout, box_w, box_h)
    par_source = {}
    for line in layout.lines:
        for run in line.runs:
            for px, cluster in zip(run.positions, run.clusters):
                par_source.setdefault(run.source + cluster, line.x + run.dx + px)
    ligne = layout.lines[-1]
    return [par_source[i] for i in range(len(CARET_TEXTE))] + [
        ligne.x + ligne.width
    ]


def _masque_caret(frame: skia.Image) -> np.ndarray:
    """Le masque booléen des pixels du caret — reconnu à sa COULEUR.

    Le caret est la seule chose magenta de la scène : on le repère à sa teinte et
    non à sa position, ce qui est tout l'intérêt — mesurer dans les PIXELS ce que
    le modèle a calculé, au lieu de redemander au modèle. Les trois mesures du
    caret (sa colonne, sa bande, son encre) partent toutes d'ici : un seuil qui
    dériverait d'une fonction à l'autre rendrait leurs verdicts incomparables.
    """
    pixels = _pixels(frame).astype(np.int16)
    return (
        (pixels[:, :, 0] > 120) & (pixels[:, :, 1] < 90) & (pixels[:, :, 2] > 120)
    )


def _colonne_caret(frame: skia.Image) -> int | None:
    """La colonne la plus à GAUCHE où le caret est peint, ou `None`."""
    xs = np.nonzero(_masque_caret(frame).any(axis=0))[0]
    return int(xs.min()) if len(xs) else None


@necessite_polices
def test_caret_avance() -> None:
    """La position du caret ÉGALE l'avance du texte franchi.

    L'oracle met face à face deux mesures indépendantes : d'un côté les pixels
    magenta de la frame rendue, de l'autre les avances de plume que le moteur de
    texte a produites. Le caret posé à l'origine — la panne naïve — se voit tout
    de suite : la colonne mesurée vaudrait celle de la boîte pour toutes les
    fractions.
    """
    avances = _avances()
    base = CARET_X / 100 * WIDTH
    nombre = len(CARET_TEXTE)
    for unite in range(nombre + 1):
        # La fraction du MILIEU de la case, pour ne pas éprouver l'arrondi de
        # `caret_unit` ici — `test_caret_unite` s'en charge.
        position = unite / nombre + 0.5 / nombre if unite < nombre else 1.0
        attendu = round(base + avances[unite])
        mesure = _colonne_caret(render_frame(_scene([_titre_caret(position)]), 0.0))
        print(f"  unité {unite}  position {position:.3f}  "
              f"colonne {mesure} (attendue {attendu})")
        assert mesure is not None, f"aucun caret tracé à la position {position}"
        assert abs(mesure - attendu) <= 1, (
            f"le caret est colonne {mesure} au lieu de {attendu} — la frontière "
            "du texte franchi n'est pas celle du moteur de texte"
        )


@necessite_polices
def test_caret_unite() -> None:
    """Quand la frontière avance d'UNE unité, le caret avance de l'avance de cette
    unité.

    C'est la propriété différentielle, et elle attrape ce que la position absolue
    laisserait passer : un caret calé sur l'unité suivante, ou sur la précédente,
    tombe juste à une extrémité et faux partout ailleurs. On compare donc les
    ÉCARTS, mesurés dans les pixels, aux largeurs d'avance du moteur de texte.
    """
    avances = _avances()
    nombre = len(CARET_TEXTE)
    colonnes = [
        _colonne_caret(render_frame(
            _scene([_titre_caret(unite / nombre + 0.5 / nombre)]), 0.0
        ))
        for unite in range(nombre)
    ]
    for unite in range(nombre - 1):
        pas_mesure = colonnes[unite + 1] - colonnes[unite]
        pas_attendu = avances[unite + 1] - avances[unite]
        print(f"  « {CARET_TEXTE[unite]} » : pas de {pas_mesure} px "
              f"(avance du glyphe {pas_attendu:.2f} px)")
        assert abs(pas_mesure - pas_attendu) <= 1, (
            f"le caret avance de {pas_mesure} px pour « {CARET_TEXTE[unite]} » "
            f"alors que ce glyphe avance de {pas_attendu:.2f} px"
        )


def _bande_magenta(frame: skia.Image) -> tuple[int, int]:
    """Les colonnes extrêmes où le caret est peint, élargies d'une marge d'AA.

    Deux colonnes de marge : le bord du trait est anti-aliasé, donc il teinte
    légèrement ses voisines sans y dominer. Les compter dans la bande du caret
    évite de prendre un dégradé de bord pour un texte qui aurait bougé.
    """
    xs = np.nonzero(_masque_caret(frame).any(axis=0))[0]
    return int(xs.min()) - 2, int(xs.max()) + 3


def _pixels_caret(frame: skia.Image) -> int:
    """Le nombre de pixels franchement magenta — l'encre du caret."""
    return int(_masque_caret(frame).sum())


@necessite_polices
def test_caret_clignote() -> None:
    """Le caret clignote SANS que le texte clignote — la décision ouverte, éprouvée.

    `Transform.opacity` est une propriété du CALQUE ENTIER : l'animer éteindrait
    le titre avec son curseur. Le caret porte donc sa PROPRE `Animation`, lue au
    même interpolateur, sur la même horloge relative au calque, avec les mêmes
    courbes — un clignotement à 2 Hz est une suite de keyframes `hold`, jamais un
    champ de fréquence.

    L'oracle est volontairement brutal : hors de la BANDE DE COLONNES qu'occupe
    le caret, les deux frames doivent être identiques AU BIT. Toute fuite du
    clignotement vers le texte — une opacité appliquée au pinceau du titre, une
    passe d'effet oubliée — déplacerait au moins un pixel hors de cette bande.
    """
    clignote = Animation(tracks={'opacity': [
        Keyframe(0.0, 1.0, 'hold'), Keyframe(0.25, 0.0, 'hold'),
        Keyframe(0.50, 1.0, 'hold'),
    ]})
    scene = _scene([_titre_caret(0.5, animation=clignote)])
    allume, eteint = render_frame(scene, 0.0), render_frame(scene, 0.3)
    gauche, droite = _bande_magenta(allume)
    a, b = _pixels(allume), _pixels(eteint)
    hors = np.ones(WIDTH, bool)
    hors[gauche:droite] = False
    differents = int((a[:, hors] != b[:, hors]).any(axis=1).sum())
    print(f"  caret : {_pixels_caret(allume)} px allumé → "
          f"{_pixels_caret(eteint)} px éteint")
    print(f"  bande du caret : colonnes {gauche}–{droite - 1} ; "
          f"{differents} pixels changés hors de cette bande")
    assert _pixels_caret(allume) > 0, "le caret n'est pas tracé à l'instant allumé"
    assert _pixels_caret(eteint) == 0, (
        f"{_pixels_caret(eteint)} pixels de caret subsistent à l'instant éteint"
    )
    assert differents == 0, (
        f"{differents} pixels changent hors de la bande du caret — le "
        "clignotement emporte le titre avec le curseur"
    )
    assert int((a.min(axis=2) > 200).sum()) > 0, "le texte d'essai n'est pas tracé"


@necessite_polices
def test_caret_cle_cache() -> None:
    """Deux positions de caret différentes ne doivent PAS partager la clé de cache.

    Le pire défaut d'un cache est l'image périmée : elle ne lève jamais, elle a
    l'air d'un rendu. Un caret qui bouge sans entrer dans la clé servirait un
    curseur resté en arrière pendant toute la frappe. On rend deux instants, on
    revient au premier, et l'on exige à la fois des images DIFFÉRENTES et un
    succès de cache au retour — sans quoi la clé serait devenue trop fine et ne
    toucherait plus jamais.
    """
    actif = raster_cache.is_enabled()
    raster_cache.set_enabled(True)
    raster_cache.cache().clear()
    bouge = [Keyframe(0.0, 0.0), Keyframe(1.0, 1.0)]
    calque = _titre_caret(0.0)
    calque.content.caret.position = bouge
    scene = _scene([calque])
    try:
        premier = _colonne_caret(render_frame(scene, 0.0))
        second = _colonne_caret(render_frame(scene, 0.9))
        avant = raster_cache.cache().hits.get("title_fige", 0)
        retour = _colonne_caret(render_frame(scene, 0.0))
        apres = raster_cache.cache().hits.get("title_fige", 0)
    finally:
        raster_cache.set_enabled(actif)
        raster_cache.cache().clear()
    print(f"  colonnes {premier} → {second}, retour {retour}  "
          f"succès de cache au retour = {apres - avant}")
    assert premier != second, (
        "le caret est au même endroit aux deux instants — soit il ne bouge "
        "pas, soit le cache sert une image périmée"
    )
    assert retour == premier, "le retour au premier instant ne redonne pas la même image"
    assert apres > avant, (
        "le cache n'a pas servi au retour — l'état du caret mis dans la clé "
        "est-il plus fin que les pixels qu'il décrit ?"
    )


@necessite_polices
def test_caret_court_circuit() -> None:
    """Sans caret, le titre ne change NI de pixels NI de clé de cache.

    La porte bit-exacte du titre : `caret is None` ne doit ni ajouter de marge
    (donc ni déplacer l'ancre), ni ajouter de composante à la clé qui empêcherait
    deux frames identiques de se partager une entrée.
    """
    nu = _titre_caret(0.5)
    nu.content.caret = None
    scene = _scene([nu])
    a, b = render_frame(scene, 0.0), render_frame(scene, 0.7)
    assert a.tobytes() == b.tobytes(), (
        "un titre SANS caret rend deux frames différentes — quelque chose du "
        "chemin du caret s'exécute quand même"
    )
    jeton = raster_cache._token(nu, WIDTH, HEIGHT, 0.0, 1.0)
    assert jeton is not None and jeton[1] is None, (
        f"la clé d'un titre sans caret porte un état de caret : {jeton[1]!r}"
    )
    print("  frames identiques au bit, composante de caret nulle dans la clé")


CHECKS = (
    test_fusion_arithmetique,
    test_fusion_catalogue,
    test_fusion_hors_zone,
    test_fusion_groupe,
    test_fusion_court_circuit,
    test_incrustation_courbe,
    test_cle_saturee_ou_non,
    test_despill,
    test_incrustation_opposee,
    test_cle_neutre_refusee,
    test_aplat_geometrie,
    test_aplat_degrade,
    test_aplat_rond,
    test_aplat_habille,
    test_caret_avance,
    test_caret_unite,
    test_caret_clignote,
    test_caret_cle_cache,
    test_caret_court_circuit,
)


if __name__ == "__main__":
    for check in CHECKS:
        print(check.__name__)
        check()
    print(f"OK — {len(CHECKS)} contrôles")
