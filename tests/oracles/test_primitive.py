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

Le contrôle le plus dur est `test_blend_arithmetic` : il ne juge rien, il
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
from tests.font_guard import needs_fonts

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
GRADIENT_TOLERANCE = 3

FONT_ID = "anton"


# ── briques de mesure ───────────────────────────────────────────────────────


def _pixels(image: skia.Image) -> np.ndarray:
    """Les pixels d'une frame en (H, W, 3), canaux R, V, B.

    La surface du compositeur est `kBGRA_8888` (vérifié par introspection) : on
    retourne donc les trois premiers canaux, sinon tout contrôle sur une couleur
    asymétrique en rouge/bleu jugerait l'inverse de ce qu'il croit.
    """
    raw_bytes = np.frombuffer(image.tobytes(), np.uint8).reshape(
        image.height(), image.width(), 4
    )
    return raw_bytes[:, :, [2, 1, 0]]


def _at(image: skia.Image, x: int, y: int) -> tuple[int, int, int]:
    """La couleur (R, V, B) d'UN pixel — le témoin d'une égalité arithmétique."""
    return tuple(int(v) for v in _pixels(image)[y, x])


def _rgb(hex_color: str) -> tuple[int, int, int]:
    d = hex_color.lstrip("#")
    return tuple(int(d[i:i + 2], 16) for i in (0, 2, 4))


def _max_diff(a, b) -> int:
    return max(abs(int(x) - int(y)) for x, y in zip(a, b))


def _scene(layers: list[Layer], duration: float = 1.0) -> Scene:
    return Scene(
        width=WIDTH, height=HEIGHT, fps=FPS, duration=duration, layers=layers
    )


def _solid_layer(
    layer_id: str, z: int, color: str, x: float, y: float,
    w: float, h: float, **settings,
) -> Layer:
    """Un calque d'aplat uni — la brique de tous les contrôles de fusion.

    L'aplat EST la primitive qui rend les autres mesurables : avant lui, poser
    une couleur connue sur une surface connue demandait un titre vide au
    remplissage invisible plus un `Background`, c'est-à-dire de faire reposer le
    contrôle du mode de fusion sur tout le chemin du texte.
    """
    return Layer(
        id=layer_id, kind="solid", z=z, start=0.0, end=99.0,
        x=x, y=y, width=w, height=h,
        content=SolidContent(style=Style(fill=SolidFill(color=color))),
        **settings,
    )


def _pair(backdrop: str, top: str, blend: str) -> skia.Image:
    """Deux aplats pleine boîte, le second fusionné sur le premier.

    Pleine boîte et non plein cadre : la boîte laisse une marge de fond nu
    autour, ce qui permet de lire au même rendu la couleur composée ET la
    couleur du fond seul — et donc d'attraper le cas où la fusion déborde.
    """
    return render_frame(
        _scene([
            _solid_layer("backdrop", 0, backdrop, 0.0, 0.0, 100.0, 100.0),
            _solid_layer("upper", 1, top, 20.0, 20.0, 60.0, 60.0, blend=blend),
        ]),
        0.0,
    )


# Le centre de la zone composée, et un point de fond nu — en pixels.
CENTER = (WIDTH // 2, HEIGHT // 2)
OFF_CENTER = (WIDTH // 20, HEIGHT // 20)


# ── 1. la fusion : une égalité arithmétique ─────────────────────────────────


def _separable(mode: str, a: float, b: float) -> float:
    """La formule CSS/PDF d'un mode séparable, sur un canal dans [0, 1].

    `a` est le FOND (le backdrop), `b` la source. L'asymétrie compte : `overlay`
    et `hard-light` sont le même calcul avec les rôles échangés, et les
    confondre est l'erreur classique — invisible tant qu'on ne teste qu'avec
    `a == b`, ce que les couleurs de cette suite évitent donc soigneusement.
    """
    formulas = {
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
    return formulas[mode]()


def _expected_composite(mode: str, backdrop: str, top: str) -> tuple[int, int, int]:
    """La couleur composée PRÉDITE, canal par canal, en 8 bits."""
    return tuple(
        round(255 * _separable(mode, f / 255, d / 255))
        for f, d in zip(_rgb(backdrop), _rgb(top))
    )


# Deux couleurs franchement ASYMÉTRIQUES, et distinctes sur les trois canaux.
# `a == b` rendrait `multiply`, `darken` et `color-burn` indiscernables de
# plusieurs voisins, et une couleur grise laisserait passer une inversion R↔B.
BACKDROP_TRIAL = "#4080C0"
TOP_TRIAL = "#C06020"


def test_blend_arithmetic() -> None:
    """Le composite DOIT valoir la formule — au niveau de quantification près.

    C'est le meilleur oracle des quatre primitives : il ne dépend d'aucun
    jugement, d'aucune image de référence et d'aucun seuil choisi. Les onze
    modes séparables dont la formule est close y passent ; les trois autres
    (`soft-light` et les quatre non séparables) ont des formules à cas que
    `test_blend_catalog` couvre autrement.
    """
    for mode in (
        'multiply', 'screen', 'plus', 'darken', 'lighten',
        'difference', 'exclusion', 'overlay', 'hard-light',
        'color-dodge', 'color-burn',
    ):
        expected = _expected_composite(mode, BACKDROP_TRIAL, TOP_TRIAL)
        actual = _at(_pair(BACKDROP_TRIAL, TOP_TRIAL, mode), *CENTER)
        print(f"  {mode:<12} attendu {expected}  obtenu {actual}")
        assert _max_diff(expected, actual) <= TOLERANCE, (
            f"{mode} : le composite vaut {actual} au lieu de {expected} — "
            "mode de fusion mal câblé, ou composition en LINÉAIRE au lieu du "
            "gamma (une composition linéaire rendrait sensiblement plus clair)"
        )


def test_blend_catalog() -> None:
    """Les seize modes du modèle existent, et aucun n'est un synonyme d'un autre.

    Deux pannes qu'aucune formule n'attraperait : un nom du `Literal` absent de
    la table (le rendu lèverait un `KeyError` au premier montage qui l'emploie)
    et deux noms pointant sur le même `skia.BlendMode` — un copier-coller dans
    la table, qui rendrait `color-burn` à la place de `color-dodge` sans que
    rien ne lève.
    """
    names = [n for n in Blend.__args__ if n != 'normal']
    assert set(names) == set(BLEND_MODES), (
        f"le modèle et la table divergent : {set(names) ^ set(BLEND_MODES)}"
    )
    assert len(set(BLEND_MODES.values())) == len(BLEND_MODES), (
        "deux modes du modèle désignent le MÊME mode Skia"
    )
    renders = {
        mode: _at(_pair(BACKDROP_TRIAL, TOP_TRIAL, mode), *CENTER) for mode in names
    }
    bare = _at(_pair(BACKDROP_TRIAL, TOP_TRIAL, 'normal'), *CENTER)
    print(f"  {len(names)} modes, 'normal' rend {bare}")
    print("  non séparables : " + "  ".join(
        f"{m}={renders[m]}" for m in ('hue', 'saturation', 'color', 'luminosity')
    ))
    assert bare == _rgb(TOP_TRIAL), (
        f"'normal' rend {bare} au lieu de la source {_rgb(TOP_TRIAL)} — un "
        "calque opaque non fusionné doit recouvrir, pas se mêler"
    )
    for mode, value in renders.items():
        assert _max_diff(value, bare) > TOLERANCE, (
            f"{mode} rend la même chose que 'normal' — il n'est pas appliqué"
        )


def test_blend_outside_area() -> None:
    """La fusion ne touche QUE la boîte du calque.

    Un mode de fusion posé sur un pinceau s'applique au tracé ; posé par erreur
    sur le canvas ou sur la toile, il repeindrait toute la frame. Le fond nu doit
    donc rester EXACTEMENT la couleur du fond, sous les seize modes.
    """
    expected = _rgb(BACKDROP_TRIAL)
    for mode in BLEND_MODES:
        actual = _at(_pair(BACKDROP_TRIAL, TOP_TRIAL, mode), *OFF_CENTER)
        assert actual == expected, (
            f"{mode} : le fond nu vaut {actual} au lieu de {expected} — la "
            "fusion déborde de la boîte du calque"
        )
    print(f"  fond nu intact sous les {len(BLEND_MODES)} modes : {expected}")


def test_blend_group() -> None:
    """Un groupe fusionne sa COMPOSITION, pas chacun de ses enfants.

    C'est toute la différence entre un groupe et une boucle, et elle ne se voit
    QUE là où deux enfants se recouvrent. Deux aplats gris OPAQUES posés chacun à
    `plus` s'ajoutent DEUX fois au fond, l'un après l'autre. Les mêmes réunis
    dans un groupe à `plus` se composent d'abord ENTRE EUX — par transparence,
    donc le gris du dessus recouvre simplement celui du dessous — et le résultat,
    un seul gris, s'ajoute UNE fois au fond. Un gris d'écart, et c'est le nombre
    qu'on lit.
    """
    gray = "#303030"
    children = [
        _solid_layer("a", 1, gray, 20.0, 20.0, 50.0, 50.0),
        _solid_layer("b", 2, gray, 30.0, 30.0, 50.0, 50.0),
    ]
    group = Layer(
        id="g", kind="group", z=1, start=0.0, end=99.0,
        x=0.0, y=0.0, width=100.0, height=100.0,
        content=GroupContent(children=children),
        blend='plus',
    )
    backdrop = _solid_layer("backdrop", 0, BACKDROP_TRIAL, 0.0, 0.0, 100.0, 100.0)
    per_group = _at(render_frame(_scene([backdrop, group]), 0.0), *CENTER)

    separate = [
        _solid_layer("a", 1, gray, 20.0, 20.0, 50.0, 50.0, blend='plus'),
        _solid_layer("b", 2, gray, 30.0, 30.0, 50.0, 50.0, blend='plus'),
    ]
    per_layer = _at(render_frame(_scene([backdrop, *separate]), 0.0), *CENTER)

    base = _rgb(BACKDROP_TRIAL)
    g = _rgb(gray)
    expected_group = tuple(min(255, b + v) for b, v in zip(base, g))
    expected_layer = tuple(min(255, b + v + v) for b, v in zip(base, g))
    print(f"  groupe {per_group} (attendu {expected_group})  "
          f"calques séparés {per_layer} (attendu {expected_layer})")
    assert _max_diff(per_group, expected_group) <= TOLERANCE, (
        f"le groupe rend {per_group} au lieu de {expected_group} — le mode "
        "est-il appliqué à chaque enfant plutôt qu'à leur composition ?"
    )
    assert _max_diff(per_layer, expected_layer) <= TOLERANCE, (
        f"les calques séparés rendent {per_layer} au lieu de {expected_layer}"
    )
    assert per_group != per_layer, (
        "le groupe et deux calques séparés rendent la même chose — le mode est "
        "appliqué enfant par enfant, et la précomposition ne sert à rien"
    )


def test_blend_short_circuit() -> None:
    """`normal` sans incrustation emprunte EXACTEMENT le chemin d'avant.

    Non pas « rend la même chose » : rend le MÊME objet `None` à la place du
    pinceau. Un `skia.Paint()` nu, même sans réglage, engage son propre chemin de
    rendu, et la frame cesserait d'être identique au bit — c'est la discipline du
    dépôt, celle du `Transform` rendu tel quel et du groupe neutre qui n'alloue
    rien.
    """
    from spell.render.compositor import _is_neutral, _layer_paint

    layer = _solid_layer("x", 0, "#FFFFFF", 0.0, 0.0, 10.0, 10.0)
    assert _is_neutral(layer), "un calque sans fusion ni clef n'est pas neutre"
    assert _layer_paint(layer, 1.0) is None, (
        "un calque plein et neutre construit un pinceau — le chemin bit-exact "
        "est rompu"
    )
    assert _layer_paint(layer, 0.5) is not None, "l'opacité doit encore peser"
    layer.blend = 'screen'
    assert not _is_neutral(layer)
    assert _layer_paint(layer, 1.0) is not None
    print("  pinceau None sans fusion ni clef, non-None dès qu'il y a de quoi")


# ── 2. l'incrustation par couleur ───────────────────────────────────────────


KEY_SATURATED = "#00FF00"
KEY_MEDIUM = "#00A000"


def _keyed(color: str, key: ColorKey) -> tuple[int, int, int]:
    """La couleur d'un aplat incrusté, posée sur du NOIR.

    Sur du noir parce que le résultat y vaut alors `source × couverture` : la
    couverture se relit directement, sans avoir à démêler une composition.
    """
    return _at(
        render_frame(
            _scene([
                _solid_layer("patch", 1, color, 20.0, 20.0, 60.0, 60.0, color_key=key)
            ]),
            0.0,
        ),
        *CENTER,
    )


def _expected_coverage(color: str, key_color: str, tol: float, soft: float) -> float:
    """La couverture prédite par le modèle, à partir de la distance RELATIVE."""
    d = distance_relative(color, key_color)
    return max(0.0, min(1.0, (d - tol) / max(soft, 1e-6)))


def test_keying_curve() -> None:
    """L'alpha après incrustation suit la courbe annoncée, patch par patch.

    `despill = 0` ici, et c'est délibéré : on isole la RAMPE. Le despill modifie
    la couleur des pixels gardés, donc il brouillerait la lecture de la
    couverture, qu'on relit justement comme un rapport de couleurs.
    """
    tol, soft = 0.2, 0.4
    key = lambda c: ColorKey(color=c, tolerance=tol, softness=soft, despill=0.0)
    cases = [
        (KEY_SATURATED, "la clef elle-même : tout part"),
        ("#00A000", "même teinte, moins saturée : à mi-rampe"),
        ("#00D000", "même teinte, presque la clef"),
        ("#808080", "neutre : distance 1,0, tout reste"),
        ("#FF0000", "teinte opposée : tout reste"),
    ]
    for color, remark in cases:
        expected_cov = _expected_coverage(color, KEY_SATURATED, tol, soft)
        actual_color = _keyed(color, key(KEY_SATURATED))
        predicted = tuple(round(v * expected_cov) for v in _rgb(color))
        print(f"  {color}  d={distance_relative(color, KEY_SATURATED):.3f}  "
              f"couverture attendue {expected_cov:.3f}  {predicted} vs {actual_color}  "
              f"— {remark}")
        assert _max_diff(predicted, actual_color) <= TOLERANCE + 1, (
            f"{color} : {actual_color} au lieu de {predicted} — la rampe "
            f"(tolerance={tol}, softness={soft}) n'est pas celle du modèle"
        )


def test_saturated_or_not_key() -> None:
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
    gray = "#808080"
    key = lambda c: ColorKey(color=c, tolerance=0.4, softness=0.4, despill=0.0)
    under_saturated = _keyed(gray, key(KEY_SATURATED))
    under_medium = _keyed(gray, key(KEY_MEDIUM))

    absolute = [
        math.hypot(*(p - k for p, k in zip(chroma(gray), chroma(key_color))))
        for key_color in (KEY_SATURATED, KEY_MEDIUM)
    ]
    relative = [distance_relative(gray, c) for c in (KEY_SATURATED, KEY_MEDIUM)]
    print(f"  distances ABSOLUES du gris : {absolute[0]:.3f} (clef saturée) vs "
          f"{absolute[1]:.3f} (clef moyenne) — rapport {absolute[0]/absolute[1]:.2f}")
    print(f"  distances RELATIVES        : {relative[0]:.3f} vs {relative[1]:.3f}")
    print(f"  gris rendu : {under_saturated} vs {under_medium}")

    assert abs(relative[0] - relative[1]) < 1e-6, (
        "les distances relatives diffèrent — la normalisation par la norme de "
        "la chroma de la clef n'est pas appliquée"
    )
    assert absolute[0] / absolute[1] > 1.4, (
        "les distances absolues ne diffèrent pas assez : le cas d'essai ne "
        "démontre plus rien, choisir deux clefs plus contrastées"
    )
    assert under_saturated == under_medium, (
        f"le gris rend {under_saturated} sous la clef saturée et {under_medium} "
        "sous la clef moyenne — les seuils sont redevenus ABSOLUS"
    )
    assert _max_diff(under_saturated, _rgb(gray)) <= TOLERANCE, (
        f"le gris est entamé ({under_saturated}) alors que sa distance vaut 1,0 et "
        "que tolerance + softness = 0,8"
    )


def _luma(color) -> float:
    """La luminance BT.601 d'une couleur — ce que le despill doit préserver."""
    r, v, b = color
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
    greenish = "#C0FFC0"
    without_despill = _keyed(greenish, ColorKey(
        color=KEY_SATURATED, tolerance=0.2, softness=0.3, despill=0.0))
    with_despill = _keyed(greenish, ColorKey(
        color=KEY_SATURATED, tolerance=0.2, softness=0.3, despill=1.0))
    print(f"  {greenish} : sans despill {without_despill} (écart canaux "
          f"{max(without_despill) - min(without_despill)})  avec despill {with_despill} (écart "
          f"{max(with_despill) - min(with_despill)})")
    print(f"  luminance {_luma(without_despill):.1f} → {_luma(with_despill):.1f}")
    assert max(without_despill) - min(without_despill) > 40, (
        "le patch d'essai n'est plus assez teinté pour démontrer quoi que ce soit"
    )
    assert max(with_despill) - min(with_despill) <= 2, (
        f"après despill le pixel vaut encore {with_despill} — la dominante alignée sur "
        "la clef n'est pas retirée"
    )
    assert abs(_luma(with_despill) - _luma(without_despill)) <= 2.0, (
        f"la luminance passe de {_luma(without_despill):.1f} à {_luma(with_despill):.1f} — le "
        "despill touche à la luma au lieu de la seule chrominance"
    )


def test_keying_opposite() -> None:
    """Une teinte OPPOSÉE à la clef n'est ni découpée, ni « despillée ».

    La projection de la chroma sur la direction de la clef est NÉGATIVE pour une
    teinte opposée (du magenta sous une clef verte). Sans la borne à zéro du
    shader, le despill la RENFORCERAIT au lieu de la retirer — un défaut qui ne
    se voit pas sur un plateau vert, où rien n'est magenta, et qui saute aux yeux
    sur le premier sujet rouge.
    """
    magenta = "#FF00FF"
    key = ColorKey(color=KEY_SATURATED, tolerance=0.2, softness=0.3, despill=1.0)
    actual = _keyed(magenta, key)
    print(f"  {magenta} sous une clef verte, despill plein → {actual}")
    assert _max_diff(actual, _rgb(magenta)) <= TOLERANCE, (
        f"{actual} au lieu de {_rgb(magenta)} — la projection sur la direction "
        "de la clef n'est pas bornée à zéro"
    )


def test_neutral_key_rejected() -> None:
    """Une clef grise est refusée par un MESSAGE, pas par une division par zéro.

    C'est la limite assumée du modèle relatif : la distance clef-neutre sert de
    dénominateur, donc une clef sans chroma n'a pas de seuil qui veuille dire
    quelque chose. Laisser passer rendrait des `inf` et des `NaN` dans le shader,
    c'est-à-dire des pixels arbitraires et aucune plainte.
    """
    from spell.render.color_key import color_filter

    for neutral in ("#808080", "#FFFFFF", "#000000"):
        try:
            color_filter(ColorKey(color=neutral))
        except ValueError as error:
            assert "NEUTRAL" in str(error)
        else:
            raise AssertionError(f"la clef neutre {neutral} a été acceptée")
    print("  #808080, #FFFFFF et #000000 refusées avec un message")


# ── 3. l'aplat ──────────────────────────────────────────────────────────────


# Des pourcentages choisis pour tomber sur des ENTIERS : 20 % de 540 = 108,
# 30 % de 960 = 288. Un bord fractionnaire serait anti-aliasé et le compte de
# pixels exacts cesserait d'être exact — l'oracle se diluerait en « à peu près ».
SOLID_X, SOLID_Y, SOLID_W, SOLID_H = 20.0, 30.0, 40.0, 25.0


def test_solid_geometry() -> None:
    """Un aplat de taille connue : compte de pixels EXACT et couleur EXACTE.

    Le piège qu'un simple « il y a du blanc » laisserait passer est le décalage
    d'un pixel — bord inclus en trop, origine prise sur la surface rastérisée au
    lieu de la boîte. On compte donc les pixels à la couleur voulue, et on
    compare à `width × height` sans la moindre marge.
    """
    color = "#FFD60A"
    frame = render_frame(
        _scene([_solid_layer("a", 1, color, SOLID_X, SOLID_Y, SOLID_W, SOLID_H)]), 0.0
    )
    pixels = _pixels(frame)
    expected_w = round(SOLID_W / 100 * WIDTH)
    expected_h = round(SOLID_H / 100 * HEIGHT)
    mask = np.all(pixels == np.array(_rgb(color), np.uint8), axis=2)
    ys, xs = np.nonzero(mask)
    box_rect = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    expected_cov = (
        round(SOLID_X / 100 * WIDTH), round(SOLID_Y / 100 * HEIGHT),
        round(SOLID_X / 100 * WIDTH) + expected_w,
        round(SOLID_Y / 100 * HEIGHT) + expected_h,
    )
    print(f"  {int(mask.sum())} pixels exacts (attendu "
          f"{expected_w * expected_h})  boîte {box_rect} (attendue {expected_cov})")
    assert int(mask.sum()) == expected_w * expected_h, (
        f"{int(mask.sum())} pixels à la couleur exacte au lieu de "
        f"{expected_w * expected_h} — bord rogné, débordé, ou couleur altérée"
    )
    assert box_rect == expected_cov, f"l'aplat est posé en {box_rect} au lieu de {expected_cov}"


def test_solid_gradient() -> None:
    """Un dégradé : les deux EXTRÉMITÉS valent les couleurs déclarées.

    L'aplat réutilise le `Style` du texte, donc il hérite des dégradés sans une
    ligne de plus — encore faut-il que l'axe traverse bien la boîte. À 0° le
    dégradé va de gauche à droite : on relit le premier et le dernier pixel de la
    ligne médiane, les deux seuls endroits où la couleur déclarée est censée
    apparaître telle quelle.
    """
    start_color, end_color = "#FF2A00", "#0A5CFF"
    layer = Layer(
        id="d", kind="solid", z=1, start=0.0, end=99.0,
        x=SOLID_X, y=SOLID_Y, width=SOLID_W, height=SOLID_H,
        content=SolidContent(style=Style(fill=GradientFill(
            stops=[(0.0, start_color), (1.0, end_color)], angle=0.0
        ))),
    )
    frame = render_frame(_scene([layer]), 0.0)
    x0 = round(SOLID_X / 100 * WIDTH)
    x1 = x0 + round(SOLID_W / 100 * WIDTH) - 1
    y = round((SOLID_Y + SOLID_H / 2) / 100 * HEIGHT)
    left_color, right_color = _at(frame, x0, y), _at(frame, x1, y)
    print(f"  gauche {left_color} (attendu {_rgb(start_color)})  "
          f"droite {right_color} (attendu {_rgb(end_color)})")
    assert _max_diff(left_color, _rgb(start_color)) <= GRADIENT_TOLERANCE, (
        f"l'extrémité gauche vaut {left_color} au lieu de {_rgb(start_color)}"
    )
    assert _max_diff(right_color, _rgb(end_color)) <= GRADIENT_TOLERANCE, (
        f"l'extrémité droite vaut {right_color} au lieu de {_rgb(end_color)}"
    )


def test_solid_circle() -> None:
    """`shape='circle'` inscrit l'ELLIPSE dans la boîte, coins compris.

    Une forme ronde se prouve par son AIRE autant que par ses coins : un
    `drawOval` oublié laisserait un rectangle (aire 1,0 au lieu de π/4 ≈ 0,785),
    et un masque appliqué après le tracé laisserait les coins pleins. On mesure
    les deux.
    """
    color = "#FFFFFF"
    layer = Layer(
        id="r", kind="solid", z=1, start=0.0, end=99.0,
        x=SOLID_X, y=SOLID_Y, width=SOLID_W, height=SOLID_H,
        content=SolidContent(
            style=Style(fill=SolidFill(color=color)), shape="circle"
        ),
    )
    pixels = _pixels(render_frame(_scene([layer]), 0.0))
    x0, y0 = round(SOLID_X / 100 * WIDTH), round(SOLID_Y / 100 * HEIGHT)
    w, h = round(SOLID_W / 100 * WIDTH), round(SOLID_H / 100 * HEIGHT)
    painted_px = int((pixels.max(axis=2) > 127).sum())
    share = painted_px / (w * h)
    corner = tuple(int(v) for v in pixels[y0 + 1, x0 + 1])
    center = tuple(int(v) for v in pixels[y0 + h // 2, x0 + w // 2])
    print(f"  aire {painted_px}/{w * h} = {share:.3f} (π/4 = {math.pi / 4:.3f})  "
          f"coin {corner}  centre {center}")
    assert abs(share - math.pi / 4) < 0.01, (
        f"l'aire peinte vaut {share:.3f} de la boîte au lieu de π/4 — la forme "
        "n'est pas l'ellipse inscrite"
    )
    assert corner == (0, 0, 0), f"le coin vaut {corner} : la forme déborde de l'ellipse"
    assert center == _rgb(color), f"le centre vaut {center}"


def test_solid_styled() -> None:
    """L'aplat hérite de TOUTE la pipeline d'effets du `Style`.

    C'est la raison d'être du choix de modèle : un `SolidContent` qui porterait
    une simple couleur aurait réclamé un second vocabulaire pour les contours,
    les ombres et les halos. On vérifie donc qu'un contour DÉBORDE réellement de
    la boîte — ce qui prouve au passage que la marge de la surface rastérisée est
    calculée, et non laissée à zéro comme elle le serait pour un rectangle nu.
    """
    layer = Layer(
        id="h", kind="solid", z=1, start=0.0, end=99.0,
        x=SOLID_X, y=SOLID_Y, width=SOLID_W, height=SOLID_H,
        content=SolidContent(style=Style(
            fill=SolidFill(color="#101010"),
            strokes=[Stroke(width=1.0, fill=SolidFill(color="#FF00FF"))],
        )),
    )
    pixels = _pixels(render_frame(_scene([layer]), 0.0))
    x0, y0 = round(SOLID_X / 100 * WIDTH), round(SOLID_Y / 100 * HEIGHT)
    thickness = 1.0 / 100 * HEIGHT
    outside = tuple(int(v) for v in pixels[y0 + 10, x0 - round(thickness / 3)])
    print(f"  contour d'épaisseur {thickness:.1f} px : pixel hors boîte {outside}")
    assert outside[0] > 100 and outside[2] > 100, (
        f"rien de peint hors de la boîte ({outside}) — le contour est rogné, "
        "donc la marge de la surface n'a pas été calculée"
    )


# ── 4. le caret ─────────────────────────────────────────────────────────────


CARET_TEXT = "ABCDEF"
CARET_COLOR = "#FF00FF"
CARET_X, CARET_Y, CARET_W, CARET_H = 5.0, 40.0, 90.0, 12.0
CARET_SIZE = 5.0


def _caret_title(position: float, animation=None) -> Layer:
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
            text=CARET_TEXT, font_id=FONT_ID, font_size=CARET_SIZE,
            style=Style(fill=SolidFill(color="#FFFFFF")),
            horizontal_align="left", vertical_align="top",
            caret=Caret(
                style=Style(fill=SolidFill(color=CARET_COLOR)),
                width=0.06,
                position=[Keyframe(0.0, position)],
                animation=animation,
            ),
        ),
    )


def _measure_advances() -> list[float]:
    """L'avance de plume devant CHAQUE caractère, mesurée par le moteur de texte.

    C'est l'instrument de mesure indépendant du contrôle : on refait la mise en
    page avec les mêmes paramètres que le rastériseur et l'on relit les positions
    de plume que HarfBuzz a produites. La dernière valeur est l'avance de la
    ligne entière — la position du caret quand tout le texte est franchi.
    """
    font_px = CARET_SIZE / 100 * HEIGHT
    box_w = round(CARET_W / 100 * WIDTH)
    box_h = round(CARET_H / 100 * HEIGHT)
    layout = text_layout(
        CARET_TEXT, FONT_ID, font_px, box_w, LINE_HEIGHT * font_px, "break_word"
    )
    _align(_caret_title(0.0).content, layout, box_w, box_h)
    per_source = {}
    for line in layout.lines:
        for run in line.runs:
            for px, cluster in zip(run.positions, run.clusters):
                per_source.setdefault(run.source + cluster, line.x + run.dx + px)
    layout_line = layout.lines[-1]
    return [per_source[i] for i in range(len(CARET_TEXT))] + [
        layout_line.x + layout_line.width
    ]


def _caret_mask(frame: skia.Image) -> np.ndarray:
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


def _caret_column(frame: skia.Image) -> int | None:
    """La colonne la plus à GAUCHE où le caret est peint, ou `None`."""
    xs = np.nonzero(_caret_mask(frame).any(axis=0))[0]
    return int(xs.min()) if len(xs) else None


@needs_fonts
def test_caret_advance() -> None:
    """La position du caret ÉGALE l'avance du texte franchi.

    L'oracle met face à face deux mesures indépendantes : d'un côté les pixels
    magenta de la frame rendue, de l'autre les avances de plume que le moteur de
    texte a produites. Le caret posé à l'origine — la panne naïve — se voit tout
    de suite : la colonne mesurée vaudrait celle de la boîte pour toutes les
    fractions.
    """
    advances = _measure_advances()
    base = CARET_X / 100 * WIDTH
    count = len(CARET_TEXT)
    for units_crossed in range(count + 1):
        # La fraction du MILIEU de la case, pour ne pas éprouver l'arrondi de
        # `caret_unit` ici — `test_caret_unit` s'en charge.
        position = units_crossed / count + 0.5 / count if units_crossed < count else 1.0
        expected = round(base + advances[units_crossed])
        measure = _caret_column(render_frame(_scene([_caret_title(position)]), 0.0))
        print(f"  unité {units_crossed}  position {position:.3f}  "
              f"colonne {measure} (attendue {expected})")
        assert measure is not None, f"aucun caret tracé à la position {position}"
        assert abs(measure - expected) <= 1, (
            f"le caret est colonne {measure} au lieu de {expected} — la frontière "
            "du texte franchi n'est pas celle du moteur de texte"
        )


@needs_fonts
def test_caret_unit() -> None:
    """Quand la frontière avance d'UNE unité, le caret avance de l'avance de cette
    unité.

    C'est la propriété différentielle, et elle attrape ce que la position absolue
    laisserait passer : un caret calé sur l'unité suivante, ou sur la précédente,
    tombe juste à une extrémité et faux partout ailleurs. On compare donc les
    ÉCARTS, mesurés dans les pixels, aux largeurs d'avance du moteur de texte.
    """
    advances = _measure_advances()
    count = len(CARET_TEXT)
    columns = [
        _caret_column(render_frame(
            _scene([_caret_title(units_crossed / count + 0.5 / count)]), 0.0
        ))
        for units_crossed in range(count)
    ]
    for units_crossed in range(count - 1):
        measured_step = columns[units_crossed + 1] - columns[units_crossed]
        expected_step = advances[units_crossed + 1] - advances[units_crossed]
        print(f"  « {CARET_TEXT[units_crossed]} » : pas de {measured_step} px "
              f"(avance du glyphe {expected_step:.2f} px)")
        assert abs(measured_step - expected_step) <= 1, (
            f"le caret avance de {measured_step} px pour « {CARET_TEXT[units_crossed]} » "
            f"alors que ce glyphe avance de {expected_step:.2f} px"
        )


def _magenta_band(frame: skia.Image) -> tuple[int, int]:
    """Les colonnes extrêmes où le caret est peint, élargies d'une marge d'AA.

    Deux colonnes de marge : le bord du trait est anti-aliasé, donc il teinte
    légèrement ses voisines sans y dominer. Les compter dans la bande du caret
    évite de prendre un dégradé de bord pour un texte qui aurait bougé.
    """
    xs = np.nonzero(_caret_mask(frame).any(axis=0))[0]
    return int(xs.min()) - 2, int(xs.max()) + 3


def _caret_pixels(frame: skia.Image) -> int:
    """Le nombre de pixels franchement magenta — l'encre du caret."""
    return int(_caret_mask(frame).sum())


@needs_fonts
def test_caret_blink() -> None:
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
    blink = Animation(tracks={'opacity': [
        Keyframe(0.0, 1.0, 'hold'), Keyframe(0.25, 0.0, 'hold'),
        Keyframe(0.50, 1.0, 'hold'),
    ]})
    scene = _scene([_caret_title(0.5, animation=blink)])
    lit, unlit = render_frame(scene, 0.0), render_frame(scene, 0.3)
    left_color, right_color = _magenta_band(lit)
    a, b = _pixels(lit), _pixels(unlit)
    outside_mask = np.ones(WIDTH, bool)
    outside_mask[left_color:right_color] = False
    different = int((a[:, outside_mask] != b[:, outside_mask]).any(axis=1).sum())
    print(f"  caret : {_caret_pixels(lit)} px allumé → "
          f"{_caret_pixels(unlit)} px éteint")
    print(f"  bande du caret : colonnes {left_color}–{right_color - 1} ; "
          f"{different} pixels changés hors de cette bande")
    assert _caret_pixels(lit) > 0, "le caret n'est pas tracé à l'instant allumé"
    assert _caret_pixels(unlit) == 0, (
        f"{_caret_pixels(unlit)} pixels de caret subsistent à l'instant éteint"
    )
    assert different == 0, (
        f"{different} pixels changent hors de la bande du caret — le "
        "clignotement emporte le titre avec le curseur"
    )
    assert int((a.min(axis=2) > 200).sum()) > 0, "le texte d'essai n'est pas tracé"


@needs_fonts
def test_caret_cache_key() -> None:
    """Deux positions de caret différentes ne doivent PAS partager la clé de cache.

    Le pire défaut d'un cache est l'image périmée : elle ne lève jamais, elle a
    l'air d'un rendu. Un caret qui bouge sans entrer dans la clé servirait un
    curseur resté en arrière pendant toute la frappe. On rend deux instants, on
    revient au premier, et l'on exige à la fois des images DIFFÉRENTES et un
    succès de cache au retour — sans quoi la clé serait devenue trop fine et ne
    toucherait plus jamais.
    """
    enabled = raster_cache.is_enabled()
    raster_cache.set_enabled(True)
    raster_cache.cache().clear()
    moved = [Keyframe(0.0, 0.0), Keyframe(1.0, 1.0)]
    layer = _caret_title(0.0)
    layer.content.caret.position = moved
    scene = _scene([layer])
    try:
        first = _caret_column(render_frame(scene, 0.0))
        second = _caret_column(render_frame(scene, 0.9))
        before = raster_cache.cache().hits.get("title_static", 0)
        returned = _caret_column(render_frame(scene, 0.0))
        after = raster_cache.cache().hits.get("title_static", 0)
    finally:
        raster_cache.set_enabled(enabled)
        raster_cache.cache().clear()
    print(f"  colonnes {first} → {second}, retour {returned}  "
          f"succès de cache au retour = {after - before}")
    assert first != second, (
        "le caret est au même endroit aux deux instants — soit il ne bouge "
        "pas, soit le cache sert une image périmée"
    )
    assert returned == first, "le retour au premier instant ne redonne pas la même image"
    assert after > before, (
        "le cache n'a pas servi au retour — l'état du caret mis dans la clé "
        "est-il plus fin que les pixels qu'il décrit ?"
    )


@needs_fonts
def test_caret_short_circuit() -> None:
    """Sans caret, le titre ne change NI de pixels NI de clé de cache.

    La porte bit-exacte du titre : `caret is None` ne doit ni ajouter de marge
    (donc ni déplacer l'ancre), ni ajouter de composante à la clé qui empêcherait
    deux frames identiques de se partager une entrée.
    """
    bare = _caret_title(0.5)
    bare.content.caret = None
    scene = _scene([bare])
    a, b = render_frame(scene, 0.0), render_frame(scene, 0.7)
    assert a.tobytes() == b.tobytes(), (
        "un titre SANS caret rend deux frames différentes — quelque chose du "
        "chemin du caret s'exécute quand même"
    )
    token = raster_cache._token(bare, WIDTH, HEIGHT, 0.0, 1.0)
    assert token is not None and token[1] is None, (
        f"la clé d'un titre sans caret porte un état de caret : {token[1]!r}"
    )
    print("  frames identiques au bit, composante de caret nulle dans la clé")


CHECKS = (
    test_blend_arithmetic,
    test_blend_catalog,
    test_blend_outside_area,
    test_blend_group,
    test_blend_short_circuit,
    test_keying_curve,
    test_saturated_or_not_key,
    test_despill,
    test_keying_opposite,
    test_neutral_key_rejected,
    test_solid_geometry,
    test_solid_gradient,
    test_solid_circle,
    test_solid_styled,
    test_caret_advance,
    test_caret_unit,
    test_caret_blink,
    test_caret_cache_key,
    test_caret_short_circuit,
)


if __name__ == "__main__":
    for check in CHECKS:
        print(check.__name__)
        check()
    print(f"OK — {len(CHECKS)} contrôles")
