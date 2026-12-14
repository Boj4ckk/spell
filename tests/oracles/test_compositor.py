"""Contrôles du composite — la transformation se vérifie en NOMBRES.

Une transformation est de la géométrie : elle a une vérité mathématique, donc
elle se prouve par des mesures sur les pixels et non à l'œil. Des assertions
pures, sans framework ni fixture, sur le modèle de `text_engine/checks.py` :

    uv run pytest tests/oracles/test_compositor.py -s

Le contrôle qui compte est l'IDENTITÉ : avec un `Transform()` par défaut la
frame doit être identique AU PIXEL à la pose nue d'avant la transformation.
C'est le seul signal qui attrape une erreur d'ordre des opérations, et c'est
lui qui impose de court-circuiter la matrice quand elle ne fait rien.

Le second par ordre d'importance est l'ANCRE, et il se fait sur un calque qui
PORTE une ombre : sans débord d'effet, un pivot calculé sur l'image rastérisée
coïncide avec le pivot calculé sur la boîte, et le contrôle ne prouve rien.
"""

import math

import numpy as np
import skia

from spell.render import text_range
from spell.render.compositor import (
    MAX_GROUP_DEPTH,
    SAMPLING,
    _draw_raster,
    _push_transform,
    blank_surface,
    render_frame,
)
from spell.render.easing import _control_points, _cubic, ease
from spell.render.grouping import group as _group_layer
from spell.render.grouping import rect as _rect
from spell.render.rasterizer import rasterize
from spell.render.resolver import active_layers
from spell.scene import (
    Animation,
    Background,
    Glow,
    Keyframe,
    Layer,
    RangeSelector,
    Scene,
    Shadow,
    SolidFill,
    Style,
    TextAnimator,
    TitleContent,
    Transform,
)
from spell.scene.anim import Easing
from tests.font_guard import needs_fonts

# Scène CARRÉE et généreuse : un calque agrandi 3× puis tourné de 45° doit
# rester entièrement dans le cadre, sinon le rognage fausserait tout barycentre.
SIZE = 1200

# Mi-chemin du noir au blanc. Le composite efface en noir OPAQUE, donc l'alpha
# vaut 255 partout : l'encre se reconnaît à sa luminance, pas à sa couche alpha.
# Au seuil médian, les pixels d'antialiasing se répartissent de part et d'autre
# et ne biaisent ni le compte ni le barycentre.
INK_THRESHOLD = 128

# Le barycentre d'un ensemble suit EXACTEMENT une application affine. Ce qui
# reste après rééchantillonnage est du bruit de bord, sous le dixième de pixel.
CENTROID_TOLERANCE = 0.25  # px

# Géométrie du calque d'essai, en % de la scène — petit et centré, pour que
# l'agrandissement 3× ne touche aucun bord.
X, Y, W, H = 46.0, 48.0, 8.0, 4.0

WHITE = SolidFill(color="#FFFFFF")
INVISIBLE = Style(fill=SolidFill(color="#000000", opacity=0.0))


# ── briques de mesure ───────────────────────────────────────────────────────


def _pixels(image: skia.Image) -> np.ndarray:
    """La frame en entiers signés : la soustraction de deux frames ne doit pas
    repasser par zéro comme le ferait un `uint8`."""
    return image.toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.int16)


def _ink(frame: np.ndarray) -> np.ndarray:
    """Le masque de ce qui est peint — tout ce qui n'est pas le fond noir."""
    return frame[:, :, :3].max(axis=2) >= INK_THRESHOLD


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _centroid(frame: np.ndarray) -> tuple[float, float]:
    """Le barycentre de l'encre, PONDÉRÉ par la luminance, en coordonnées Skia.

    Pondéré et non binaire : le barycentre d'une image pondérée suit
    exactement une application affine, alors que seuiller un dégradé puis
    l'agrandir ne donne pas le même ensemble que l'agrandir puis le seuiller —
    l'écart se chiffrait en pixels sur une ombre floue.

    Le `+ 0,5` convertit l'indice numpy en coordonnée Skia : le pixel `i`
    couvre `[i, i+1[`, son CENTRE est en `i + 0,5`. Sans cette conversion la
    comparaison dérive de `M·(0,5 ; 0,5) − (0,5 ; 0,5)`, soit 1,7 px à
    l'échelle 3 — un faux négatif qui ressemble à une erreur de pivot.
    """
    weights = frame[:, :, :3].max(axis=2).astype(np.float64)
    ys, xs = np.nonzero(weights)
    mass = weights[ys, xs]
    total = mass.sum()
    return float((xs * mass).sum() / total + 0.5), float((ys * mass).sum() / total + 0.5)


def _clear_of_edges(mask: np.ndarray) -> bool:
    """Vrai si l'encre ne touche aucun bord — donc rien n'a été rogné."""
    return not (
        mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    )


def _scene(layers: list[Layer]) -> Scene:
    return Scene(width=SIZE, height=SIZE, fps=30.0, duration=1.0, layers=layers)


def _frame(layers: list[Layer]) -> np.ndarray:
    return _pixels(render_frame(_scene(layers), 0.0))


def _frame_at(layers: list[Layer], t: float) -> np.ndarray:
    """Comme `_frame`, mais à un instant CHOISI — c'est là que l'animation se lit.

    `_frame` rend toujours t = 0 : suffisant pour la géométrie figée, aveugle à
    une interpolation, qu'il faut donc échantillonner dans le temps.
    """
    return _pixels(render_frame(_scene(layers), t))


# ── calques d'essai ─────────────────────────────────────────────────────────


def _box_layer(x=X, y=Y, w=W, h=H, z=0, shadows=(), glows=(), end=1.0, **kw) -> Layer:
    """Un rectangle blanc franc — la forme la plus mesurable qui soit.

    Le texte est vide et son remplissage transparent : seule la boîte de fond
    est peinte, donc les bords sont nets et les mesures de surface, de
    barycentre et de boîte englobante n'ont pas à composer avec l'encre
    irrégulière d'une police.

    `end` sert aux contrôles d'animation : ils échantillonnent au-delà de 1,0 s,
    et un calque inactif (`t >= end`) rendrait une frame vide.
    """
    return Layer(
        id=f"b{z}", kind="title", z=z, start=0.0, end=end,
        x=x, y=y, width=w, height=h,
        content=TitleContent(
            text="", font_id="anton", font_size=1.0, style=INVISIBLE,
            background=Background(
                style=Style(fill=WHITE, shadows=list(shadows), glows=list(glows)),
                radius=0.0,
            ),
        ),
        **kw,
    )


def _shadowed(**kw) -> Layer:
    """Le même rectangle, mais PORTÉ par une ombre qui déborde de sa boîte.

    Indispensable au contrôle de l'ancre : c'est le débord qui sépare l'image
    rastérisée de la boîte du calque. Sans lui les deux pivots possibles
    coïncident et l'erreur reste invisible.
    """
    return _box_layer(
        shadows=[Shadow(dx=1.0, dy=1.0, blur=0.8, fill=SolidFill(color="#FF0000"))],
        **kw,
    )


def _pivot(transform: Transform, x=X, y=Y, w=W, h=H) -> tuple[float, float]:
    """L'ancre en pixels de la frame, calculée sur la BOÎTE du calque.

    Recalculée ici à la main, indépendamment du composite : c'est la référence
    que le contrôle oppose à ce que les pixels racontent.
    """
    return (
        x / 100 * SIZE + transform.anchor_x * round(w / 100 * SIZE),
        y / 100 * SIZE + transform.anchor_y * round(h / 100 * SIZE),
    )


def _expected_point(
    transform: Transform, pivot: tuple[float, float], point: tuple[float, float]
) -> tuple[float, float]:
    """Où un point part sous la transformation — en numpy, jamais via Skia.

    L'ordre suit celui qu'empile le composite, lu à l'endroit : on met à
    l'échelle autour du pivot, on tourne, puis on déplace. Un `rotate` positif
    de Skia tourne dans le sens des aiguilles, et l'axe y descend : la matrice
    est donc la rotation directe du plan écran.
    """
    rad = math.radians(transform.rotation)
    sx = (point[0] - pivot[0]) * transform.scale_x
    sy = (point[1] - pivot[1]) * transform.scale_y
    return (
        pivot[0] + sx * math.cos(rad) - sy * math.sin(rad) + transform.dx,
        pivot[1] + sx * math.sin(rad) + sy * math.cos(rad) + transform.dy,
    )


# ── 1. l'identité est pixel-exacte ──────────────────────────────────────────


def _untransformed(scene: Scene, t: float = 0.0) -> np.ndarray:
    """La pose d'AVANT la transformation : effacer, puis chaque image à sa place.

    L'arithmétique de la pose est reconstruite ici exprès : la référence d'un
    contrôle d'égalité au pixel ne peut pas être produite par le code qu'elle
    juge. Seul le fond est partagé, parce qu'il n'est pas ce qu'on juge.
    """
    surface = blank_surface(scene)
    canvas = surface.getCanvas()
    for layer in active_layers(t, scene.layers):
        raster = rasterize(layer, scene.width, scene.height, t)
        canvas.drawImage(
            raster.image,
            layer.x / 100 * scene.width - raster.anchor_x,
            layer.y / 100 * scene.height - raster.anchor_y,
        )
    return _pixels(surface.makeImageSnapshot())


@needs_fonts
def test_identity() -> None:
    """`Transform()` par défaut → frame STRICTEMENT identique à la pose nue."""
    layers = [_shadowed(z=0), _box_layer(x=20.0, y=20.0, w=30.0, h=12.0, z=1)]
    scene = _scene(layers)
    untransformed, transformed = _untransformed(scene), _pixels(render_frame(scene, 0.0))
    diff = int(np.abs(transformed - untransformed).max())
    different = int((transformed != untransformed).any(axis=2).sum())
    print(
        f"  identité : écart max {diff}, {different} pixels différents "
        f"sur {transformed.shape[0] * transformed.shape[1]}"
    )
    assert (transformed == untransformed).all(), (
        f"l'identité n'est pas court-circuitée : écart max {diff}"
    )


# ── 2. l'invariance du point d'ancrage ──────────────────────────────────────


@needs_fonts
def test_anchor() -> None:
    """Le contenu posé à l'ancre ne bouge pas, quelles que soient échelle et rotation.

    Mesuré sur le BARYCENTRE de l'encre, qui suit exactement une application
    affine : pivot juste ⇒ barycentre observé = barycentre attendu. Le calque
    porte une ombre, donc son image déborde de sa boîte ; un pivot pris sur
    l'image serait décalé du débord et l'écart exploserait à l'échelle 3.
    """
    overflow = rasterize(_shadowed(), SIZE, SIZE).anchor_x
    assert overflow > 0, "sans débord d'effet, ce contrôle ne prouverait rien"
    print(f"  débord de l'ombre : {overflow} px — image ≠ boîte, le pivot est en jeu")

    rest_frame = _frame([_shadowed()])
    rest = _centroid(rest_frame)
    assert _clear_of_edges(_ink(rest_frame)), "le calque au repos touche un bord"

    for anchor_x, anchor_y in ((0.5, 0.5), (0.0, 0.0), (1.0, 0.25)):
        transform = Transform(
            anchor_x=anchor_x, anchor_y=anchor_y,
            scale_x=3.0, scale_y=3.0, rotation=45.0,
        )
        frame = _frame([_shadowed(transform=transform)])
        assert _clear_of_edges(_ink(frame)), f"ancre ({anchor_x}, {anchor_y}) : encre rognée"
        pivot = _pivot(transform)
        expected = _expected_point(transform, pivot, rest)
        seen = _centroid(frame)
        diff = math.hypot(seen[0] - expected[0], seen[1] - expected[1])
        print(
            f"  ancre ({anchor_x}, {anchor_y})  pivot ({pivot[0]:.1f}, {pivot[1]:.1f})"
            f"  attendu ({expected[0]:.2f}, {expected[1]:.2f})"
            f"  vu ({seen[0]:.2f}, {seen[1]:.2f})  écart {diff:.3f} px"
        )
        assert diff < CENTROID_TOLERANCE, (
            f"ancre ({anchor_x}, {anchor_y}) : écart de {diff:.3f} px — "
            "pivot calculé sur l'image au lieu de la boîte ?"
        )


# ── 3. les invariants de composition ────────────────────────────────────────


@needs_fonts
def test_round_trip() -> None:
    """+30° puis −30° redonne l'identité, à la tolérance du rééchantillonnage.

    Le retour se fait au même pivot et avec le même échantillonnage : ce qui
    reste est l'erreur du rééchantillonneur, pas une erreur de géométrie.
    """
    rest = _frame([_box_layer()])
    transform = Transform(rotation=30.0)
    rotated = render_frame(_scene([_box_layer(transform=transform)]), 0.0)

    surface = skia.Surface(SIZE, SIZE)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorBLACK)
    canvas.rotate(-transform.rotation, *_pivot(transform))
    canvas.drawImage(rotated, 0, 0, SAMPLING)
    returned = _pixels(surface.makeImageSnapshot())

    diff = np.abs(returned - rest)
    touched_count = int((diff.max(axis=2) > 0).sum())
    print(
        f"  aller-retour ±30° : écart max {int(diff.max())} niveaux, "
        f"moyen {diff.mean():.4f}, {touched_count} pixels touchés"
    )
    # Tolérance annoncée : l'écart MOYEN, seule mesure que le bruit de bord ne
    # domine pas. Un défaut de géométrie d'un pixel déplacerait tout un bord et
    # ferait exploser cette moyenne bien au-delà.
    assert diff.mean() < 1.0, f"écart moyen {diff.mean():.4f} — géométrie fausse ?"


@needs_fonts
def test_rotation_preserved() -> None:
    """Une rotation pure conserve la surface peinte, à l'antialiasing près."""
    large_box = dict(x=40.0, y=45.0, w=20.0, h=10.0)
    rest = int(_ink(_frame([_box_layer(**large_box)])).sum())
    for angle in (15.0, 30.0, 45.0, 90.0):
        mask = _ink(_frame([_box_layer(transform=Transform(rotation=angle), **large_box)]))
        seen = int(mask.sum())
        diff = (seen - rest) / rest
        print(f"  rotation {angle:5.1f}°  {seen} px opaques contre {rest}  {diff:+.4%}")
        assert abs(diff) < 0.01, f"rotation {angle}° : surface à {diff:+.4%}"


@needs_fonts
def test_translation() -> None:
    """`dx` déplace le barycentre de l'encre d'exactement `dx`."""
    rest = _centroid(_frame([_box_layer()]))
    transform = Transform(dx=100.0, dy=-60.0)
    seen = _centroid(_frame([_box_layer(transform=transform)]))
    diff_x, diff_y = seen[0] - rest[0], seen[1] - rest[1]
    print(
        f"  dx=+100 dy=-60  barycentre {rest[0]:.3f},{rest[1]:.3f} → "
        f"{seen[0]:.3f},{seen[1]:.3f}  déplacement {diff_x:+.4f},{diff_y:+.4f}"
    )
    assert abs(diff_x - transform.dx) < CENTROID_TOLERANCE, f"dx rendu {diff_x:+.4f}"
    assert abs(diff_y - transform.dy) < CENTROID_TOLERANCE, f"dy rendu {diff_y:+.4f}"


@needs_fonts
def test_scale() -> None:
    """`scale_x=2` double la largeur de la boîte englobante opaque."""
    x0, y0, x1, y1 = _bbox(_ink(_frame([_box_layer()])))
    width, height = x1 - x0 + 1, y1 - y0 + 1
    for factor in (2.0, 3.0):
        mask = _ink(_frame([_box_layer(transform=Transform(scale_x=factor))]))
        a0, b0, a1, b1 = _bbox(mask)
        visible_width, visible_height = a1 - a0 + 1, b1 - b0 + 1
        print(
            f"  scale_x={factor}  largeur {width} → {visible_width} "
            f"(attendu {width * factor:.0f})  hauteur {height} → {visible_height}"
        )
        assert abs(visible_width - width * factor) <= 2, f"largeur {visible_width}"
        assert abs(visible_height - height) <= 2, f"la hauteur a bougé : {visible_height}"


# ── 4. l'isolation des calques ──────────────────────────────────────────────


@needs_fonts
def test_isolation() -> None:
    """Deux calques, UN SEUL tourné : le second ne bouge pas d'un pixel.

    C'est le piège du `save`/`restore` : la matrice est un état du canvas, pas
    un argument du dessin. Sans restauration, le second calque hériterait de la
    rotation du premier — en silence.
    """
    top_box = dict(x=30.0, y=10.0, w=40.0, h=10.0, z=0)
    bottom_box = dict(x=30.0, y=70.0, w=40.0, h=10.0, z=1)
    control = _frame([_box_layer(**bottom_box)])
    mixed = _frame([_box_layer(transform=Transform(rotation=40.0), **top_box), _box_layer(**bottom_box)])

    # La fenêtre du second calque, élargie — la rotation du premier n'y arrive
    # pas (son demi-diagonale le laisse au-dessus de y = 500).
    window_slice = slice(820, 980)
    identical = (mixed[window_slice] == control[window_slice]).all()
    different = int((mixed[window_slice] != control[window_slice]).any(axis=2).sum())
    moved = int((mixed[:500] != _frame([_box_layer(**top_box), _box_layer(**bottom_box)])[:500])
                .any(axis=2).sum())
    print(
        f"  calque non tourné : {different} pixels différents sur la fenêtre "
        f"[820:980] ; calque tourné : {moved} pixels déplacés (contrôle non vide)"
    )
    assert moved > 0, "le premier calque n'a pas tourné, le contrôle serait vide"
    assert identical, f"{different} pixels ont fui du `restore`"


# ── 5. l'opacité ────────────────────────────────────────────────────────────


@needs_fonts
def test_opacity() -> None:
    """`opacity=0.5` → moitié de la valeur ; `opacity=0` → calque absent."""
    full = _frame([_box_layer()])
    half = _frame([_box_layer(transform=Transform(opacity=0.5))])
    core = full[:, :, 0] == 255
    values = np.unique(half[:, :, 0][core])
    print(f"  opacity=0.5 sur du blanc opaque → valeurs {list(values)} (attendu ~127)")
    assert len(values) == 1 and abs(int(values[0]) - 127) <= 1, f"{list(values)}"

    neighbor = _box_layer(x=10.0, y=10.0, w=20.0, h=8.0, z=5)
    alone = _frame([neighbor])
    with_invisible = _frame([neighbor, _box_layer(transform=Transform(opacity=0.0))])
    different = int((with_invisible != alone).any(axis=2).sum())
    print(f"  opacity=0 → {different} pixels différents de la scène sans le calque")
    assert (with_invisible == alone).all(), f"{different} pixels peints par un calque invisible"


# ── 6. le crochet d'échelle ─────────────────────────────────────────────────


def _compose_raster(raster, transform: Transform | None = None) -> np.ndarray:
    """Compose UN raster comme le fait `render_frame`, transformation comprise.

    Le crochet `scale` n'est pas encore utilisé par `render_frame` — tous ses
    appels gardent `scale=1`. On passe donc par les mêmes primitives que lui
    pour juger qu'il est bien HONORÉ.
    """
    surface = skia.Surface(SIZE, SIZE)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorBLACK)
    pos_x, pos_y = X / 100 * SIZE, Y / 100 * SIZE
    if transform is not None:
        _push_transform(
            canvas, transform, pos_x, pos_y,
            round(W / 100 * SIZE), round(H / 100 * SIZE),
        )
    _draw_raster(canvas, raster, pos_x, pos_y, None)
    return _pixels(surface.makeImageSnapshot())


def _sharpness(frame: np.ndarray) -> float:
    """Le gradient moyen des bords — plus il est haut, plus le bord est franc."""
    gy, gx = np.gradient(frame[:, :, 0].astype(np.float64))
    edge = np.hypot(gx, gy)
    return float(edge[edge > 1].mean())


@needs_fonts
def test_scale_hook() -> None:
    """`rasterize(scale=n)` composé donne la MÊME géométrie ; seule la netteté change."""
    layer = _shadowed()
    reference = None
    for scale in (1.0, 2.0, 3.0):
        raster = rasterize(layer, SIZE, SIZE, 0.0, scale)
        bbox = _bbox(_ink(_compose_raster(raster)))
        if reference is None:
            reference = bbox
        diff = max(abs(a - b) for a, b in zip(bbox, reference))
        print(
            f"  scale={scale}  image {raster.image.width()}×{raster.image.height()}"
            f"  débord {raster.anchor_x}  boîte opaque {bbox}  écart {diff} px"
        )
        assert diff <= 1, f"scale={scale} : la géométrie à l'écran a bougé de {diff} px"

    # Le pourquoi du crochet : un titre agrandi 3× est NET s'il a été rastérisé
    # dense, flou s'il a été étiré. Les deux poses ont la même géométrie.
    title = Layer(
        id="sharp", kind="title", z=0, start=0.0, end=1.0,
        x=X, y=Y, width=40.0, height=8.0,
        content=TitleContent(text="NETTETE", font_id="anton", font_size=4.0,
                             style=Style(fill=WHITE)),
    )
    zoom = Transform(scale_x=3.0, scale_y=3.0)
    stretched = _sharpness(_compose_raster(rasterize(title, SIZE, SIZE, 0.0, 1.0), zoom))
    dense = _sharpness(_compose_raster(rasterize(title, SIZE, SIZE, 0.0, 3.0), zoom))
    print(f"  zoom 3× d'un titre : gradient de bord {stretched:.2f} étiré, {dense:.2f} dense")
    assert dense > stretched, "rastériser dense ne gagne rien, le crochet serait inutile"


# ── 7. l'animation par keyframes ─────────────────────────────────────────────
#
# Ces contrôles se font sur les PIXELS, pas sur la valeur que rend
# `animation.transform_at` : vérifier que l'interpolation vaut 50,0 ne prouve pas
# que le composite s'en sert. Chaque grandeur est celle qui bouge avec la
# propriété animée — barycentre pour un déplacement, valeur moyenne de l'encre
# pour l'opacité, largeur de la boîte englobante pour l'échelle.


def _centroid_x(frame: np.ndarray) -> float:
    return _centroid(frame)[0]


def _mean_ink(frame: np.ndarray) -> float:
    """La valeur moyenne de l'encre — proportionnelle à l'opacité du calque.

    Le support se prend sur ce qui est peint (`> 0`), pas au seuil d'encre : à
    demi-opacité les pixels tombent SOUS le seuil binaire, et un support figé au
    seuil ne mesurerait plus la même chose que ce qu'on anime.
    """
    footprint = frame[:, :, :3].max(axis=2) > 0
    return float(frame[:, :, 0][footprint].mean())


def _ink_width(frame: np.ndarray) -> float:
    """La largeur de la boîte englobante opaque — ce que `scale_x` étire."""
    x0, _, x1, _ = _bbox(_ink(frame))
    return float(x1 - x0 + 1)


def _add_shift(reference: float, value: float) -> float:
    """Projette un `dx`/`dy` sur la mesure : un déplacement S'AJOUTE à la référence."""
    return reference + value


def _scale_by(reference: float, value: float) -> float:
    """Projette une échelle ou une opacité : elle MULTIPLIE la valeur de repos."""
    return reference * value


def _check_tracking(
    prop: str,
    keyframes: list[Keyframe],
    samples: list[tuple[float, float]],
    measure,
    combine,
    tol: float,
) -> None:
    """Confronte une mesure PIXEL à la valeur que l'interpolation doit produire.

    `keyframes` = les keyframes données au modèle ; `samples` = les instants où
    l'on mesure, chacun avec la valeur que le `Transform` doit y porter. `combine`
    projette cette valeur sur la grandeur mesurée. La référence est mesurée sur le
    MÊME calque SANS animation : elle ne dépend donc d'aucun échantillon, et une
    erreur d'interpolation hors plage ne peut pas la contaminer.
    """
    rest = measure(_frame_at([_box_layer(end=2.0)], 0.0))
    layer = _box_layer(end=2.0, animation=Animation(tracks={prop: list(keyframes)}))
    for instant, value in samples:
        seen = measure(_frame_at([layer], instant))
        diff = seen - combine(rest, value)
        print(
            f"  {prop} t={instant}  valeur {value}  vu {seen:.4f}"
            f"  écart {diff:+.4f}"
        )
        assert abs(diff) <= tol, f"{prop} à t={instant} : écart {diff:+.4f} > {tol}"


@needs_fonts
def test_animation_displacement() -> None:
    """`dx` animé 0 → 100 px : le barycentre suit la droite au sous-pixel.

    Les keyframes sont données DANS LE DÉSORDRE à dessein : c'est le tri de
    `_value_at` qui les remet en ordre, et un tri oublié se voit ici. Les instants
    hors de la plage (avant la première keyframe à t = 0,5, après la dernière à
    t = 1,0) vérifient qu'on MAINTIENT au lieu d'extrapoler : une extrapolation
    ferait valoir −100 puis 200 au lieu de 0 puis 100.
    """
    _check_tracking(
        'dx',
        keyframes=[Keyframe(time=1.0, value=100.0), Keyframe(time=0.5, value=0.0)],
        samples=[(0.0, 0.0), (0.75, 50.0), (1.0, 100.0), (1.5, 100.0)],
        measure=_centroid_x,
        combine=_add_shift,
        tol=0.05,
    )


@needs_fonts
def test_animation_scale() -> None:
    """`scale_x` animée 1 → 2 : la largeur de la boîte englobante double."""
    _check_tracking(
        'scale_x',
        keyframes=[Keyframe(time=0.0, value=1.0), Keyframe(time=1.0, value=2.0)],
        samples=[(0.0, 1.0), (0.5, 1.5), (1.0, 2.0)],
        measure=_ink_width,
        combine=_scale_by,
        tol=2.0,
    )


@needs_fonts
def test_animation_opacity() -> None:
    """`opacity` animée 1 → 0,5 : la valeur moyenne de l'encre suit la droite.

    L'opacité ne passe pas par la matrice mais par le pinceau : ce contrôle
    prouve donc que le `Transform` interpolé alimente bien le pinceau et pas
    seulement la géométrie.
    """
    _check_tracking(
        'opacity',
        keyframes=[Keyframe(time=0.0, value=1.0), Keyframe(time=1.0, value=0.5)],
        samples=[(0.0, 1.0), (0.5, 0.75), (1.0, 0.5)],
        measure=_mean_ink,
        combine=_scale_by,
        tol=1.0,
    )


@needs_fonts
def test_animation_easing_left() -> None:
    """L'easing d'un segment se lit sur la keyframe de GAUCHE, jamais sur la droite.

    Trois keyframes, le segment du MILIEU en `hold` : sa valeur doit y rester à
    100 jusqu'à t = 1,0. Si l'easing était lu sur la keyframe d'ARRIVÉE (linéaire),
    elle vaudrait 150 — un écart que deux keyframes ne peuvent pas révéler, d'où
    le troisième point.
    """
    _check_tracking(
        'dx',
        keyframes=[
            Keyframe(time=0.0, value=0.0),
            Keyframe(time=0.5, value=100.0, easing='hold'),
            Keyframe(time=1.0, value=200.0),
        ],
        samples=[(0.0, 0.0), (0.25, 50.0), (0.75, 100.0), (1.0, 200.0)],
        measure=_centroid_x,
        combine=_add_shift,
        tol=0.05,
    )


# ── 8. l'assouplissement par courbes de Bézier ──────────────────────────────
#
# L'easing est de la GÉOMÉTRIE de courbe : il se prouve par des égalités
# exactes, pas à l'œil. Ces contrôles tiennent donc les nombres serrés (1e-6) et
# portent sur `easing.ease`, la seule fonction qui RÉSOUT la courbe — les
# vérifier sur `transform_at` ne ferait que mesurer une interpolation linéaire
# déguisée.

# Cent un instants réguliers de [0, 1] : assez fins pour qu'un défaut de forme se
# voie, avec les deux bornes exactes aux extrémités.
_INSTANTS = [i / 100 for i in range(101)]

# Les courbes nommées, le quadruplet explicite de `linear`, et une courbe à
# dépassement. `hold` est absent à dessein : un palier n'est pas une courbe.
_CURVES = (
    'linear', 'ease', 'ease-in', 'ease-out', 'ease-in-out',
    (0.0, 0.0, 1.0, 1.0),
    (0.68, -0.55, 0.27, 1.55),
)

# Le seuil des égalités EXACTES que la Bézier impose. La résolution vise 1e-9 ;
# 1e-6 laisse de la marge tout en restant mille fois plus serré qu'un « à peu
# près » — c'est lui qui tombe quand la tolérance du solveur se relâche.
_EXACT_TOLERANCE = 1e-6


def _reference(easing, x: float) -> float:
    """Oracle INDÉPENDANT : dichotomie pure sur `x(s)`, sans Newton ni bracket.

    Réimplémenter la résolution à la main, et non rappeler `ease`, est ce qui
    rend la comparaison probante — deux appels au même solveur ne prouveraient
    rien. La dichotomie est lente mais sûre : elle ne demande pas de dérivée,
    donc elle passe là où Newton recule, et 60 tours donnent 2⁻⁶⁰ ≈ 1e-18.
    """
    x1, y1, x2, y2 = _control_points(easing)
    low, high = 0.0, 1.0
    for _ in range(60):
        mid = (low + high) / 2
        if _cubic(x1, x2, mid) < x:
            low = mid
        else:
            high = mid
    return _cubic(y1, y2, (low + high) / 2)


def test_easing_linear_equal() -> None:
    """`cubic-bezier(0, 0, 1, 1)` EST `linear` : égalité sur tout l'intervalle.

    Le nom et le quadruplet traversent le même résolveur, donc l'égalité est au
    bit près — la forme la plus forte de « `linear` ne change pas ».
    """
    diff = max(
        abs(ease('linear', x) - ease((0.0, 0.0, 1.0, 1.0), x)) for x in _INSTANTS
    )
    print(f"  linear ≡ cubic-bezier(0, 0, 1, 1) : écart max {diff:.2e} sur 101 instants")
    assert diff <= _EXACT_TOLERANCE, f"écart {diff:.2e}"


def test_easing_bounds() -> None:
    """`y(0) = 0` et `y(1) = 1` EXACTEMENT, pour toutes les courbes.

    Les extrémités sont rendues sans solveur : c'est ce qui les rend exactes, et
    non « à 1e-9 près ». Un dépassement (`y1 < 0` ou `y2 > 1`) ne change rien aux
    bornes : la courbe part de 0 et arrive à 1, elle déborde seulement entre.
    """
    for curve in _CURVES:
        assert ease(curve, 0.0) == 0.0, f"{curve} : y(0) = {ease(curve, 0.0)}"
        assert ease(curve, 1.0) == 1.0, f"{curve} : y(1) = {ease(curve, 1.0)}"
    print(f"  bornes exactes : y(0)=0 et y(1)=1 sur {len(_CURVES)} courbes")


def test_easing_midway() -> None:
    """`ease-in-out` vaut exactement 0,5 à mi-chemin, par symétrie de la courbe.

    Ses points de contrôle sont symétriques autour de (0.5, 0.5) — `x2 = 1 - x1`
    et `y2 = 1 - y1` — donc le paramètre `s = 0.5` donne `x = y = 0.5`, et c'est
    l'unique `s` (la courbe est monotone). Ce contrôle oppose une valeur ABSOLUE
    au solveur, là où `linear` ne le peut pas : les deux coïncident pour lui.
    """
    seen = ease('ease-in-out', 0.5)
    print(f"  ease-in-out à mi-chemin : {seen!r} (attendu 0.5)")
    assert abs(seen - 0.5) <= _EXACT_TOLERANCE, f"ease-in-out(0.5) = {seen!r}"


def test_easing_direction() -> None:
    """`ease-in` démarre plus lentement que `linear`, `ease-out` plus vite.

    Sur l'intervalle OUVERT : aux bornes les deux valent exactement 0 et 1. Un
    démarrage lent se lit `y(x) < x`, un démarrage rapide `y(x) > x`. Le contrôle
    va plus loin à 10 % du temps : `ease-in` y a couvert moins de 5 % du parcours
    — sa pente INITIALE est nulle, alors qu'une inversion des points de contrôle
    la ramène à 1 et le fait décoller comme `linear`. C'est ce second seuil qui
    attrape l'inversion, là où la seule inégalité stricte la laisserait passer.
    """
    for x in _INSTANTS[1:-1]:
        assert ease('ease-in', x) < x, f"ease-in({x}) = {ease('ease-in', x)} ≥ {x}"
        assert ease('ease-out', x) > x, f"ease-out({x}) = {ease('ease-out', x)} ≤ {x}"
    ease_start = ease('ease-in', 0.1)
    print(f"  ease-in à 10 % du temps : {ease_start:.4f} (< 0.05, pente initiale nulle)")
    assert ease_start < 0.05, f"ease-in ne démarre pas plat : {ease_start:.4f}"
    assert ease('ease-out', 0.1) > 0.05, "ease-out ne démarre pas vite"


def test_easing_overshoot() -> None:
    """Une courbe à `y1 < 0` ou `y2 > 1` DOIT sortir du carré [0, 1].

    C'est la raison d'être de la liberté laissée à `y` : les effets « back » et
    « bounce » ne sont que ce dépassement. Si le code bornait `y`, ce contrôle
    tomberait — et c'est le but.
    """
    curve = (0.68, -0.55, 0.27, 1.55)
    values = [ease(curve, x) for x in _INSTANTS]
    highest, lowest = max(values), min(values)
    print(f"  dépassement : max {highest:.4f} (> 1), min {lowest:.4f} (< 0)")
    assert highest > 1.0 and lowest < 0.0, f"pas de dépassement : max {highest}, min {lowest}"


def test_easing_monotonicity() -> None:
    """Pour `x1, x2 ∈ [0, 1]`, `x(s)` ne recule jamais — le `s` résolu est unique.

    On l'échantillonne finement sur `s` : aucune inversion signifie que la
    dichotomie du solveur ne peut pas choisir le mauvais intervalle. La preuve est
    écrite dans `_control_points` ; ceci la MESURE.
    """
    s_values = [i / 2000 for i in range(2001)]
    for curve in _CURVES:
        x1, _, x2, _ = _control_points(curve)
        series = [_cubic(x1, x2, s) for s in s_values]
        backsteps = sum(1 for a, b in zip(series, series[1:]) if b < a - 1e-12)
        assert backsteps == 0, f"{curve} : x(s) recule {backsteps} fois"
    print(f"  monotonie de x(s) : aucun recul sur {len(_CURVES)} courbes × 2000 pas")


def test_easing_resolution() -> None:
    """`ease` s'accorde avec une dichotomie indépendante sur tout l'intervalle.

    C'est le contrôle qui attrape l'erreur paramétrique du §2.2 PARTOUT où elle
    dévie, y compris au quart : passer la fraction de temps comme paramètre donne
    `y(x)` au lieu de `y(s(x))`, deux fonctions qui ne coïncident qu'aux points
    fixes et, par symétrie, à mi-chemin.
    """
    worst = 0.0
    for curve in _CURVES:
        for x in _INSTANTS:
            worst = max(worst, abs(ease(curve, x) - _reference(curve, x)))
    print(f"  résolution contre dichotomie : écart max {worst:.2e} sur {len(_CURVES)} courbes")
    assert worst <= _EXACT_TOLERANCE, f"résolution fausse : écart {worst:.2e}"


@needs_fonts
def test_animation_easing() -> None:
    """`ease-in-out` déplace l'encre : 50 px PILE à mi-chemin, en retard au quart.

    La symétrie de la courbe force le demi-parcours à la moitié du temps, donc le
    barycentre doit avoir bougé de 50 px exactement — même si la vitesse, elle,
    varie. Au quart, la courbe n'a couvert que ~13 % : l'encre est nettement
    derrière les 25 px du linéaire. Ces deux nombres sont mesurés sur les PIXELS,
    pas sur la valeur interpolée — une fonction juste non branchée ne les donne
    pas.
    """
    keyframes = [
        Keyframe(time=0.0, value=0.0, easing='ease-in-out'),
        Keyframe(time=1.0, value=100.0),
    ]
    rest = _centroid_x(_frame_at([_box_layer(end=2.0)], 0.0))
    layer = _box_layer(end=2.0, animation=Animation(tracks={'dx': keyframes}))
    middle = _centroid_x(_frame_at([layer], 0.5)) - rest
    quarter = _centroid_x(_frame_at([layer], 0.25)) - rest
    print(
        f"  ease-in-out : mi-chemin {middle:.4f} px (attendu 50)"
        f"  quart {quarter:.4f} px (linéaire 25)"
    )
    assert abs(middle - 50.0) <= CENTROID_TOLERANCE, f"mi-chemin {middle:.4f} px"
    assert quarter < 25.0 - CENTROID_TOLERANCE, f"le quart n'est pas en retard : {quarter:.4f} px"


BACKDROP_FONT = 5.0  # en % de la scène → 60 px, valeur ronde qui rend l'attendu entier
# Un calque large et haut : un texte court y laisse un écart franc avec la
# boîte, et trois lignes y tiennent sans se chevaucher verticalement.
BACKDROP = dict(x=20.0, y=22.0, width=60.0, height=40.0)


def _background_title(
    text: str,
    mode: str,
    *,
    pad_x: float = 0.0,
    pad_y: float = 0.0,
    radius: float = 0.0,
    font_size: float = BACKDROP_FONT,
) -> Layer:
    """Un titre dont SEUL le fond est peint — l'encre du texte reste transparente.

    Le remplissage invisible n'est pas un oubli : la mise en page a toujours un
    texte à mesurer, mais aucun pixel de glyphe ne vient brouiller la boîte
    englobante — celle-ci est donc celle du fond, et rien d'autre.
    """
    return Layer(
        id="backdrop", kind="title", z=0, start=0.0, end=1.0, **BACKDROP,
        content=TitleContent(
            text=text, font_id="anton", font_size=font_size, style=INVISIBLE,
            background=Background(
                style=Style(fill=WHITE), radius=radius,
                pad_x=pad_x, pad_y=pad_y, mode=mode,
            ),
        ),
    )


def _background_mask(text: str, mode: str, **kw) -> np.ndarray:
    return _ink(_frame([_background_title(text, mode, **kw)]))


def _extent(bbox: tuple[int, int, int, int], axis: str) -> int:
    """Largeur ou hauteur d'une boîte englobante, bords INCLUS."""
    return bbox[2] - bbox[0] + 1 if axis == "x" else bbox[3] - bbox[1] + 1


def _bands(mask: np.ndarray) -> list[tuple[int, int]]:
    """Les plages de lignes consécutives qui portent de l'encre — une par forme.

    En `line` chaque ligne de texte a sa forme isolée : elle donne une bande. En
    `block` le fond est un seul rectangle continu, donc une seule bande. C'est
    exactement la signature qui distingue les deux modes au pixel, là où leurs
    boîtes englobantes globales pourraient se ressembler.
    """
    bands, band_start = [], None
    for i, on in enumerate(mask.any(axis=1)):
        if on and band_start is None:
            band_start = i
        elif not on and band_start is not None:
            bands.append((band_start, i - 1))
            band_start = None
    if band_start is not None:
        bands.append((band_start, len(mask) - 1))
    return bands


def _band_widths(mask: np.ndarray) -> list[int]:
    """La largeur de chaque forme, mesurée bande par bande."""
    widths = []
    for top, bottom in _bands(mask):
        xs = np.nonzero(mask[top : bottom + 1].any(axis=0))[0]
        widths.append(int(xs.max() - xs.min() + 1))
    return widths


@needs_fonts
def test_background_narrow_block() -> None:
    """`block` épouse le texte là où `box` garde la boîte : l'écart est FRANC.

    Un écart d'un cheveu ne prouverait rien — il pourrait venir d'un arrondi.
    Exiger d'une taille de police d'écart, sur un texte court dans une boîte
    large, attrape un `block` qui aurait en fait retracé la boîte entière.
    """
    box_width = _extent(_bbox(_background_mask("TAG", "box")), "x")
    block_width = _extent(_bbox(_background_mask("TAG", "block")), "x")
    font_px = BACKDROP_FONT / 100 * SIZE
    print(
        f"  texte court : box {box_width} px, block {block_width} px, "
        f"écart {box_width - block_width} (seuil {font_px:.0f})"
    )
    assert box_width - block_width >= font_px, (
        "block n'est pas franchement plus étroit que box "
        f"({block_width} contre {box_width})"
    )


@needs_fonts
def test_background_padding() -> None:
    """Le padding se mesure sur les deux axes : écart EXACT de `2 × pad × font_px`.

    Un padding appliqué d'un seul côté donnerait `pad × font_px` ; compté en
    pixels au lieu d'em il ne suivrait plus la police. Les deux pèchent contre
    l'égalité arithmétique exigée ici, à un pixel d'antialiasing près.
    """
    font_px = BACKDROP_FONT / 100 * SIZE
    for axis, pad_key, pad in (("x", "pad_x", 0.5), ("y", "pad_y", 0.25)):
        narrow_width = _extent(_bbox(_background_mask("AB", "block")), axis)
        padded_width = _extent(_bbox(_background_mask("AB", "block", **{pad_key: pad})), axis)
        expected = 2 * pad * font_px
        diff = padded_width - narrow_width
        print(
            f"  {pad_key}={pad} : {axis} {narrow_width} → {padded_width} px, écart {diff} "
            f"(attendu {expected:.0f})"
        )
        assert abs(diff - expected) <= 1, (
            f"{pad_key} : écart {diff} px, attendu {expected:.0f} "
            "(padding absent, unilatéral, ou compté en pixels ?)"
        )


@needs_fonts
def test_background_lines() -> None:
    """`line` trace une forme PAR LIGNE : trois largeurs distinctes, pas un bloc.

    La preuve est double : `line` découpe en trois bandes de largeurs croissantes
    (trois formes qui épousent chacune leur ligne), là où `block` n'en donne
    qu'UNE, de la largeur commune du bloc. Un `line` qui aurait tracé la boîte
    englobante se replierait exactement sur la signature de `block`.
    """
    sample_text = "A\nWWWWWW\nMMMMMMMMMMMM"
    widths = _band_widths(_background_mask(sample_text, "line", pad_x=0.2))
    print(f"  line : {len(widths)} forme(s), largeurs {widths}")
    assert len(widths) == 3, f"line a tracé {len(widths)} forme(s), pas 3"
    assert widths[0] < widths[1] < widths[2], (
        f"les trois lignes ne sont pas de largeurs croissantes : {widths}"
    )

    block_widths = _band_widths(_background_mask(sample_text, "block", pad_x=0.2))
    print(f"  block : {len(block_widths)} forme(s), largeurs {block_widths}")
    assert len(block_widths) == 1 and len(set(block_widths)) == 1, (
        f"block devrait n'avoir qu'une largeur pour tout le bloc : {block_widths}"
    )


@needs_fonts
def test_background_empty_line() -> None:
    """Une ligne vide au milieu ne reçoit AUCUNE forme : ni pleine, ni de largeur nulle.

    La ligne vide n'a pas d'encre : lui rendre la boîte du calque trahirait le
    mode, et une forme de largeur nulle peindrait une barre parasite. On exige
    donc deux formes pour ``A\\n\\nB``, pas trois.
    """
    widths = _band_widths(_background_mask("A\n\nB", "line", pad_x=0.2))
    print(f"  'A\\n\\nB' en line : {len(widths)} forme(s), largeurs {widths}")
    assert len(widths) == 2, f"la ligne vide a laissé une forme : {widths}"
    assert all(width > 0 for width in widths), f"forme de largeur nulle : {widths}"


@needs_fonts
def test_background_empty() -> None:
    """Texte vide ou d'espaces : `block` et `line` ne tracent RIEN ; `box` reste plein.

    C'est la décision du cas limite, figée ici. Un fond n'a de sens que derrière
    une encre : sans encre il n'y a rien à border, et inventer une forme serait
    un artefact. Le décor plein cadre, lui, n'est pas perdu — c'est le mode
    `box`, celui de `backdrop` et `cadre`, qui peint la boîte quoi qu'il arrive.
    """
    for blank in ("", "   \n  "):
        for mode in ("block", "line"):
            painted_px = int(_background_mask(blank, mode, pad_x=0.5, pad_y=0.2).sum())
            print(f"  {mode} {blank!r} : {painted_px} pixels peints")
            assert painted_px == 0, f"{mode} a peint {painted_px} pixels sans encre"

    bbox = _bbox(_background_mask("", "box"))
    box_w, box_h = _extent(bbox, "x"), _extent(bbox, "y")
    print(f"  box vide : boîte {box_w}×{box_h} px (la boîte du calque)")
    assert (box_w, box_h) == (
        round(BACKDROP["width"] / 100 * SIZE), round(BACKDROP["height"] / 100 * SIZE)
    ), f"box ne couvre plus la boîte du calque : {box_w}×{box_h}"


# ── 9. le sélecteur de plage, sans dessiner ─────────────────────────────────
#
# Un animateur de texte est le produit de deux atomes : des propriétés animées et
# un sélecteur qui dit SUR QUELLE PORTION elles s'appliquent. Le sélecteur vit dans
# `text_range`, sans Skia ni mise en page, donc ces égalités se vérifient sur des
# nombres seuls — le COMPTE des unités et le POIDS qu'elles portent.


def test_range_count() -> None:
    """Chaque unité compte ce qu'elle doit — quatre granulométries, quatre nombres.

    `char` compte les 13 caractères, `char_no_space` 11 (les deux espaces en moins),
    `word` 3 et `line` 1. C'est cette granularité, et rien d'autre, qui distingue un
    pop lettre par lettre d'un pop mot à mot.
    """
    counts = {
        unit_name: len(text_range.spans("UN DEUX TROIS", unit_name))
        for unit_name in ("char", "char_no_space", "word", "line")
    }
    line_count = len(text_range.spans("A\nB\nC", "line"))
    print(f"  « UN DEUX TROIS » : {counts} ; « A\\nB\\nC » : {line_count} ligne(s)")
    assert counts == {"char": 13, "char_no_space": 11, "word": 3, "line": 1}, counts
    assert line_count == 3, f"{line_count} lignes au lieu de 3"


def test_range_half() -> None:
    """Sur 10 caractères, `start = 0, end = 0,5` retient EXACTEMENT 5 et 5.

    Les centres d'unités sont à `(i + 0,5)/10` : la fenêtre coupe entre la
    cinquième et la sixième, sans jamais tomber sur un bord — d'où le 5/5 franc.
    """
    weights = text_range.weights(10, 0.0, 0.5, 0.0, "square")
    ones = sum(1 for w in weights if w == 1.0)
    zeros = sum(1 for w in weights if w == 0.0)
    print(f"  10 caractères, fenêtre [0 ; 0,5] : {ones} à poids 1, {zeros} à poids 0")
    assert (ones, zeros) == (5, 5), f"poids {weights}"


def test_range_offset() -> None:
    """`offset` DÉCALE la fenêtre : deux réglages différents, les MÊMES unités.

    `start = 0, end = 0,3, offset = 0,5` retient les unités que `start = 0,5,
    end = 0,8, offset = 0` — égalité stricte. C'est ce seul champ qui produira tout
    départ en cascade : il n'y a aucun mode `stagger` à écrire.
    """
    shifted = text_range.weights(10, 0.0, 0.3, 0.5, "square")
    direct = text_range.weights(10, 0.5, 0.8, 0.0, "square")
    print(f"  offset 0,5 : {sum(shifted):.0f} unités, identiques à [0,5 ; 0,8] : {shifted == direct}")
    assert shifted == direct, f"{shifted} ≠ {direct}"


def test_range_bounds() -> None:
    """Les bornes hors [0, 1] et `start > end` : deux décisions FIGÉES ici.

    Hors de [0, 1], une fenêtre ouverte (`start = −1`, `end = 2`) recouvre tout le
    texte — les bornes se bornent d'elles-mêmes, les rampes clampant à [0, 1] et
    `square` retenant `[f0, f1]`. Une fenêtre à l'envers (`start > end`) est REMISE
    À L'ENDROIT, comme le fait Lottie : `start = 0,8, end = 0,2` sélectionne donc
    les mêmes unités que `start = 0,2, end = 0,8`.
    """
    wide_window = text_range.weights(10, -1.0, 2.0, 0.0, "square")
    backwards = text_range.weights(10, 0.8, 0.2, 0.0, "square")
    forward = text_range.weights(10, 0.2, 0.8, 0.0, "square")
    print(
        f"  fenêtre [−1 ; 2] : {sum(wide_window):.0f}/10 retenues ; "
        f"start>end ≡ start<end : {backwards == forward} ({sum(forward):.0f} unités)"
    )
    assert all(w == 1.0 for w in wide_window), "une fenêtre ouverte ne couvre pas tout"
    assert backwards == forward, "une fenêtre à l'envers doit se remettre à l'endroit"


# ── 10. l'animation d'une PORTION du texte, mesurée sur les pixels ──────────
#
# Le sélecteur rend un POIDS dans [0, 1], pas un booléen : c'est ce poids qui fait
# la moitié d'un effet, et c'est lui qui doit se mesurer. Le pivot n'est pas celui
# du calque mais l'ENCRE de chaque unité, et la matrice par unité doit valoir pour
# TOUTES les passes d'effet, pas seulement le remplissage.

# Cinq lettres largement espacées : la lettre du MILIEU s'agrandit seule et son
# débord laisse les voisines intactes, sans quoi leurs boîtes se toucheraient.
LETTERS = "H   E   L   L   O"
# La fenêtre qui ne retient QUE le premier « L » : les 17 unités (lettres et
# espaces) placent son centre à exactement 0,5, et 0,47–0,53 laissent ses voisines
# dehors. Ce réglage est celui du contrôle, pas un cas particulier du moteur.
MIDDLE = RangeSelector(
    unit="char", start=[Keyframe(0.0, 0.47)], end=[Keyframe(0.0, 0.53)]
)


def _title(text: str, animators=(), style=None, align="center", **kw) -> Layer:
    """Un titre blanc de test porté par les animateurs donnés.

    Large et actif à tout instant, pour qu'un glyphe animé reste dans le cadre et
    qu'aucun rognage ne fausse une mesure. `align` sert au contrôle du pivot : un
    texte CENTRÉ place sa lettre du milieu sur le centre de la boîte, donc les deux
    pivots coïncideraient et le contrôle ne prouverait rien — on l'aligne à gauche.
    """
    return Layer(
        id="title_layer", kind="title", z=kw.pop("z", 0), start=0.0, end=99.0,
        x=kw.pop("x", 10.0), y=kw.pop("y", 45.0),
        width=kw.pop("w", 80.0), height=kw.pop("h", 10.0),
        content=TitleContent(
            text=text, font_id="anton", font_size=5.0,
            style=style or Style(fill=SolidFill(color="#FFFFFF")),
            horizontal_align=align, animators=list(animators),
        ),
        **kw,
    )


def _in_mask(mask: np.ndarray, y: int, x: int) -> bool:
    """Vrai si `(y, x)` tombe dans le masque — le test de bord du remplissage."""
    return 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and bool(mask[y, x])


def _neighbors(y: int, x: int) -> tuple[tuple[int, int], ...]:
    return ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1))


def _flood_clear(mask: np.ndarray, origin: tuple[int, int]) -> None:
    """Éteint la tache d'encre connexe contenant `origin` — un parcours en pile."""
    stack = [origin]
    while stack:
        y, x = stack.pop()
        if _in_mask(mask, y, x):
            mask[y, x] = False
            stack.extend(_neighbors(y, x))


def _components(mask: np.ndarray) -> int:
    """Le nombre de taches d'encre CONNEXES, en 4-voisinage.

    On COMPTE plutôt que de juger à l'œil : c'est le seul moyen de dire « exactement
    la moitié des lettres » au lieu de « ça a l'air d'en avoir la moitié ».
    """
    remaining, total = mask.copy(), 0
    while remaining.any():
        total += 1
        ys, xs = np.nonzero(remaining)
        _flood_clear(remaining, (int(ys[0]), int(xs[0])))
    return total


def _band_bbox(mask: np.ndarray, band: tuple[int, int]) -> tuple[int, int, int, int]:
    """La boîte englobante de l'encre d'une BANDE de colonnes.

    Chaque lettre occupe une bande séparée par les espaces : mesurer par bande
    isole une lettre sans dépendre de la mise en page.
    """
    column = np.zeros_like(mask)
    column[:, band[0]:band[1] + 1] = mask[:, band[0]:band[1] + 1]
    return _bbox(column)


def _channel_centroid(frame: np.ndarray, channel: str) -> tuple[float, float]:
    """Le barycentre d'un CANAL de couleur — l'encre blanche ou l'ombre colorée.

    Lettre et ombre se recouvrent : les séparer par la couleur est le seul moyen de
    mesurer leur écart sans défaire la composition. L'ombre rouge donne `r − g`, la
    lettre blanche `min(g, b)`.
    """
    red, green, blue = (frame[:, :, i].astype(np.float64) for i in range(3))
    weights = np.minimum(green, blue) if channel == "white" else np.clip(red - green, 0, None)
    ys, xs = np.nonzero(weights)
    mass = weights[ys, xs]
    return (
        float((xs * mass).sum() / mass.sum() + 0.5),
        float((ys * mass).sum() / mass.sum() + 0.5),
    )


def _shadow_offset(frame: np.ndarray) -> tuple[float, float]:
    """L'écart vectEUR entre le barycentre de la lettre et celui de son ombre."""
    letter, shadow = _channel_centroid(frame, "white"), _channel_centroid(frame, "red")
    return letter[0] - shadow[0], letter[1] - shadow[1]


@needs_fonts
def test_anim_weights() -> None:
    """Un poids de 0,5 déplace d'EXACTEMENT 50 px — la preuve que ce n'est pas un booléen.

    Un seul caractère sous un sélecteur `ramp_up` de fenêtre [0, 1] porte le poids
    0,5 pile (son centre est au milieu) ; la piste `dx` monte de 0 à 100. Un poids
    lu en tout-ou-rien donnerait 0 ou 100, jamais 50.
    """
    anim = TextAnimator(
        selector=RangeSelector(unit="char", shape="ramp_up"),
        tracks={"dx": [Keyframe(0.0, 0.0), Keyframe(1.0, 100.0)]},
    )
    rest = _centroid(_frame([_title("M")]))
    seen = _centroid(_frame_at([_title("M", [anim])], 1.0))
    diff = seen[0] - rest[0]
    print(f"  poids 0,5 × dx 100 : déplacement {diff:.3f} px (attendu 50)")
    assert abs(diff - 50.0) < CENTROID_TOLERANCE, f"poids non proportionnel : {diff:.3f} px"


@needs_fonts
def test_anim_pivot() -> None:
    """Agrandir ×2 la lettre du MILIEU : les voisines immobiles, la lettre doublée sur place.

    Le pivot est l'ENCRE de l'unité, pas celle du calque : agrandir autour de la
    boîte enverrait la lettre en orbite et bougerait ses voisines. On mesure par
    bande de colonnes — une par lettre — la largeur et le centre du « L » du milieu,
    et l'immobilité exacte des quatre autres. Le titre est ALIGNÉ À GAUCHE pour que
    la lettre du milieu soit loin du centre de la boîte : centrée, les deux pivots
    coïncideraient et le contrôle serait aveugle.
    """
    anim = TextAnimator(
        selector=MIDDLE,
        tracks={"scale_x": [Keyframe(0.0, 2.0)], "scale_y": [Keyframe(0.0, 2.0)]},
    )
    rest = _ink(_frame([_title(LETTERS, align="left")]))
    animated = _ink(_frame([_title(LETTERS, [anim], align="left")]))
    bands = _bands(rest.T)
    animated_bands = _bands(animated.T)
    assert len(bands) == 5 == len(animated_bands), (
        f"{len(bands)} bandes au repos, {len(animated_bands)} animées, 5 attendues — "
        "la lettre agrandie a débordé sur ses voisines (pivot pris sur le calque ?)"
    )
    middle, animated_middle = _band_bbox(rest, bands[2]), _band_bbox(animated, animated_bands[2])
    width = middle[2] - middle[0] + 1
    animated_width = animated_middle[2] - animated_middle[0] + 1
    center, animated_center = (middle[0] + middle[2]) / 2, (animated_middle[0] + animated_middle[2]) / 2
    print(
        f"  milieu : largeur {width} → {animated_width} px (attendu ×2), "
        f"centre {center:.1f} → {animated_center:.1f}"
    )
    assert abs(animated_width - 2 * width) <= 2, f"largeur ×{animated_width / width:.2f}"
    assert abs(animated_center - center) <= 1, "le « L » du milieu a glissé : pivot sur le calque ?"
    moved = [
        i for i in (0, 1, 3, 4)
        if not np.array_equal(_band_bbox(rest, bands[i]), _band_bbox(animated, animated_bands[i]))
    ]
    print(f"  voisines déplacées : {moved} (attendu [])")
    assert not moved, f"les voisines {moved} ont bougé : pivot pris sur le calque ?"


@needs_fonts
def test_anim_shadow() -> None:
    """Une unité déplacée emporte son ombre : l'écart lettre/ombre ne change pas.

    La pile d'effets trace le même blob plusieurs fois — ombre, puis remplissage.
    Si la matrice par unité n'était poussée qu'à la passe de remplissage, l'ombre
    resterait sur place et l'écart lettre/ombre serait décalé de `dx`. On mesure
    les deux barycentres séparément — la lettre blanche, l'ombre rouge — au repos
    (`dx = 0`) puis déplacée (`dx = 60`), les deux sous le MÊME chemin d'unités.
    """
    style = Style(
        fill=SolidFill(color="#FFFFFF"),
        shadows=[Shadow(dx=0.8, dy=0.8, blur=0.6, fill=SolidFill(color="#FF0000"))],
    )
    anim = TextAnimator(
        selector=RangeSelector(unit="char"),
        tracks={"dx": [Keyframe(0.0, 0.0), Keyframe(1.0, 60.0)]},
    )
    title_layer = _title("OMBRE", [anim], style=style)
    rest, displaced_frame = _frame_at([title_layer], 0.0), _frame_at([title_layer], 1.0)
    slide_px = _channel_centroid(displaced_frame, "white")[0] - _channel_centroid(rest, "white")[0]
    diff, displaced_diff = _shadow_offset(rest), _shadow_offset(displaced_frame)
    print(
        f"  lettre déplacée de {slide_px:.3f} px ; écart lettre/ombre "
        f"({diff[0]:.2f}, {diff[1]:.2f}) → ({displaced_diff[0]:.2f}, {displaced_diff[1]:.2f})"
    )
    assert abs(slide_px - 60.0) < CENTROID_TOLERANCE, f"la lettre n'a pas bougé de 60 px : {slide_px:.3f}"
    for before, after in zip(diff, displaced_diff):
        assert abs(after - before) < CENTROID_TOLERANCE, f"ombre désolidarisée : {before:.2f} → {after:.2f}"


@needs_fonts
def test_anim_typewriter() -> None:
    """Opacity 0, `char_no_space`, `start` animé 0→1 : à mi-course EXACTEMENT cinq lettres.

    On compte les composantes d'encre. `char_no_space` compte les dix lettres sans
    les espaces, donc la moitié de la fenêtre [start, 1] en cache cinq — la fenêtre
    cache ce qui n'est pas encore révélé, et `hold` n'y change rien puisqu'elle
    n'anime que le bord.
    """
    anim = TextAnimator(
        selector=RangeSelector(
            unit="char_no_space",
            start=[Keyframe(0.0, 0.0), Keyframe(1.0, 1.0)],
        ),
        tracks={"opacity": [Keyframe(0.0, 0.0)]},
    )
    title_layer = _title("A B C D E F G H I J", [anim])
    first_count = _components(_ink(_frame_at([title_layer], 0.0)))
    middle_count = _components(_ink(_frame_at([title_layer], 0.5)))
    last_count = _components(_ink(_frame_at([title_layer], 1.0)))
    print(f"  composantes d'encre : début {first_count}, mi-course {middle_count}, fin {last_count}")
    assert (first_count, middle_count, last_count) == (0, 5, 10), (
        f"révélation fausse : {first_count}, {middle_count}, {last_count}"
    )


@needs_fonts
def test_anim_independence() -> None:
    """Deux animateurs ne se contaminent pas : l'échelle par mot ET l'opacité par caractère.

    Un animateur par MOT agrandit ×2, un autre par CARACTÈRE cache le second. Si
    l'un écrasait l'autre, on verrait deux caractères au lieu d'un, ou bien aucun
    agrandissement. On exige UNE composante (le second est bien caché) et une
    largeur double (le premier est bien agrandi) — chacune est le témoin de l'autre.
    """
    scale_anim = TextAnimator(
        selector=RangeSelector(unit="word"),
        tracks={"scale_x": [Keyframe(0.0, 2.0)], "scale_y": [Keyframe(0.0, 2.0)]},
    )
    opacity_animator = TextAnimator(
        selector=RangeSelector(
            unit="char", start=[Keyframe(0.0, 0.5)], end=[Keyframe(0.0, 1.0)]
        ),
        tracks={"opacity": [Keyframe(0.0, 0.0)]},
    )
    composed = _ink(_frame([_title("MM", [scale_anim, opacity_animator])]))
    reference = _extent(_bbox(_ink(_frame([_title("M")]))), "x")
    width = _extent(_bbox(composed), "x")
    print(
        f"  « MM » composé : {_components(composed)} composante(s), "
        f"largeur {width} px contre {reference} pour un « M » nu"
    )
    assert _components(composed) == 1, "le second caractère n'est pas caché par l'opacité"
    assert abs(width - 2 * reference) <= 4, (
        f"le premier caractère n'est pas agrandi : largeur {width} vs 2 × {reference}"
    )


# ── 11. la marge suit l'EXCURSION des animateurs ────────────────────────────
#
# Le contrôle neuf : une unité trop déplacée n'est plus rognée. La marge de la
# surface se prend sur l'encre AU REPOS, mais un animateur pousse chaque unité
# hors de cette encre ; sans une borne sur l'excursion, la lettre la plus
# déplacée sort de la surface et DISPARAÎT — sans message. On reproduit le
# tableau de l'oracle — cinq « I » pondérés 0,111 / 0,556 / 1,000 — à quatre
# amplitudes, puis sous une courbe à DÉPASSEMENT dont la valeur franchit la
# keyframe d'arrivée.

# Police de 84 px dans une boîte de 192 px à l'échelle de `SIZE` : 7 % et 16 %.
ORACLE_TEXT = "I I I I I"
ORACLE_FONT, ORACLE_HEIGHT = 7.0, 16.0
# Le Bézier « back » du piège : ses `y` sortent de [0, 1], donc la valeur
# DÉPASSE la keyframe d'arrivée au milieu du segment — c'est là que la marge se
# prouve, et qu'une borne sur les seuls keyframes serait trop courte.
ORACLE_OVERSHOOT = (0.68, -0.55, 0.27, 1.55)


def _oracle_title(animators) -> Layer:
    """Le titre de l'oracle : cinq « I » espacés, une piste `dy`, rien d'autre.

    `horizontal_align` reste centré et la boîte est large : les lettres ne
    bougent qu'en `y` sous la piste, donc leurs bandes de colonnes ne se
    déplacent pas et le décalage vertical se lit sans apparier les taches.
    """
    return Layer(
        id="oracle", kind="title", z=0, start=0.0, end=99.0,
        x=10.0, y=42.0, width=80.0, height=ORACLE_HEIGHT,
        content=TitleContent(
            text=ORACLE_TEXT, font_id="anton", font_size=ORACLE_FONT,
            style=Style(fill=SolidFill(color="#FFFFFF")),
            animators=list(animators),
        ),
    )


def _dy(amplitude: float, easing: Easing = "linear") -> TextAnimator:
    """Un sélecteur `triangle` sur tout le texte, une piste `dy` de 0 à `amplitude`."""
    return TextAnimator(
        selector=RangeSelector(unit="char", shape="triangle"),
        tracks={"dy": [Keyframe(0.0, 0.0, easing=easing), Keyframe(1.0, amplitude)]},
    )


def _letter_centers(mask: np.ndarray) -> list[float]:
    """Le centre VERTICAL de chaque lettre, isolée par sa bande de colonnes."""
    centers = []
    for top, bottom in _bands(mask.T):
        ys = np.nonzero(mask[:, top:bottom + 1].any(axis=1))[0]
        centers.append((ys.min() + ys.max()) / 2)
    return centers


def _check_offsets(mask, rest, weights, value, amplitude) -> None:
    """Cinq lettres toujours là, chacune déplacée de ``weights × value``.

    C'est le cœur de l'oracle : une unité rognée perd des pixels et son centre
    ment ; une unité DISPARUE fait tomber le compte sous cinq. On exige les deux
    — le compte ET le déplacement — à un pixel d'antialiasing près.
    """
    shapes = _components(mask)
    assert shapes == 5, (
        f"à {amplitude:.0f} px, {shapes} forme(s) au lieu de 5 — "
        "une unité déplacée a été rognée"
    )
    centers = _letter_centers(mask)
    assert len(centers) == 5, f"{len(centers)} bande(s) de lettres au lieu de 5"
    for center, rest_position, unit_weight in zip(centers, rest, weights):
        diff = center - rest_position
        expected = unit_weight * value
        assert abs(diff - expected) <= 1.0, (
            f"déplacement {diff:.2f} px, attendu poids × valeur = {expected:.2f}"
        )


@needs_fonts
def test_anim_overflow() -> None:
    """Une unité trop déplacée n'est plus rognée : la marge suit l'excursion.

    À forte amplitude, l'unité de poids 1 sort largement de la boîte du calque :
    si la surface n'était pas élargie de l'excursion des animateurs, elle serait
    rognée — le compte des formes tomberait sous cinq, et son déplacement mesuré
    mentirait. On rend le repos puis chaque amplitude et on exige, à un pixel
    près, cinq lettres déplacées de `weights × amplitude` (profil `triangle` :
    0,111 / 0,556 / 1,000). Le même contrôle sous une courbe à DÉPASSEMENT fige
    le piège : la valeur y franchit la keyframe d'arrivée, donc une marge prise
    sur le simple maximum des keyframes rognerait le pic.
    """
    rest = _letter_centers(_ink(_frame([_oracle_title(())])))
    weights = text_range.weights(9, 0.0, 1.0, 0.0, "triangle")[::2]
    for amplitude in (60.0, 90.0, 120.0, 200.0):
        mask = _ink(_frame_at([_oracle_title((_dy(amplitude),))], 1.0))
        _check_offsets(mask, rest, weights, amplitude, amplitude)
        print(
            f"  amplitude {amplitude:.0f} : 5 lettres, déplacements "
            f"{[round(p * amplitude, 1) for p in weights]} px"
        )
    overshoot = _dy(200.0, easing=ORACLE_OVERSHOOT)
    peak = 0.0
    for t in (0.5, 0.79, 1.0):
        value = text_range.animated_values(overshoot, t)["dy"]
        peak = max(peak, value)
        _check_offsets(
            _ink(_frame_at([_oracle_title((overshoot,))], t)),
            rest, weights, value, 200.0,
        )
    print(f"  dépassement : crête {peak:.1f} px > 200, cinq lettres à chaque instant")


# ── 12. les groupes : composer D'ABORD, atténuer ENSUITE ────────────────────
#
# Un groupe rend ses enfants dans une surface hors écran (`saveLayer`), puis
# recompose CETTE surface avec le pinceau du groupe. Le contrôle central est
# l'ORDRE : deux calques à 50 % séparés atténuent avant de composer (le dessous
# transparaît), les mêmes dans un groupe à 50 % composent avant d'atténuer (la
# composition opaque, réduite de moitié). Les deux nombres doivent différer, et
# celui du groupe obéir à l'arithmétique. Les autres contrôles portent sur la
# GÉOMÉTRIE : le `Transform` du groupe déplace et tourne ses enfants d'un bloc,
# se compose avec le leur, et s'efface au pixel près quand il est neutre.

UNDER_ORIGIN = 40.0  # origine (x et y) du rectangle du DESSOUS, en % de la scène
SIDE = 20.0  # côté commun des deux rectangles
OVER_ORIGIN = 50.0  # origine de celui du DESSUS : décalé, donc recouvrement
GREEN, RED = "#00FF00", "#FF0000"
# Le centre de la zone de recouvrement, en pixels de la scène carrée (`SIZE`) :
# dessous [480, 720), dessus [600, 840) → commun [600, 720), centre (660, 660).
OVERLAP = (660, 660)


def _pixel(frame: np.ndarray, y: int, x: int) -> tuple[int, int, int]:
    """La couleur RGB d'un pixel — un point précis, pas une moyenne."""
    return tuple(int(v) for v in frame[y, x, :3])


def _two_rectangles() -> list[Layer]:
    """Le rectangle du dessous et celui du dessus, OPAQUES, qui se recouvrent."""
    return [
        _rect(UNDER_ORIGIN, UNDER_ORIGIN, SIDE, SIDE, 0, GREEN),
        _rect(OVER_ORIGIN, OVER_ORIGIN, SIDE, SIDE, 1, RED),
    ]


@needs_fonts
def test_group_composes_attenuated() -> None:
    """Deux rectangles à 50 % : séparés le dessous transparaît, groupés non.

    Séparément, chaque calque est atténué AVANT d'être composé : dans le
    recouvrement, le vert du dessous remonte à travers le rouge du dessus.
    Groupés à 50 %, les enfants se composent D'ABORD (le rouge opaque gagne le
    recouvrement), puis le résultat est atténué d'un bloc. Le contrôle compare
    les deux couleurs, exige qu'elles diffèrent, et confronte celle du groupe à
    la moitié arithmétique de la composition opaque — c'est le vrai signal.
    """
    yy, xx = OVERLAP
    sep = _pixel(_frame([
        _rect(UNDER_ORIGIN, UNDER_ORIGIN, SIDE, SIDE, 0, GREEN, opacity=0.5),
        _rect(OVER_ORIGIN, OVER_ORIGIN, SIDE, SIDE, 1, RED, opacity=0.5),
    ]), yy, xx)
    full = _pixel(_frame([_group_layer(_two_rectangles())]), yy, xx)
    group = _pixel(
        _frame([_group_layer(_two_rectangles(), transform=Transform(opacity=0.5))]),
        yy, xx,
    )
    expected = tuple(round(v * 0.5) for v in full)
    print(
        f"  recouvrement : séparés {sep}  groupe {group}  "
        f"(composition opaque {full} → moitié {expected})"
    )
    assert sep != group, (
        "les deux valeurs sont égales : le groupe n'est qu'une boucle sur les "
        "enfants, il ne précompose rien"
    )
    for seen, wanted in zip(group, expected):
        assert abs(seen - wanted) <= 1, (
            f"le recouvrement groupé {group} n'est pas la composition opaque "
            f"{full} atténuée de moitié {expected}"
        )
    assert sep[1] > group[1], (
        f"le vert du dessous ne transparaît pas dans le cas séparé {sep} "
        f"alors qu'il est absent du groupe {group}"
    )


@needs_fonts
def test_group_translation() -> None:
    """Un `Transform` sur le groupe déplace TOUS les enfants d'un même vecteur.

    On mesure le barycentre de DEUX enfants, un haut et un bas : s'ils bougeaient
    d'un vecteur différent, le barycentre combiné s'en écarterait. Un déplacement
    appliqué enfant par enfant, au lieu du groupe, ne tiendrait pas l'égalité.
    """
    children = [
        _rect(30.0, 20.0, 20.0, 8.0, 0, GREEN),
        _rect(55.0, 70.0, 20.0, 8.0, 1, RED),
    ]
    rest = _centroid(_frame([_group_layer(children)]))
    displaced = _centroid(
        _frame([_group_layer(children, transform=Transform(dx=100.0, dy=-60.0))])
    )
    diff = (displaced[0] - rest[0], displaced[1] - rest[1])
    print(
        f"  groupe dx=+100 dy=-60 : barycentre {rest[0]:.3f},{rest[1]:.3f} → "
        f"{displaced[0]:.3f},{displaced[1]:.3f}  déplacement {diff[0]:+.4f},{diff[1]:+.4f}"
    )
    assert abs(diff[0] - 100.0) < CENTROID_TOLERANCE, f"le groupe a déplacé en x de {diff[0]:+.4f}"
    assert abs(diff[1] + 60.0) < CENTROID_TOLERANCE, f"le groupe a déplacé en y de {diff[1]:+.4f}"


@needs_fonts
def test_group_composition_transform() -> None:
    """Un enfant à `dx = 50` dans un groupe à `dx = 100` se retrouve à 150 px.

    La transformation se COMPOSE : celle du groupe ne doit pas écraser celle de
    l'enfant. Écraser donnerait 100, composer 150 — deux nombres qu'une seule
    mesure tranche.
    """
    child = _rect(40.0, 45.0, 12.0, 8.0, 0, GREEN)
    rest = _centroid(_frame([_group_layer([child])]))
    dragged = _centroid(_frame([_group_layer(
        [_rect(40.0, 45.0, 12.0, 8.0, 0, GREEN, transform=Transform(dx=50.0))],
        transform=Transform(dx=100.0),
    )]))
    diff = dragged[0] - rest[0]
    print(
        f"  enfant dx=50 dans un groupe dx=100 : barycentre {rest[0]:.3f} → "
        f"{dragged[0]:.3f}  déplacement {diff:.3f} px (attendu 150)"
    )
    assert abs(diff - 150.0) < CENTROID_TOLERANCE, (
        f"la transformation ne se compose pas : {diff:.3f} px au lieu de 150"
    )


@needs_fonts
def test_group_pivot_rotation() -> None:
    """La rotation d'un groupe tourne autour du pivot du GROUPE, pas de l'enfant.

    Un enfant EXCENTRÉ doit donc changer de POSITION, pas seulement
    d'orientation. On confronte son barycentre observé à celui qu'annonce la
    rotation du point autour du pivot du groupe (`_expected_point`, calculé à la main).
    """
    box_rect = dict(x=40.0, y=45.0, w=20.0, h=10.0)
    child = _rect(60.0, 20.0, 10.0, 6.0, 0, GREEN)
    transform = Transform(rotation=30.0)
    rest = _centroid(_frame([_group_layer([child], **box_rect)]))
    seen = _centroid(_frame([_group_layer([child], transform=transform, **box_rect)]))
    pivot = _pivot(transform, box_rect["x"], box_rect["y"], box_rect["w"], box_rect["h"])
    expected = _expected_point(transform, pivot, rest)
    diff = math.hypot(seen[0] - expected[0], seen[1] - expected[1])
    print(
        f"  rotation 30° autour du pivot ({pivot[0]:.1f}, {pivot[1]:.1f}) : "
        f"barycentre {rest[0]:.2f},{rest[1]:.2f} → {seen[0]:.2f},{seen[1]:.2f}  "
        f"attendu {expected[0]:.2f},{expected[1]:.2f}  écart {diff:.3f} px"
    )
    assert math.hypot(seen[0] - rest[0], seen[1] - rest[1]) > 1.0, (
        "l'enfant excentré n'a pas bougé : pivot pris sur l'enfant ?"
    )
    assert diff < CENTROID_TOLERANCE, (
        f"écart de {diff:.3f} px au pivot du groupe — rotation autour de l'enfant ?"
    )


@needs_fonts
def test_group_identity() -> None:
    """Un groupe neutre à un seul enfant rend la frame IDENTIQUE au pixel.

    L'enfant DÉBORDE (une ombre) à dessein : la porte bit-exacte se prend sur
    tout le groupe, et le débord doit traverser sans être rogné.
    """
    child = _shadowed(x=20.0, y=20.0, w=30.0, h=12.0)
    single = _frame([child])
    group = _frame([_group_layer([child], x=20.0, y=20.0, w=30.0, h=12.0)])
    diff = int(np.abs(single - group).max())
    different = int((single != group).any(axis=2).sum())
    print(f"  groupe neutre à un enfant : écart max {diff}, {different} pixel(s) différent(s)")
    assert (single == group).all(), (
        f"le groupe neutre n'est pas l'identité : écart max {diff}"
    )


@needs_fonts
def test_group_empty() -> None:
    """Un groupe sans enfant ACTIF ne peint rien — ni surface, ni fond.

    Deux cas : aucun enfant, et un enfant dont la fenêtre ne couvre pas
    l'instant rendu. Les deux rendent la frame de la scène sans le groupe.
    """
    control = _frame([_rect(10.0, 10.0, 20.0, 8.0, 5, GREEN)])
    empty = _frame([_rect(10.0, 10.0, 20.0, 8.0, 5, GREEN), _group_layer([])])
    inactive = _frame([
        _rect(10.0, 10.0, 20.0, 8.0, 5, GREEN),
        _group_layer([_rect(40.0, 40.0, 20.0, 20.0, 0, RED)], start=50.0, end=60.0),
    ])
    print(
        f"  groupe vide : {int((empty != control).any(axis=2).sum())} pixel(s) peint(s) ; "
        f"aucun enfant actif : {int((inactive != control).any(axis=2).sum())}"
    )
    assert (empty == control).all(), "un groupe vide a peint quelque chose"
    assert (inactive == control).all(), "un groupe sans enfant actif a peint quelque chose"


@needs_fonts
def test_group_nesting() -> None:
    """Un groupe dans un groupe compose les deux `Transform` ; et c'est BORNÉ.

    L'enfant se déplace du `dx` du groupe interne PLUS celui de l'externe. La
    borne est vérifiée par un groupe qui se cite lui-même : il doit lever, au
    lieu de dérouler la pile jusqu'à l'épuisement.
    """
    child = _rect(40.0, 45.0, 12.0, 8.0, 0, GREEN)
    rest = _centroid(_frame([_group_layer([child])]))
    inner = _group_layer([child], transform=Transform(dx=50.0), w=100.0, h=100.0)
    outer = _group_layer([inner], transform=Transform(dx=100.0))
    diff = _centroid(_frame([outer]))[0] - rest[0]
    print(
        f"  enfant dx=50 dans un groupe interne, groupe externe dx=100 : "
        f"déplacement {diff:.3f} px (attendu 150)"
    )
    assert abs(diff - 150.0) < CENTROID_TOLERANCE, (
        f"les transformations imbriquées ne se composent pas : {diff:.3f} px"
    )
    cycle = _group_layer([])
    cycle.content.children.append(cycle)
    try:
        _frame([cycle])
    except ValueError:
        print(f"  cycle de groupes : borné à {MAX_GROUP_DEPTH} niveaux (ValueError)")
    else:
        raise AssertionError("un cycle de groupes n'a pas été borné")


# ── 12. les halos : l'étalement dilate, l'interne ne déborde pas ─────────────
#
# Le `spread` d'un halo est le « spread » de Photoshop / le quatrième rayon de
# `box-shadow` : il DILATE la forme avant de la flouter. Un flou ne fait pas ça —
# à seuil médian son contour à 50 % reste SUR l'arête, donc la boîte ne bouge
# qu'à peine ; une vraie dilatation pousse l'arête de `spread` de chaque côté,
# donc la boîte de `2·spread`. Le halo interne, lui, travaille sur l'inverse de
# la forme : il se peint À L'INTÉRIEUR et ne déborde jamais.

# Rayon du halo en PIXELS de la frame d'essai, pour des nombres ronds : le
# modèle les porte en % de la hauteur de scène (comme `Glow.blur`), la conversion
# vit dans `_halo`.
_HALO_PIXELS = 100.0 / SIZE


def _halo(
    spread_px: float = 0.0, blur_px: float = 0.0, kind: str = "outer",
    color: str = "#FF0000",
) -> Layer:
    """Un rectangle blanc portant UN halo — de quoi mesurer dilatation et débord.

    `blur_px` et `spread_px` sont en pixels de la frame : les convertir ici évite
    à chaque contrôle de refaire la règle du modèle (`Glow.blur` et `Glow.spread`
    sont en % de la hauteur de scène, comme `Shadow.blur`).
    """
    return _box_layer(
        glows=[
            Glow(
                blur=blur_px * _HALO_PIXELS,
                spread=spread_px * _HALO_PIXELS,
                kind=kind,
                fill=SolidFill(color=color),
            )
        ]
    )


@needs_fonts
def test_halo_zero_spread_neutral() -> None:
    """Étalement nul : le halo se trace AU PIXEL comme l'ombre de décalage nul.

    Un halo externe et une ombre sans décalage ne diffèrent que par le nom : même
    passe de flou, même forme, même place. Comparer les deux frames prouve que
    l'étalement nul ne s'ajoute nulle part — la garde du halo historique, qui ne
    doit pas bouger d'un bit.
    """
    halo = _frame([_halo(blur_px=9.0)])
    shadow = _frame(
        [
            _box_layer(
                shadows=[
                    Shadow(
                        dx=0.0, dy=0.0, blur=9.0 * _HALO_PIXELS,
                        fill=SolidFill(color="#FF0000"),
                    )
                ]
            )
        ]
    )
    assert np.array_equal(halo, shadow), (
        "spread=0 a altéré le halo : il ne coïncide plus avec l'ombre de décalage nul"
    )
    print("  halo externe à spread=0 identique au pixel à l'ombre de décalage nul")


@needs_fonts
def test_halo_spread_dilates() -> None:
    """Flou nul, étalement `S` : la boîte grandit de `2·S`, à un pixel près.

    C'est le contrôle qui distingue une vraie DILATATION d'un simple surcroît de
    flou : un flou élargit la boîte sans bord net et, à seuil médian, son contour
    à 50 % ne quitte pas l'arête. Trois étalements, trois mesures.
    """
    reference = _bbox(_ink(_frame([_box_layer()])))
    ref_width = reference[2] - reference[0]
    ref_height = reference[3] - reference[1]
    for spread_px in (6.0, 12.0, 24.0):
        box_rect = _bbox(_ink(_frame([_halo(spread_px=spread_px)])))
        measure = (box_rect[2] - box_rect[0] - ref_width, box_rect[3] - box_rect[1] - ref_height)
        expected = round(2 * spread_px)
        print(
            f"  spread {spread_px:>4.0f}px : élargissement {measure} "
            f"(attendu ({expected}, {expected}))"
        )
        for value in measure:
            assert abs(value - expected) <= 1, (
                f"spread {spread_px:.0f}px : élargissement {value}px, "
                f"attendu {expected}px — ce n'est pas une dilatation"
            )


@needs_fonts
def test_halo_inner_does_not_overflow() -> None:
    """Halo interne borné à la forme ; halo externe, mêmes réglages, plus grand.

    On compare à la forme NUE. Le halo interne est une bande intérieure, donc sa
    boîte est celle de la forme ; le halo externe dilate puis floute, donc sa
    boîte dépasse — plus grande sur les DEUX axes. Les deux côte à côte : l'un
    prouve le masque interne inversé, l'autre que la mesure sait voir un débord.
    """
    bare_shape = _bbox(_ink(_frame([_box_layer()])))
    inner = _bbox(_ink(_frame([_halo(spread_px=12.0, blur_px=6.0, kind="inner")])))
    outer = _bbox(_ink(_frame([_halo(spread_px=12.0, blur_px=6.0, kind="outer")])))
    print(f"  forme nue {bare_shape} ; halo interne {inner} ; halo externe {outer}")
    assert inner == bare_shape, f"le halo interne déborde de la forme : {inner} vs {bare_shape}"
    assert (
        outer[2] - outer[0] > bare_shape[2] - bare_shape[0]
        and outer[3] - outer[1] > bare_shape[3] - bare_shape[1]
    ), "le halo externe ne déborde pas : la mesure ne voit aucun débord"


@needs_fonts
def test_halo_inner_painted() -> None:
    """Halo interne : le bord intérieur est TEINTÉ, le centre garde le remplissage.

    Un masque vide passerait le contrôle de non-débordement sans rien dessiner ;
    ici on lit la COULEUR. Le centre de la forme garde le blanc du remplissage,
    le bord intérieur prend la teinte du halo : les deux pixels diffèrent, donc
    le halo peint vraiment.
    """
    frame = _frame([_halo(blur_px=10.0, kind="inner")])
    box_rect = _bbox(_ink(frame))
    center_x = (box_rect[0] + box_rect[2]) // 2
    center_y = (box_rect[1] + box_rect[3]) // 2
    edge = frame[box_rect[1] + 4, center_x, :3]
    center = frame[center_y, center_x, :3]
    print(
        f"  bord intérieur {tuple(int(v) for v in edge)} vs centre "
        f"{tuple(int(v) for v in center)}"
    )
    assert not np.array_equal(edge, center), (
        "le halo interne ne peint rien : bord intérieur et centre identiques"
    )


CHECKS = (
    test_identity,
    test_anchor,
    test_round_trip,
    test_rotation_preserved,
    test_translation,
    test_scale,
    test_isolation,
    test_opacity,
    test_scale_hook,
    test_animation_displacement,
    test_animation_scale,
    test_animation_opacity,
    test_animation_easing_left,
    test_easing_linear_equal,
    test_easing_bounds,
    test_easing_midway,
    test_easing_direction,
    test_easing_overshoot,
    test_easing_monotonicity,
    test_easing_resolution,
    test_animation_easing,
    test_background_narrow_block,
    test_background_padding,
    test_background_lines,
    test_background_empty_line,
    test_background_empty,
    test_range_count,
    test_range_half,
    test_range_offset,
    test_range_bounds,
    test_anim_weights,
    test_anim_pivot,
    test_anim_shadow,
    test_anim_typewriter,
    test_anim_independence,
    test_anim_overflow,
    test_group_composes_attenuated,
    test_group_translation,
    test_group_composition_transform,
    test_group_pivot_rotation,
    test_group_identity,
    test_group_empty,
    test_group_nesting,
    test_halo_zero_spread_neutral,
    test_halo_spread_dilates,
    test_halo_inner_does_not_overflow,
    test_halo_inner_painted,
)


if __name__ == "__main__":
    for check in CHECKS:
        print(check.__name__)
        check()
    print(f"OK — {len(CHECKS)} contrôles")
