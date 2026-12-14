from typing import Iterator, Optional

import skia

from spell.io.decoder import ferme_tout
from spell.render.animation import transform_at
from spell.render.cache import rasterize_cached
from spell.render.color_key import color_filter
from spell.render.resolver import active_layers
from spell.scene import GroupContent, Layer, Raster, Scene, Transform

# Le défaut de `drawImage` dans ce binding est `kNearest` — mesuré : un bord
# tourné à 45° n'y rend que 77 teintes d'alpha, contre 217 ici, donc des
# marches d'escalier sur toute rotation. Catmull-Rom est le noyau qui a mesuré
# la meilleure fidélité en aller-retour (+30° puis −30° : écart maximal de 45
# niveaux, contre 69 pour Mitchell) tout en restant le plus net à
# l'agrandissement (gradient de bord 39,7 contre 30,5).
SAMPLING = skia.SamplingOptions(skia.CubicResampler.CatmullRom())

# Les seize modes de `Blend` vers ceux de Skia — vérifiés par introspection de
# `skia.BlendMode`, tous présents nativement. `normal` est `kSrcOver`, et il
# n'apparaît JAMAIS dans un pinceau : c'est déjà le mode par défaut, donc le
# chemin d'un calque non fusionné reste celui d'avant, sans pinceau du tout.
#
# La fusion se fait en RGB ENCODÉ EN GAMMA, et c'est voulu. Mesuré sur cette
# installation : `screen(0,5 ; 0,5)` rend 192, soit `(1 − 0,5²)·255 = 191,7` —
# donc l'arithmétique s'applique aux valeurs sRGB telles qu'elles sont stockées,
# pas à leur linéarisation (qui aurait donné ~218). La surface est créée sans
# espace colorimétrique (`colorSpace() is None`), ce qui met Skia dans son
# régime « legacy » où les octets sont pris pour des nombres. C'est exactement ce
# que fait le `blend` d'ffmpeg du pipeline actuel : un overlay en `screen` rendra
# la même luminosité qu'avant, et non une version plus claire.
BLEND_MODES = {
    'multiply': skia.BlendMode.kMultiply,
    'screen': skia.BlendMode.kScreen,
    'overlay': skia.BlendMode.kOverlay,
    'darken': skia.BlendMode.kDarken,
    'lighten': skia.BlendMode.kLighten,
    'color-dodge': skia.BlendMode.kColorDodge,
    'color-burn': skia.BlendMode.kColorBurn,
    'hard-light': skia.BlendMode.kHardLight,
    'soft-light': skia.BlendMode.kSoftLight,
    'difference': skia.BlendMode.kDifference,
    'exclusion': skia.BlendMode.kExclusion,
    'plus': skia.BlendMode.kPlus,
    'hue': skia.BlendMode.kHue,
    'saturation': skia.BlendMode.kSaturation,
    'color': skia.BlendMode.kColor,
    'luminosity': skia.BlendMode.kLuminosity,
}

# Profondeur maximale d'imbrication des groupes, à l'image d'une pile d'appels.
# Un groupe dans un groupe est AUTORISÉ — c'est la précomposition récursive —,
# mais une scène qui se cite elle-même bouclerait jusqu'à l'épuisement de la
# pile : la borne frappe ce cas par un message, plutôt que par un `RecursionError`
# illisible. 16 couches couvrent largement un montage réel.
MAX_GROUP_DEPTH = 16


def _is_identity(transform: Transform) -> bool:
    """Vrai quand la transformation ne déplace aucun pixel.

    Le composite doit alors sauter la matrice au lieu d'en pousser une qui ne
    fait rien : même une identité fait passer le dessin par le
    rééchantillonneur, et la frame cesserait d'être identique au pixel près à
    celle rendue sans transformation — le seul contrôle qui attrape une erreur
    d'ordre des opérations.
    """
    return (
        transform.scale_x == 1.0
        and transform.scale_y == 1.0
        and transform.rotation == 0.0
        and transform.dx == 0.0
        and transform.dy == 0.0
    )


def _est_neutre(layer: Layer) -> bool:
    """Vrai quand le calque n'a RIEN à dire sur la façon dont ses pixels arrivent.

    Le pendant de `_is_identity` pour les deux primitives de composition : sans
    mode de fusion ni incrustation, un calque doit emprunter EXACTEMENT le chemin
    d'avant — pas un chemin équivalent. C'est la même discipline que le
    `Transform` rendu tel quel plutôt que copié, et que le groupe neutre qui
    n'alloue aucune surface hors écran.
    """
    return layer.blend == 'normal' and layer.color_key is None


def _pinceau(layer: Layer, opacity: float) -> Optional[skia.Paint]:
    """Le pinceau du calque, ou `None` quand il n'y a rien à régler.

    `None` et non un `Paint()` nu : un pinceau par défaut n'est pas gratuit, il
    engage son propre rééchantillonnage et son propre chemin dans Skia, et la
    frame cesserait d'être identique au bit à celle d'avant les primitives.
    Les trois réglages se CUMULENT dans un seul pinceau — opacité, fusion,
    incrustation — parce que Skia les applique dans l'ordre qu'on veut : le
    filtre de couleur transforme la source, l'alpha l'atténue, le mode de fusion
    décide de sa rencontre avec le fond.
    """
    reglages = {}
    if opacity < 1.0:
        reglages['Alphaf'] = opacity
    if layer.blend != 'normal':
        reglages['BlendMode'] = BLEND_MODES[layer.blend]
    if layer.color_key is not None:
        reglages['ColorFilter'] = color_filter(layer.color_key)
    return skia.Paint(**reglages) if reglages else None


def _push_transform(
    canvas: skia.Canvas,
    transform: Transform,
    pos_x: float,
    pos_y: float,
    box_w: float,
    box_h: float,
) -> None:
    """Empile la matrice du calque — à lire À L'ENVERS.

    Le dernier appel s'applique en premier à la géométrie : on ramène donc
    l'ancre à l'origine, on tourne, on met à l'échelle, on remet l'ancre en
    place, et seulement ensuite on déplace du `dx`/`dy` du moment — qui doit
    rester un déplacement en pixels de sortie, donc ne pas subir l'échelle.

    Le pivot se prend sur la BOÎTE du calque, jamais sur l'image rastérisée :
    celle-ci est plus grande du débord que les ombres et les halos ont réclamé.
    Un pivot calculé dessus se décalerait de la taille du flou, et surtout il
    BOUGERAIT dès qu'on retouche l'ombre — une erreur qui ne se voit pas.
    """
    pivot_x = pos_x + transform.anchor_x * box_w
    pivot_y = pos_y + transform.anchor_y * box_h
    canvas.translate(transform.dx, transform.dy)
    canvas.translate(pivot_x, pivot_y)
    canvas.rotate(transform.rotation)
    canvas.scale(transform.scale_x, transform.scale_y)
    canvas.translate(-pivot_x, -pivot_y)


def _draw_raster(
    canvas: skia.Canvas,
    raster: Raster,
    pos_x: float,
    pos_y: float,
    paint: skia.Paint,
) -> None:
    """Pose l'image à sa taille LOGIQUE, quelle que soit sa densité.

    `raster.scale` dit combien de pixels d'image valent un pixel de sortie :
    on redivise par lui, sinon un calque rastérisé plus dense s'afficherait
    plus gros. Le débord (`anchor_x`/`anchor_y`) est lui aussi en pixels
    d'image, donc il se divise de la même façon.
    """
    canvas.drawImageRect(
        raster.image,
        skia.Rect.MakeXYWH(
            pos_x - raster.anchor_x / raster.scale,
            pos_y - raster.anchor_y / raster.scale,
            raster.image.width() / raster.scale,
            raster.image.height() / raster.scale,
        ),
        SAMPLING,
        paint,
    )


def toile(scene: Scene) -> skia.Surface:
    """La surface de sortie, effacée au noir — le fond sur lequel on compose."""
    surface = skia.Surface(scene.width, scene.height)
    surface.getCanvas().clear(skia.ColorBLACK)
    return surface


def render_frame(scene:Scene, t:float) -> skia.Image:
    surface = toile(scene)
    canvas = surface.getCanvas()

    for layer in active_layers(t, scene.layers):
        _draw_layer(canvas, layer, scene.width, scene.height, t)
    return surface.makeImageSnapshot()


def _place(
    canvas: skia.Canvas, layer: Layer, scene_w: float, scene_h: float, t: float
) -> None:
    """Pose UN calque-feuille : on le rastérise, puis on le déplace.

    C'est le corps d'origine de `render_frame`, extrait tel quel pour que le
    chemin des groupes y repose UNE fois : un enfant de groupe se pose comme
    n'importe quel calque, seule son horloge change (voir `_draw_children`).

    La rastérisation passe par `rasterize_cached` : une couche devant
    `rasterize` qui ressert l'image d'un calque dont la CLÉ de contenu n'a pas
    bougé. Le placement, lui, reste au composite — le cache ne connaît que des
    pixels de calque, pas leur posée sur la frame.
    """
    raster = rasterize_cached(layer, scene_w, scene_h, t)
    pos_x = layer.x / 100 * scene_w
    pos_y = layer.y / 100 * scene_h
    transform = transform_at(layer, t)
    # Ni l'opacité, ni la fusion, ni l'incrustation ne sont de la géométrie :
    # elles ne passent pas par la matrice mais par le pinceau. Aucun pinceau
    # quand le calque est plein et neutre, pour que le chemin d'origine reste
    # strictement inchangé.
    paint = _pinceau(layer, transform.opacity)
    if _is_identity(transform) and raster.scale == 1.0:
        # L'image déborde de la boîte quand un effet s'étale vers l'extérieur :
        # on recule du décalage que le rastériseur a introduit, sinon le calque
        # dériverait de sa propre marge.
        canvas.drawImage(
            raster.image,
            pos_x - raster.anchor_x,
            pos_y - raster.anchor_y,
            paint=paint,
        )
        return
    # `save`/`restore` est obligatoire : la matrice est un état du canvas, pas un
    # argument du dessin. Sans restauration, tous les calques suivants héritent
    # de la rotation — ça ne lève pas, ça décale.
    canvas.save()
    _push_transform(
        canvas, transform, pos_x, pos_y,
        # Le même arrondi que `rasterize` : c'est la boîte réellement dessinée
        # qui porte l'ancre.
        round(layer.width / 100 * scene_w),
        round(layer.height / 100 * scene_h),
    )
    _draw_raster(canvas, raster, pos_x, pos_y, paint)
    canvas.restore()


def _draw_layer(
    canvas: skia.Canvas, layer: Layer, scene_w: float, scene_h: float,
    t: float, depth: int = 0,
) -> None:
    """Dessine UN calque : une FEUILLE (rastérisée puis posée) ou un GROUPE.

    Un seul point de décision, ici, plutôt qu'une branche à chaque niveau : la
    récursion d'un groupe dans un groupe repasse par cette même porte.
    """
    if isinstance(layer.content, GroupContent):
        _draw_group(canvas, layer, scene_w, scene_h, t, depth)
    else:
        _place(canvas, layer, scene_w, scene_h, t)


def _draw_group(
    canvas: skia.Canvas, layer: Layer, scene_w: float, scene_h: float,
    t: float, depth: int,
) -> None:
    """Compose les ENFANTS du groupe, puis atténue leur résultat d'un bloc.

    `saveLayer` redirige le dessin vers une surface hors écran ; c'est le
    `restore()` qui la recompose sur la frame avec le pinceau du groupe. Tout
    ce que les enfants tracent entre les deux est donc composé ENTRE EUX avant
    d'être atténué : c'est exactement la précomposition, et c'est ce qui
    distingue le groupe d'une simple boucle sur les enfants.

    Le `Transform` du groupe est poussé AVANT le `saveLayer`, donc les enfants
    tournent et grossissent autour du pivot du GROUPE, pas du leur : un enfant
    excentré change de position, pas seulement d'orientation.

    Sans transformation ni atténuation, le groupe se dissout — aucune surface
    hors écran n'est allouée, et la frame reste identique AU PIXEL à celle d'un
    calque seul. C'est la même porte bit-exacte que `_text_draw` sans sélecteur.
    """
    if depth > MAX_GROUP_DEPTH:
        raise ValueError(f"groupes imbriqués trop profondément (> {MAX_GROUP_DEPTH})")
    transform = transform_at(layer, t)
    if _is_identity(transform) and transform.opacity >= 1.0 and _est_neutre(layer):
        _draw_children(canvas, layer, scene_w, scene_h, t, depth)
        return
    canvas.save()
    _push_transform(
        canvas, transform, layer.x / 100 * scene_w, layer.y / 100 * scene_h,
        round(layer.width / 100 * scene_w), round(layer.height / 100 * scene_h),
    )
    # Le pinceau du GROUPE se pose sur `saveLayer` : c'est au `restore()` qu'il
    # recompose la surface hors écran sur la frame, donc une fusion ou une
    # incrustation portée par un groupe s'applique à la COMPOSITION de ses
    # enfants — et non à chacun d'eux, ce qui est précisément la différence
    # entre un groupe et une boucle.
    canvas.saveLayer(None, _pinceau(layer, transform.opacity))
    _draw_children(canvas, layer, scene_w, scene_h, t, depth)
    canvas.restore()  # recompose la surface hors écran avec le pinceau du groupe
    canvas.restore()  # rend au canvas suivant la matrice du groupe


def _draw_children(
    canvas: skia.Canvas, layer: Layer, scene_w: float, scene_h: float,
    t: float, depth: int,
) -> None:
    """Les enfants ACTIFS du groupe, lus dans l'horloge LOCALE du groupe.

    `start`/`end` d'un enfant sont RELATIFS au `start` du groupe, comme le
    `time` d'une `Keyframe` l'est déjà au `start` de son calque : déplacer le
    groupe dans le montage décale donc toute sa programmation d'un bloc. Le
    temps passé aux enfants est ramené (`t - layer.start`) une fois, ici, et
    compose tout seul sur les groupes imbriqués.
    """
    local = t - layer.start
    for child in active_layers(local, layer.content.children):
        _draw_layer(canvas, child, scene_w, scene_h, local, depth + 1)


def frame_count(scene: Scene) -> int:
    """Le nombre de frames de la scène — arrondi au plus proche, pas plafonné.

    C'est la DURÉE qui fait foi : une scène de 2,49 s à 30 i/s en rend 75 et
    non 75,7 arrondies au-dessus. Plafonner ajouterait une frame qui n'existe
    pas dans le montage, et l'encodeur annoncerait une durée plus longue que
    celle que le monteur a réglée.

    Isolé de `frames` parce que c'est le nombre que l'encodeur doit pouvoir
    annoncer et qu'un contrôle doit pouvoir comparer, sans dérouler la
    séquence : la dériver deux fois serait la deuxième chance de se tromper.
    """
    return round(scene.duration * scene.fps)


def frames(scene: Scene) -> Iterator[skia.Image]:
    """Toute la scène, une frame à la fois — `render_frame` répétée dans le temps.

    Échantillonnage au DÉBUT de la frame (`t = k / fps`) : la frame `k` montre
    l'état à l'instant `k/fps`. C'est ce qu'un monteur attend — un titre réglé
    sur 1,0 s apparaît à la frame 30 d'une séquence à 30 i/s — et ça fait
    coïncider les bornes de calques avec la grille de frames, exactement comme
    l'intervalle semi-ouvert `[start, end)` d'`active_layers`.

    GÉNÉRATEUR et non liste : une frame 1080×1920 pèse 8,3 Mo, donc 30 s
    retenues en mémoire feraient 7,4 Go. En rendant une frame à la demande, la
    mémoire ne dépend plus de la durée mais de ce que le consommateur garde —
    et l'encodeur, lui, ne garde rien.
    """
    # `finally` et non après la boucle : un consommateur qui s'arrête en cours
    # de route (une exception d'encodage, un `break`) doit lui aussi refermer
    # les décodeurs, sinon un processus ffmpeg survit au rendu. C'est le
    # parcours qui les a fait naître, c'est à lui de les enterrer.
    try:
        for k in range(frame_count(scene)):
            yield render_frame(scene, k / scene.fps)
    finally:
        ferme_tout()

