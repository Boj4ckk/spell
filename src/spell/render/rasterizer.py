"""Rastériseur — les pixels d'UN calque, sur fond transparent.

Backend Skia (le moteur de rendu de Chrome) : le texte y est tracé par le même
moteur que la preview du navigateur, et les remplissages riches (dégradés,
textures), ombres et contours multiples sont natifs — là où l'ancien moteur raster demandait
de les émuler à la main.

Le placement du calque sur la frame (`layer.x` / `layer.y`) n'est PAS ici :
c'est l'affaire du compositeur. Ce module rend une image à la taille de la
box du calque, et rien d'autre.
"""

import math
import re
from typing import Callable, Optional

import skia

from spell.contracts import typography as title_contract
from spell.io.decoder import decodeur, decodeur_image
from spell.render import text_range
from spell.render.animation import apply_tracks
from spell.render.easing import ease_range
from spell.scene import (
    Glow,
    GradientFill,
    ImageContent,
    Keyframe,
    Layer,
    Raster,
    SolidContent,
    SolidFill,
    Style,
    TextAnimator,
    TitleContent,
    Transform,
    VideoContent,
)
from spell.scene.style import Fill
from spell.text.model import Run, TextLayout
from spell.text.place import block_ink
from spell.text.place import layout as text_layout

# Interligne partagé avec la preview : l'avance entre deux baselines vaut
# `line-height × font-size` (le contrat), pas la hauteur naturelle de la fonte.
LINE_HEIGHT = title_contract.LINE_HEIGHT

# Respiration verticale de l'auto-fit, en fraction de la taille de police —
# le `TITLE_VERTICAL_MARGIN_FACTOR` de la preview. À faire remonter dans
# `title_contract` : dupliquée des deux côtés, elle finirait par diverger.
VERTICAL_MARGIN_FACTOR = 0.25


# ── couleurs ────────────────────────────────────────────────────────────────


def _rgb(color: str) -> tuple[int, int, int]:
    """``#RRGGBB`` → ``(r, g, b)``. Tolère la forme courte ``#RGB``."""
    hex_digits = color.lstrip("#")
    if len(hex_digits) == 3:
        hex_digits = "".join(c * 2 for c in hex_digits)
    return (
        int(hex_digits[0:2], 16),
        int(hex_digits[2:4], 16),
        int(hex_digits[4:6], 16),
    )


def _argb(color: str, opacity: float = 1.0) -> int:
    """Couleur hex + opacité ``0..1`` → l'entier ARGB empaqueté de Skia."""
    r, g, b = _rgb(color)
    a = round(max(0.0, min(1.0, opacity)) * 255)
    return skia.ColorSetARGB(a, r, g, b)


# ── remplissages ────────────────────────────────────────────────────────────


def _angle_to_points(
    angle_deg: float, w: int, h: int
) -> tuple[tuple[float, float], tuple[float, float]]:
    """L'axe du dégradé, traversant la box selon l'angle (comme CSS)."""
    rad = math.radians(angle_deg)
    dx, dy = math.cos(rad), math.sin(rad)
    cx, cy = w / 2, h / 2
    half = (abs(dx) * w + abs(dy) * h) / 2  # demi-longueur de la traversée
    return (cx - dx * half, cy - dy * half), (cx + dx * half, cy + dy * half)


def _paint(fill: Fill, box_w: int, box_h: int, **extra) -> skia.Paint:
    """Le pinceau pour un remplissage donné.

    ``fill`` dit la MATIÈRE (couleur unie, dégradé) ; ``extra`` dit le STYLE
    (contour ou remplissage, épaisseur, filtres) et passe tel quel au ``Paint``.
    Cette séparation est ce qui permet une seule fonction pour les quatre
    couches (fond, ombres, contours, remplissage).
    """
    paint = skia.Paint(AntiAlias=True, **extra)

    if isinstance(fill, SolidFill):
        paint.setColor(_argb(fill.color, fill.opacity))

    elif isinstance(fill, GradientFill):
        positions = [position for position, _ in fill.stops]
        colors = [_argb(color, fill.opacity) for _, color in fill.stops]
        if fill.kind == "radial":
            paint.setShader(
                skia.GradientShader.MakeRadial(
                    center=(box_w / 2, box_h / 2),
                    radius=max(box_w, box_h) / 2,
                    colors=colors,
                    positions=positions,
                )
            )
        else:
            p0, p1 = _angle_to_points(fill.angle, box_w, box_h)
            paint.setShader(
                skia.GradientShader.MakeLinear(
                    points=[p0, p1], colors=colors, positions=positions
                )
            )

    return paint


# ── pipeline d'effets ───────────────────────────────────────────────────────
#
# Une forme habillée se peint toujours dans le même ordre ; seule la forme
# tracée change (du texte, une boîte arrondie). La pipeline reçoit donc une
# fonction `draw(paint, dx, dy)` qui sait tracer la forme avec le pinceau
# qu'on lui donne — elle, ne connaît que l'ordre des couches.


Draw = Callable[..., None]


Keep = Callable[[int], bool]


def _run_blob(x: float, y: float, run: Run, keep: Keep) -> Optional[skia.TextBlob]:
    """Les glyphes d'un run retenus par `keep`, prêts à tracer.

    `drawString` est hors jeu : il remapperait le texte par la `cmap` et
    jetterait le shaping. On pousse donc les NUMÉROS DE GLYPHES déjà shapés —
    `MakeFromPosText` est le même piège, il prend du texte.

    `keep` filtre sur l'index du caractère SOURCE, ce qui permet de peindre un
    mot à part du reste de sa ligne (karaoké) sans re-mettre en page.
    """
    picked = [
        (glyph, (x + px, y + dy))
        for glyph, px, dy, cluster in zip(
            run.glyphs, run.positions, run.offsets_y, run.clusters
        )
        if keep(run.source + cluster)
    ]
    if not picked:
        return None
    builder = skia.TextBlobBuilder()
    builder.allocRunPos(run.font.skia, [g for g, _ in picked], [p for _, p in picked])
    return builder.make()


def _draw_lines(canvas: skia.Canvas, layout: TextLayout, keep: Keep) -> Draw:
    """Trace les lignes de texte à leurs positions, un blob par run.

    Les blobs sont construits une fois et retracés à chaque couche d'effet :
    la pipeline appelle `draw` cinq ou six fois pour une seule mise en page.
    """
    blobs = [
        blob
        for line in layout.lines
        for run in line.runs
        if (blob := _run_blob(line.x + run.dx, line.baseline, run, keep)) is not None
    ]

    def draw(paint: skia.Paint, dx: float = 0.0, dy: float = 0.0) -> None:
        for blob in blobs:
            canvas.drawTextBlob(blob, dx, dy, paint)

    return draw


# ── texte animé par unité ───────────────────────────────────────────────────
#
# Un animateur de texte agit sur une PORTION du texte, pas sur le calque entier :
# on passe donc d'un blob pour tout le texte à un blob par unité, chacun tracé
# avec sa propre matrice. La sélection (unités, poids) est du texte pur et vit
# dans `text_range` ; ici on ne fait que ramener une unité à ses glyphes, calculer
# son pivot (son ENCRE, pas celle du calque) et composer la matrice.


def _glyphs(layout: TextLayout) -> list[tuple[int, int, float, float, skia.Font]]:
    """Chaque glyphe tracé, en coordonnées de la boîte, avec son index SOURCE.

    L'index source (`run.source + cluster`) est la seule clé qui relie un glyphe à
    une unité de sélecteur : `Run.clusters` donne, pour chaque glyphe, le caractère
    d'origine dont il provient — la même traçabilité que le karaoké exploite.
    """
    out: list[tuple[int, int, float, float, skia.Font]] = []
    for line in layout.lines:
        for run in line.runs:
            font = run.font.skia
            for glyph, px, oy, cluster in zip(
                run.glyphs, run.positions, run.offsets_y, run.clusters
            ):
                out.append(
                    (run.source + cluster, glyph,
                     line.x + run.dx + px, line.baseline + oy, font)
                )
    return out


def _ink_center(
    members: list[tuple[int, int, float, float, skia.Font]]
) -> tuple[float, float]:
    """Le centre de l'ENCRE d'une unité — son pivot propre, jamais celui du calque.

    C'est l'« Anchor Point Grouping » d'After Effects : agrandir une lettre autour
    du centre de la BOÎTE du calque la ferait partir en orbite, tandis que chaque
    unité doit tourner et grossir autour de son propre centre d'encre. Un membre
    sans encre (un espace) ne contribue rien ; une unité vide rend (0, 0) et n'est
    de toute façon jamais relue, faute de glyphe pour la désigner.
    """
    ink = skia.Rect.MakeEmpty()
    for _, glyph, x, y, font in members:
        ink.join(font.getBounds([glyph])[0].makeOffset(x, y))
    return (ink.centerX(), ink.centerY()) if not ink.isEmpty() else (0.0, 0.0)


def _blob(members: list[tuple[int, int, float, float, skia.Font]]) -> skia.TextBlob:
    """Un `TextBlob` des glyphes donnés, une police par run.

    Un blob porte PLUSIEURS runs : une unité qui traverse un repli de police (un
    emoji dans un mot) reste donc un seul tracé, et sa matrice s'applique d'un
    bloc. On pousse les NUMÉROS DE GLYPHES déjà shapés, jamais du texte — sinon
    `cmap` remapperait et jetterait le shaping.
    """
    runs: dict[int, tuple[skia.Font, list[int], list[tuple[float, float]]]] = {}
    for _, glyph, x, y, font in members:
        _, glyphs, positions = runs.setdefault(id(font), (font, [], []))
        glyphs.append(glyph)
        positions.append((x, y))
    builder = skia.TextBlobBuilder()
    for font, glyphs, positions in runs.values():
        builder.allocRunPos(font, glyphs, positions)
    return builder.make()


def _translate(x: float, y: float) -> skia.Matrix:
    matrix = skia.Matrix()
    matrix.setTranslate(x, y)
    return matrix


def _rotate(degrees: float) -> skia.Matrix:
    matrix = skia.Matrix()
    matrix.setRotate(degrees)
    return matrix


def _scale(sx: float, sy: float) -> skia.Matrix:
    matrix = skia.Matrix()
    matrix.setScale(sx, sy)
    return matrix


def _compose(outer: skia.Matrix, inner: skia.Matrix) -> skia.Matrix:
    """`outer ∘ inner` — `inner` appliqué d'abord, puis `outer`."""
    matrix = skia.Matrix()
    matrix.setConcat(outer, inner)
    return matrix


def _unit_matrix(transform, pivot: tuple[float, float]) -> skia.Matrix:
    """La matrice d'une unité autour de SON encre : `translate(p) rot scale translate(−p)`.

    Même ordre d'opérations que la transformation d'un calque (voir
    `compositor._push_transform`) — l'échelle puis la rotation, puis `dx`/`dy` en
    dernier, donc en pixels de sortie et hors de l'échelle. Seule l'ancre change :
    c'est le pivot de l'unité, l'argument, et jamais celui de la boîte.
    """
    px, py = pivot
    matrix = _translate(transform.dx, transform.dy)
    for operation in (
        _translate(px, py), _rotate(transform.rotation),
        _scale(transform.scale_x, transform.scale_y), _translate(-px, -py),
    ):
        matrix = _compose(matrix, operation)
    return matrix


def _units_of(animator, text: str, glyphs, elapsed: float):
    """Les unités d'un animateur, et l'unité de CHAQUE glyphe (None si hors sélecteur).

    Le pivot d'une unité vient de l'ENCRE de ses membres (voir `_ink_center`) ; son
    `Transform` est la valeur animée réduite par le poids (voir `text_range`). On
    rend aussi l'affectation glyphe → unité, qui servira à les regrouper.
    """
    spans_and_weights = text_range.unit_weights(text, animator, elapsed)
    indices = text_range.glyph_units([g[0] for g in glyphs], spans_and_weights)
    values = text_range.animated_values(animator, elapsed)
    members: list[list] = [[] for _ in spans_and_weights]
    for glyph, index in zip(glyphs, indices):
        if index is not None:
            members[index].append(glyph)
    units = [
        (weight, _ink_center(mem), text_range.unit_transform(values, weight))
        for (_, weight), mem in zip(spans_and_weights, members)
    ]
    return units, indices


def _motion(key, assigns) -> tuple[skia.Matrix, float]:
    """La matrice et l'opacité d'un glyphe, composées sur son unité chez CHAQUE animateur.

    `key` = le tuple des indices d'unité (None = hors de tout sélecteur, au repos).
    Les matrices se composent dans l'ordre des animateurs, chacune autour de SON
    pivot : le second s'applique sur le résultat du premier. Les opacités, elles,
    se multiplient — deux animateurs d'opacité se cumulent au lieu de s'écraser.
    """
    matrix, opacity = skia.Matrix(), 1.0
    for index, (units, _) in zip(key, assigns):
        if index is None:
            continue
        _, pivot, transform = units[index]
        matrix = _compose(_unit_matrix(transform, pivot), matrix)
        opacity *= transform.opacity
    return matrix, opacity


def _draw_units(
    canvas: skia.Canvas, layout: TextLayout, content: TitleContent,
    elapsed: float, keep: Keep,
) -> Draw:
    """Un `Draw` par unité : chaque unité porte son propre blob et sa propre matrice.

    Les glyphes se regroupent par le tuple de leurs unités : ceux d'un même mot
    partagent la matrice du mot et se tracent d'un seul blob, quand deux caractères
    animés séparément en ont chacun le leur. La matrice est poussée à CHAQUE appel
    de `draw`, donc IDENTIQUEMENT à toutes les passes d'effet (ombre, halo, contour,
    remplissage) : l'ombre d'une lettre animée reste solidaire de sa lettre.
    """
    glyphs = [glyph for glyph in _glyphs(layout) if keep(glyph[0])]
    assigns = [_units_of(a, content.text, glyphs, elapsed) for a in content.animators]
    groups: dict[tuple, list] = {}
    for index, glyph in enumerate(glyphs):
        groups.setdefault(tuple(a[1][index] for a in assigns), []).append(glyph)
    drawn = [(_motion(key, assigns), _blob(mem)) for key, mem in groups.items()]

    def draw(paint: skia.Paint, dx: float = 0.0, dy: float = 0.0) -> None:
        alpha = paint.getAlphaf()
        for (matrix, opacity), blob in drawn:
            canvas.save()
            canvas.translate(dx, dy)
            canvas.concat(matrix)
            if opacity < 1.0:
                paint.setAlphaf(alpha * opacity)
            canvas.drawTextBlob(blob, 0, 0, paint)
            if opacity < 1.0:
                paint.setAlphaf(alpha)
            canvas.restore()

    return draw


def _text_draw(
    canvas: skia.Canvas, layout: TextLayout, content: TitleContent,
    elapsed: float, keep: Keep,
) -> Draw:
    """Le `Draw` du texte : un blob par run, ou un blob par unité dès qu'un sélecteur existe.

    Sans animateur, on rend EXACTEMENT le tracé d'avant (`_draw_lines`), pour que le
    chemin de tous les titres actuels reste identique au bit. La sélection par unité
    n'existe que lorsqu'un sélecteur la demande — c'est la porte bit-exacte.
    """
    if content.animators:
        return _draw_units(canvas, layout, content, elapsed, keep)
    return _draw_lines(canvas, layout, keep)


def _draw_rrects(
    canvas: skia.Canvas, rects: list[skia.Rect], radius: float, oval: bool = False
) -> Draw:
    """Trace des rectangles aux coins arrondis — ou des ovales —, décalés ENSEMBLE.

    Une liste et non un seul rectangle : en mode `line` le fond est une forme
    par ligne, et toutes doivent porter exactement le même décalage d'ombre que
    la forme unique du mode `box`.

    `oval` sert l'aplat rond (`SolidContent.shape == 'circle'`), et il ne
    s'ajoute pas comme une fonction nouvelle : le rayon de coin et l'ellipse
    inscrite sont le MÊME arbitrage de forme, et les séparer en deux fonctions
    aurait recopié la boucle de décalage — celle, précisément, dont dépend que
    toutes les formes d'une pile portent la même ombre. Le fond de titre
    n'argumente rien et garde donc le rectangle, au bit près.
    """

    def draw(paint: skia.Paint, dx: float = 0.0, dy: float = 0.0) -> None:
        for rect in rects:
            moved = skia.Rect.MakeXYWH(
                rect.x() + dx, rect.y() + dy, rect.width(), rect.height()
            )
            if oval:
                canvas.drawOval(moved, paint)
            else:
                canvas.drawRRect(skia.RRect.MakeRectXY(moved, radius, radius), paint)

    return draw

def _spread_stroke(spread_px: float) -> dict:
    """La dilatation d'un halo externe, portée par la GÉOMÉTRIE tracée.

    Le `spread` de Photoshop gonfle la forme AVANT de la flouter : on l'obtient
    exactement en traçant un contour d'épaisseur `2·spread` par-dessus le
    remplissage — le contour déborde de `spread` de chaque côté, dont la boîte
    grandit de `2·spread`. Un étalement nul ne rend RIEN : c'est ce qui garantit
    que le halo historique, sans étalement, reste identique au pixel.
    """
    if spread_px <= 0:
        return {}
    return {
        "Style": skia.Paint.kStrokeAndFill_Style,
        "StrokeWidth": 2 * spread_px,
        "StrokeJoin": skia.Paint.kRound_Join,
    }


def _inner_glow(blur_px: float, spread_px: float) -> skia.ImageFilter:
    """Le filtre d'un halo INTERNE : le masque inversé, flouté puis borné à la forme.

    Un halo externe floute la forme et la répand DEHORS ; un halo interne fait
    l'inverse exact : on garde la forme (le `dst` du `Xfermode`) et on lui retire
    son flou (`dst·(1 − flou)`), d'où un dégradé qui part des bords et s'éteint
    vers le centre — rien ne déborde, la forme bornant le tout. L'étalement vise
    le masque INVERSÉ : dilater l'extérieur revient à ÉRODER la forme, si bien
    que le halo mord plus loin vers le centre sans jamais sortir.
    """
    source = (
        skia.ImageFilters.Erode(spread_px, spread_px) if spread_px > 0 else None
    )
    return skia.ImageFilters.Xfermode(
        skia.BlendMode.kDstOut,
        background=None,
        foreground=skia.ImageFilters.Blur(blur_px, blur_px, input=source),
    )


def _glow_paint(glow: Glow, box_w: int, box_h: int, scene_h: int) -> skia.Paint:
    """Le pinceau d'un halo — externe ou interne, étalement compris.

    Les deux halos partagent le même principe d'étalement (dilater la forme
    avant de la flouter, jamais un simple surcroît de flou) ; seul le SENS
    change, parce que le halo interne travaille sur l'inverse de la forme.
    """
    blur_px = glow.blur / 100 * scene_h
    spread_px = glow.spread / 100 * scene_h
    if glow.kind == "inner":
        return _paint(
            glow.fill, box_w, box_h, ImageFilter=_inner_glow(blur_px, spread_px)
        )
    return _paint(
        glow.fill,
        box_w,
        box_h,
        ImageFilter=skia.ImageFilters.Blur(blur_px, blur_px),
        **_spread_stroke(spread_px),
    )


def _styled_bound(style: Style,rect: skia.Rect, box_w:int, box_h:int, scene_h: int) -> skia.Rect:
   
    bound = skia.Rect.MakeLTRB(rect.left(), rect.top(), rect.right(), rect.bottom())
    for shadow in style.shadows:
        blur_px = shadow.blur / 100 * scene_h
        paint = _paint(
            shadow.fill,
            box_w,
            box_h,
            ImageFilter=skia.ImageFilters.Blur(blur_px,blur_px)

        )
        shadow_bound = skia.Rect.MakeXYWH(
            rect.x() + shadow.dx / 100 * scene_h,
            rect.y() + shadow.dy / 100 * scene_h,
            rect.width(), rect.height(),
        )
        bound.join(paint.computeFastBounds(shadow_bound))

    for glow in style.glows:
        paint = _glow_paint(glow, box_w, box_h, scene_h)
        bound.join(paint.computeFastBounds(rect))
    for stroke in style.strokes:
        paint = _paint(
                    stroke.fill,
                    box_w,
                    box_h,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=stroke.width / 100 * scene_h,
                    StrokeJoin=skia.Paint.kRound_Join,
            )
        bound.join(paint.computeFastBounds(rect))
    return bound

def _paint_styled(
    style: Style,
    draw: Draw,
    box_w: int,
    box_h: int,
    scene_h: int,
) -> None:
    """Peint une forme avec ses effets, du fond vers l'avant.

    L'ordre suit les « layer styles » de Photoshop : ombres, halos externes,
    contours, remplissage, puis halos INTERNES. Les externes passent avant le
    remplissage — ils débordent autour de la forme — tandis que les internes le
    suivent, sans quoi le remplissage les recouvrirait entièrement : l'effet
    vit à l'intérieur de la forme, donc au-dessus d'elle.
    """
    for shadow in style.shadows:
        blur_px = shadow.blur / 100 * scene_h
        draw(
            _paint(
                shadow.fill,
                box_w,
                box_h,
                ImageFilter=skia.ImageFilters.Blur(blur_px, blur_px),
            ),
            shadow.dx / 100 * scene_h,
            shadow.dy / 100 * scene_h,
        )

    for glow in style.glows:
        if glow.kind != "inner":
            draw(_glow_paint(glow, box_w, box_h, scene_h))

    for stroke in sorted(style.strokes, key=lambda s: -s.width):
        draw(
            _paint(
                stroke.fill,
                box_w,
                box_h,
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=stroke.width / 100 * scene_h,
                StrokeJoin=skia.Paint.kRound_Join,
            )
        )

    draw(_paint(style.fill, box_w, box_h, Style=skia.Paint.kFill_Style))

    for glow in style.glows:
        if glow.kind == "inner":
            draw(_glow_paint(glow, box_w, box_h, scene_h))


# ── texte ───────────────────────────────────────────────────────────────────


def _needed_height(layout: TextLayout, font_px: float) -> float:
    """Hauteur que la boîte doit avoir pour contenir le texte (mode ``grow``).

    Même règle que l'auto-fit de la preview (`syncHeightToContent`) : la hauteur
    du bloc plus une respiration proportionnelle à la fonte, pour que le texte
    ne colle pas aux bords.
    """
    return layout.height + VERTICAL_MARGIN_FACTOR * font_px


def _align(
    content: TitleContent,
    layout: TextLayout,
    box_w: int,
    box_h: int,
) -> TextLayout:
    """Pose le bloc mis en page DANS la box, encre alignée.

    Deux axes, deux raisonnements. Horizontalement chaque ligne a sa propre
    largeur, donc son propre décalage : centrer le bloc ne centrerait pas les
    lignes. Verticalement elles sont déjà empilées par le moteur de texte, donc
    on translate le BLOC d'un seul coup.

    Le placement vertical suit les MÉTRIQUES de la fonte (`layout.height`), pas
    l'encre mesurée : l'encre dépend des lettres tapées (« SALUT » et « Salut ça »
    n'ont pas la même hauteur), ce qui ferait sauter la boîte à chaque édition.
    Le CSS `line-height` n'a pas ce défaut, et le contrat le suit.
    """
    if content.vertical_align == "top":
        dy = 0.0
    elif content.vertical_align == "bottom":
        dy = box_h - layout.height
    else:  # center
        dy = (box_h - layout.height) / 2

    for line in layout.lines:
        line.baseline += dy
        if content.horizontal_align == "left":
            line.x = -line.ink.left()
        elif content.horizontal_align == "right":
            line.x = (box_w - line.ink.width()) - line.ink.left()
        else:  # center
            line.x = (box_w - line.ink.width()) / 2 - line.ink.left()

    # L'encre du bloc n'avait pas de sens avant qu'il soit posé : on la refait.
    layout.ink = block_ink(layout)
    return layout


def _active_span(content: TitleContent, t: float) -> Optional[tuple[int, int]]:
    """L'étendue, en caractères de `content.text`, du mot actif à l'instant `t`.

    Rendu STATIQUE : à `t` donné un mot est actif ou non, il n'y a rien à
    interpoler. Les `Word` ne portent que leur texte, pas leur position : on les
    retrouve par recherche progressive dans le texte, ce qui tolère que le front
    ait joint les mots autrement que par une simple espace.
    """
    if not content.words or content.active_style is None:
        return None
    at = 0
    for word in content.words:
        found = content.text.find(word.text, at)
        if found < 0:
            continue
        at = found + len(word.text)
        if word.start <= t < word.end:
            return found, at
    return None


def _required_pad(
        content: TitleContent,
        layout: TextLayout,
        box_w: int,
        box_h: int,
        scene_h: int,
        font_px: float,
) -> int:
    bounds = _styled_bound(content.style, layout.ink,box_w,box_h,scene_h)
    if content.animators:
        # Le déplacement des animateurs élargit l'encre AVANT qu'on la compare à
        # la boîte : sans cela, une unité poussée hors de la surface s'y fait
        # rogner, et une unité entièrement sortie DISPARAÎT — sans message.
        # Pas d'animateur, pas d'élargissement : la marge de tous les titres
        # actuels reste identique au bit.
        bounds.join(_anim_bound(bounds, content.animators))
    if content.background:
        # Le débord du fond se mesure sur les formes RÉELLEMENT tracées : en
        # `block`/`line` elles suivent l'encre et peuvent sortir de la boîte du
        # calque, ce qu'une référence figée sur `box_rect` rognerait.
        for rect in _background_rects(content, layout, font_px, box_w, box_h):
            bounds.join(_styled_bound(content.background.style, rect,box_w,box_h,scene_h))
    if content.caret:
        # Le caret se pose en bout de ligne, donc hors de la boîte dès que le
        # texte la remplit : sans cette marge le curseur serait rogné au moment
        # précis où il atteint le bord. On borne la bande ENTIÈRE qu'il balaie
        # (voir `_caret_bande`), de sorte que la taille de la surface ne dépende
        # pas de l'instant rendu.
        bande = _caret_bande(layout, content.caret, font_px)
        bounds.join(_styled_bound(content.caret.style, bande, box_w, box_h, scene_h))
    return _pad_pour(bounds, box_w, box_h)


def _pad_pour(bounds: skia.Rect, box_w: int, box_h: int) -> int:
    """Le débord, en pixels entiers, dont la surface doit grandir de chaque côté.

    Partagé par le titre et par l'aplat : les deux posent la même question — de
    combien les effets sortent-ils de la boîte ? — et deux copies de l'arrondi
    finiraient par se décaler d'un pixel sans que rien ne lève.
    """
    return math.ceil(
        max(
            -bounds.left(), -bounds.top(),
            bounds.right() - box_w, bounds.bottom() - box_h, 0
            )
        )


# ── l'excursion des animateurs ──────────────────────────────────────────────
#
# La marge d'une surface se prend sur l'encre AU REPOS, mais un animateur de
# texte déplace chaque unité hors de cette encre. On borne donc l'excursion UNE
# fois, sur les keyframes, et non à chaque frame : la taille de la surface reste
# stable, donc l'ancre que le composite en reçoit aussi. Le piège est la courbe
# à DÉPASSEMENT : un Bézier dont `y` sort de `[0, 1]` franchit la keyframe
# d'arrivée, donc une borne sur le simple maximum des keyframes serait trop
# courte — et rognerait précisément les effets « pop » et « bounce ».


def _track_range(track: list[Keyframe]) -> tuple[float, float]:
    """Le ``(min, max)`` RÉEL d'une piste, dépassement des courbes compris.

    Entre deux keyframes la valeur parcourt l'intervalle de leurs valeurs, et le
    FRANCHIT quand la courbe sort de ``[0, 1]`` : l'intervalle d'un segment vient
    donc de `ease_range`, pas des seules valeurs des keyframes. Hors de la plage
    on MAINTIENT (règle de l'interpolateur), ce que les keyframes extrêmes
    couvrent déjà.
    """
    keyframes = sorted(track, key=lambda k: k.time)
    bas = haut = keyframes[0].value
    for gauche, droite in zip(keyframes, keyframes[1:]):
        bas = min(bas, gauche.value, droite.value)
        haut = max(haut, gauche.value, droite.value)
        if gauche.easing == 'hold':
            continue
        for fraction in ease_range(gauche.easing):
            valeur = gauche.value + (droite.value - gauche.value) * fraction
            bas, haut = min(bas, valeur), max(haut, valeur)
    return bas, haut


def _span(animators: list[TextAnimator], prop: str) -> tuple[float, float]:
    """L'intervalle d'une propriété, SOMMÉ sur les animateurs.

    Deux animateurs se composent : leurs translations s'additionnent, leurs
    rotations aussi, donc la somme des bornes borne la composition. Une piste
    absente ne contribue rien.
    """
    bas = haut = 0.0
    for animator in animators:
        track = animator.tracks.get(prop)
        if track:
            piste_bas, piste_haut = _track_range(track)
            bas, haut = bas + piste_bas, haut + piste_haut
    return bas, haut


def _scale_extreme(animators: list[TextAnimator], prop: str) -> float:
    """Le plus grand facteur d'échelle ABSOLU d'une propriété, 1 au minimum.

    Les échelles se MULTIPLIENT en se composant : on prend le produit des
    maxima, mais jamais moins de 1 — une réduction ne dilate pas l'encre, et la
    marge n'a pas à rétrécir.
    """
    facteur = 1.0
    for animator in animators:
        track = animator.tracks.get(prop)
        if track:
            bas, haut = _track_range(track)
            facteur *= max(1.0, abs(bas), abs(haut))
    return facteur


def _rotated_half(hw: float, hh: float, bas: float, haut: float) -> tuple[float, float]:
    """Demi-largeur et demi-hauteur de l'encre tournée sur ``[bas, haut]`` degrés.

    L'emprise d'un rectangle ``2hw × 2hh`` tourné de ``θ`` vaut
    ``|cos θ|·hw + |sin θ|·hh`` en largeur, et son symétrique en hauteur. Sur une
    plage d'angles, le maximum tombe à une borne ou à l'angle critique
    ``atan(hh/hw)`` (modulo 180°) : on évalue ces candidats, sans échantillonner.
    """
    if bas > haut:
        bas, haut = haut, bas
    if haut - bas >= 90.0:
        # La plage couvre le demi-tour : la demi-diagonale majore les deux axes.
        diagonale = math.hypot(hw, hh)
        return diagonale, diagonale
    candidats = [bas, haut]
    for critique in (math.degrees(math.atan2(hh, hw)), math.degrees(math.atan2(hw, hh))):
        saut = math.floor((bas - critique) / 180.0)
        for angle in (critique + saut * 180.0, critique + (saut + 1) * 180.0):
            if bas <= angle <= haut:
                candidats.append(angle)
    largeurs = [
        abs(math.cos(math.radians(a))) * hw + abs(math.sin(math.radians(a))) * hh
        for a in candidats
    ]
    hauteurs = [
        abs(math.sin(math.radians(a))) * hw + abs(math.cos(math.radians(a))) * hh
        for a in candidats
    ]
    return max(largeurs), max(hauteurs)


def _anim_bound(ink: skia.Rect, animators: list[TextAnimator]) -> skia.Rect:
    """L'encre élargie de l'excursion des animateurs, bornée une fois pour toutes.

    ``dx``/``dy`` déplacent l'encre ; l'échelle et la rotation la DILATENT autour
    de son centre, autant que les translations la déplacent. On rend le rectangle
    qui contient l'encre à TOUTES les valeurs prises sur la durée — dépassements
    de courbe compris — et c'est lui qu'on joint à la borne de style.
    """
    cx, cy = ink.centerX(), ink.centerY()
    demi_largeur, demi_hauteur = _rotated_half(
        ink.width() / 2 * _scale_extreme(animators, "scale_x"),
        ink.height() / 2 * _scale_extreme(animators, "scale_y"),
        *_span(animators, "rotation"),
    )
    dx_bas, dx_haut = _span(animators, "dx")
    dy_bas, dy_haut = _span(animators, "dy")
    return skia.Rect.MakeLTRB(
        cx - demi_largeur + min(dx_bas, 0.0),
        cy - demi_hauteur + min(dy_bas, 0.0),
        cx + demi_largeur + max(dx_haut, 0.0),
        cy + demi_hauteur + max(dy_haut, 0.0),
    )



def _grow(rect: skia.Rect, pad_x: float, pad_y: float) -> skia.Rect:
    """Élargit une boîte d'encre du padding demandé — sur ses QUATRE côtés.

    `MakeLTRB` et non `MakeXYWH` : on part des bords de l'encre, pas d'une
    origine, et les deux côtés opposés doivent grandir du même `pad`.
    """
    return skia.Rect.MakeLTRB(
        rect.left() - pad_x,
        rect.top() - pad_y,
        rect.right() + pad_x,
        rect.bottom() + pad_y,
    )


def _inks(layout: TextLayout, mode: str) -> list[skia.Rect]:
    """Les boîtes d'encre à habiller, dans les coordonnées de la boîte du calque.

    `block` rend l'encre du bloc entier — déjà recalculée par l'alignement ;
    `line` rend celle de chaque ligne, ramenée à sa position courante par
    `line.x`/`line.baseline`. C'est ce découpage qui donne une forme par ligne
    là où le bloc n'en donne qu'une.
    """
    if mode == "block":
        return [layout.ink]
    return [line.ink.makeOffset(line.x, line.baseline) for line in layout.lines]


def _dernier_mot(text: str) -> Optional[tuple[int, int]]:
    """L'étendue, en index de CARACTÈRES de `text`, du dernier mot — ou None.

    L'index source est la clé qui relie une étendue aux glyphes (`_glyphs` donne
    l'index de chaque glyphe), donc on découpe sur le TEXTE et non sur la mise en
    page : le dernier mot reste ce qu'il est, qu'il tombe seul ou après un repli.
    """
    dernier = None
    for rencontre in re.finditer(r"\S+", text):
        dernier = rencontre
    return (dernier.start(), dernier.end()) if dernier else None


def _queue_ink(layout: TextLayout, text: str) -> skia.Rect:
    """L'encre du DERNIER mot de `text`, dans les coordonnées de la boîte.

    Même formule d'encre que `_ink_center` (les bornes de glyphe posées à leur
    position de plume), réunies en un rectangle au lieu d'un centre : c'est ce
    rectangle que la pastille `word` épouse. Vide quand le dernier mot n'a pas de
    glyphe (texte fait d'espaces), d'où l'absence de forme côté fond.
    """
    span = _dernier_mot(text)
    ink = skia.Rect.MakeEmpty()
    if span is None:
        return ink
    for index, glyph, x, y, font in _glyphs(layout):
        if span[0] <= index < span[1]:
            ink.join(font.getBounds([glyph])[0].makeOffset(x, y))
    return ink


def _background_rects(
    content: TitleContent,
    layout: TextLayout,
    font_px: float,
    box_w: int,
    box_h: int,
) -> list[skia.Rect]:
    """Les formes que le fond remplit, selon son mode et l'encre du texte.

    `box` garde la boîte entière, de bord à bord : c'est lui qui sert de décor
    plein cadre, texte ou pas (`backdrop`, `cadre`), donc il ne regarde jamais
    l'encre. `block` et `line` épousent l'encre ; quand il n'y en a AUCUNE —
    texte vide, ou fait d'espaces sans glyphe — la boîte du calque trahirait la
    promesse du mode et une forme de largeur nulle serait un artefact : on ne
    trace RIEN. C'est la règle de `clone` au web, qui ne pose pas de fragment
    pour une ligne sans contenu ; un décor plein cadre reste à portée en `box`.

    `word` ne regarde que le DERNIER mot : c'est la pastille du sous-titre
    mot-à-mot, posée sur le mot qui vient d'apparaître — la preview la met sur
    le `<span>` qui rebondit, jamais sur ses voisins.
    """
    background = content.background
    if background.mode == "box":
        return [skia.Rect.MakeWH(box_w, box_h)]
    pad_x, pad_y = background.pad_x * font_px, background.pad_y * font_px
    if background.mode == "word":
        ink = _queue_ink(layout, content.text)
        return [] if ink.isEmpty() else [_grow(ink, pad_x, pad_y)]
    return [
        _grow(ink, pad_x, pad_y)
        for ink in _inks(layout, background.mode)
        if not ink.isEmpty()
    ]


def _in_span(span: Optional[tuple[int, int]], index: int) -> bool:
    return span is not None and span[0] <= index < span[1]


def _rasterize_title(
    content: TitleContent,
    box_w: int,
    box_h: int,
    scene_h: int,
    t: float,
    layer_start: float,
) -> Raster:
    """Dessine le texte du calque dans une image RGBA de ``box_w × box_h``.

    Les effets sont peints en couches, du fond vers l'avant (modèle des « layer
    styles » de Photoshop / After Effects) : ce qui est tracé en dernier passe
    au-dessus. Chaque couche reste visible malgré la superposition parce que
    son décalage (ombres), son étalement (glows) ou son épaisseur (contours) la
    fait dépasser des suivantes — d'où les contours triés du plus épais au plus
    fin.

    `t` est le temps ABSOLU de la scène : le karaoké le lit tel quel (ses `Word`
    portent des instants absolus), tandis que les animateurs de texte le ramènent
    à l'horloge du calque (`t - layer_start`), comme toute `Animation`.
    """
    font_px = content.font_size / 100 * scene_h
    elapsed = t - layer_start

    # `point` = le « point text » de Photoshop : pas de césure douce, la boîte
    # se dimensionne sur le texte. `box` = le « paragraph text », la largeur de
    # la boîte contraint la césure.
    point = content.box_mode == "point"
    layout = text_layout(
        content.text,
        content.font_id,
        font_px,
        math.inf if point else box_w,
        LINE_HEIGHT * font_px,
        content.word_break,
    )

    if point:
        box_w = max(box_w, math.ceil(max(line.width for line in layout.lines)))
    if point or content.overflow == "grow":
        # Arrondi au pixel SUPÉRIEUR : tronquer rognerait la dernière ligne.
        box_h = max(box_h, math.ceil(_needed_height(layout, font_px)))

    _align(content, layout, box_w, box_h)
    pad = _required_pad(content,layout,box_w,box_h,scene_h,font_px)
    surface = skia.Surface(box_w + 2 * pad, box_h + 2 * pad)
    canvas = surface.getCanvas()
    canvas.translate(pad,pad)
    canvas.clear(skia.Color4f.kTransparent)


    if content.overflow == "clip":
        # Tout ce qui suit est borné à la boîte. Les ombres et halos qui
        # dépassaient légitimement sont coupés eux aussi : c'est le contrat du
        # mode, la boîte fait office de cadre.
        canvas.clipRect(skia.Rect(0, 0, box_w, box_h))


  

    # La boîte d'abord — elle est derrière le texte — puis le texte. Les deux
    # passent par la même pipeline d'effets, seule la forme tracée diffère.
    if content.background:
        radius = content.background.radius * font_px
        _paint_styled(
            content.background.style,
            _draw_rrects(
                canvas,
                _background_rects(content, layout, font_px, box_w, box_h),
                radius,
            ),
            box_w,
            box_h,
            scene_h,
        )

    # Karaoké : le mot actif est peint APRÈS les autres et avec son propre
    # style, donc ses effets passent par-dessus ses voisins — c'est ce qu'on
    # veut d'un mot mis en avant. Hors karaoké, `span` est None et la première
    # passe prend tous les glyphes.
    span = _active_span(content, t)
    _paint_styled(
        content.style,
        _text_draw(canvas, layout, content, elapsed, lambda i: not _in_span(span, i)),
        box_w,
        box_h,
        scene_h,
    )
    if span:
        _paint_styled(
            content.active_style,
            _text_draw(canvas, layout, content, elapsed, lambda i: _in_span(span, i)),
            box_w,
            box_h,
            scene_h,
        )

    if content.caret:
        # APRÈS le texte, donc par-dessus : un curseur est au-dessus de ce qu'il
        # écrit, et un bloc plein doit pouvoir recouvrir le caractère à venir.
        unite, transform = _caret_state(content, elapsed)
        x, baseline = _caret_ancre(layout, content.text, content.caret, unite)
        _paint_styled(
            content.caret.style,
            _caret_draw(
                canvas, _caret_rect(x, baseline, content.caret, font_px), transform
            ),
            box_w, box_h, scene_h,
        )

    return Raster(
        surface.makeImageSnapshot(),
        pad,
        pad
    )


# ── le caret ────────────────────────────────────────────────────────────────
#
# Ce qui manquait au curseur de machine à écrire n'était PAS un `blink_hz` : le
# clignotement est de l'animation, et le modèle en a déjà une. Ce qui manquait
# était le TRAIT, posé à la frontière du texte franchi. Le reste — où est cette
# frontière, de combien le curseur avance quand elle bouge — est du texte pur et
# vit dans `text_range` ; ici on ne fait que la traduire en pixels, parce que
# seul ce module connaît les glyphes.


def _caret_ancre(layout: TextLayout, text: str, caret, unite: int):
    """Le point `(x, baseline)` de la frontière, en coordonnées de la boîte.

    On cherche le PREMIER glyphe dont le caractère source atteint la frontière :
    sa position de plume EST l'avance du texte franchi, par construction de la
    mise en page. Chercher l'égalité stricte serait fragile — une ligature ou une
    grappe de graphèmes couvre plusieurs caractères d'un seul glyphe, et la
    frontière peut tomber au milieu.

    Quand aucun glyphe ne l'atteint, le caret est APRÈS le dernier : sa position
    est l'avance de la dernière ligne (`line.x + line.width`), la seule mesure qui
    la donne — aucun glyphe ne désigne cet endroit.
    """
    ch = text_range.caret_char(text, caret.unit, unite)
    if ch is not None:
        for line in layout.lines:
            for run in line.runs:
                for px, cluster in zip(run.positions, run.clusters):
                    if run.source + cluster >= ch:
                        return line.x + run.dx + px, line.baseline
    if not layout.lines:
        return 0.0, 0.0
    derniere = layout.lines[-1]
    return derniere.x + derniere.width, derniere.baseline


def _caret_rect(x: float, baseline: float, caret, font_px: float) -> skia.Rect:
    """La boîte du trait : son bord GAUCHE sur la frontière, dressée sur la ligne de base.

    Le bord gauche et non le centre : le caret occupe alors exactement la place
    que l'unité suivante va prendre, ce qui est la sémantique du bloc plein des
    terminaux et rend `width` lisible (0,6 em couvre le caractère à venir). Un
    caret centré sur la frontière se chevaucherait avec le texte déjà posé.

    `width` et `height` sont en EM, comme les paddings de `Background` : le trait
    suit la police, jamais la définition de sortie.
    """
    hauteur = caret.height * font_px
    return skia.Rect.MakeXYWH(x, baseline - hauteur, caret.width * font_px, hauteur)


def _caret_draw(canvas: skia.Canvas, rect: skia.Rect, transform) -> Draw:
    """Le `Draw` du caret, sa propre animation comprise.

    Le `Transform` vient de l'`Animation` du caret et de nulle part ailleurs :
    c'est ce qui permet de faire CLIGNOTER le curseur sans éteindre le texte, là
    où animer `Layer.transform.opacity` les emporterait tous les deux. La matrice
    se compose autour du centre du caret, comme une unité de texte tourne autour
    de sa propre encre (`_unit_matrix`), et l'opacité module le pinceau à chaque
    passe d'effet — ombre, halo, contour, remplissage —, donc l'ombre du curseur
    s'éteint avec lui.
    """
    matrix = _unit_matrix(transform, (rect.centerX(), rect.centerY()))

    def draw(paint: skia.Paint, dx: float = 0.0, dy: float = 0.0) -> None:
        alpha = paint.getAlphaf()
        canvas.save()
        canvas.translate(dx, dy)
        canvas.concat(matrix)
        paint.setAlphaf(alpha * transform.opacity)
        canvas.drawRect(rect, paint)
        paint.setAlphaf(alpha)
        canvas.restore()

    return draw


def _caret_state(content: TitleContent, elapsed: float):
    """L'état du caret à l'instant rendu : `(unité franchie, Transform)`.

    Appelé par le rastériseur ET par la clé du cache — le MÊME appel, comme
    `_active_span` pour le mot actif du karaoké et `index_for` pour l'index d'une
    image animée. C'est la seule façon de garantir qu'une image mise en cache ne
    puisse pas survivre au déplacement du curseur : un caret qui bouge sans
    changer la clé serait servi périmé, et ça ne lèverait jamais.

    L'unité FRANCHIE plutôt que la fraction brute : le caret snappe, donc deux
    fractions voisines donnent les mêmes pixels et doivent partager la clé.
    """
    caret = content.caret
    position = text_range.caret_position(caret, elapsed)
    return (
        text_range.caret_unit(content.text, caret.unit, position),
        apply_tracks(Transform(), caret.animation, elapsed),
    )


def _caret_bande(layout: TextLayout, caret, font_px: float) -> skia.Rect:
    """TOUTES les positions que le caret peut prendre, réunies en un rectangle.

    Le débord d'une surface doit être STABLE dans le temps : calculé sur la
    position du caret à l'instant rendu, il changerait à chaque frame et ferait
    respirer la taille de l'image rastérisée. On borne donc la BANDE que le
    curseur balaie — de l'origine de chaque ligne jusqu'à son avance, plus la
    largeur du trait —, ce qui ne dépend que de la mise en page.
    """
    bande = skia.Rect.MakeEmpty()
    for line in layout.lines:
        bande.join(
            _caret_rect(line.x + line.width, line.baseline, caret, font_px)
        )
        bande.join(_caret_rect(line.x, line.baseline, caret, font_px))
    return bande


# ── l'aplat ─────────────────────────────────────────────────────────────────


def _rasterize_solid(content, box_w: int, box_h: int, scene_h: int) -> Raster:
    """La boîte du calque, remplie et habillée — rectangle ou ellipse inscrite.

    Aucune mise en page, aucun temps : un aplat est la plus simple des formes, et
    tout ce qui le rend intéressant est déjà dans `Style` — d'où la réutilisation
    stricte de `_paint_styled`, la même pipeline d'effets que le texte et que le
    fond de titre. Un dégradé plein cadre, un cartouche cerné et ombré, une
    vignette radiale sombre : rien de tout cela ne demande une ligne de plus ici.
    """
    rect = skia.Rect.MakeWH(box_w, box_h)
    pad = _pad_pour(
        _styled_bound(content.style, rect, box_w, box_h, scene_h),
        box_w, box_h,
    )
    surface = skia.Surface(box_w + 2 * pad, box_h + 2 * pad)
    canvas = surface.getCanvas()
    canvas.translate(pad, pad)
    canvas.clear(skia.Color4f.kTransparent)
    _paint_styled(
        content.style,
        _draw_rrects(
            canvas, [rect], content.radius / 100 * scene_h,
            content.shape == "circle",
        ),
        box_w, box_h, scene_h,
    )
    return Raster(surface.makeImageSnapshot(), pad, pad)


# ── vidéo ───────────────────────────────────────────────────────────────────

# Linéaire ici, alors que le composite garde son cubique (`compositor.SAMPLING`) :
# le même noyau n'a pas le même rapport qualité/prix sur les deux natures
# d'image, et c'est cette ASYMÉTRIE qui tranche, pas une préférence générale.
#
# Le rééchantillonnage vidéo était le poste de coût dominant du rendu, et de
# loin : mesuré sur un `cover` 1920×1080 → 1080×1920, l'agrandissement cubique
# prend 38,9 ms/frame quand le linéaire en prend 6,2, pour un décodage qui n'en
# prend que 8,1. Sur la scène complète — vidéo réelle en `cover` plus un
# titre — on passe ainsi de 71 à 39 ms/frame, soit 45 % de moins.
#
# Ce que ces 33 ms achetaient, mesuré par réduction puis réagrandissement ×1,78
# avec PSNR contre l'original : +0,24 dB sur une frame vidéo réelle, contre
# +0,72 dB sur un titre composé. Le cubique rapporte donc 3× plus sur du TEXTE
# que sur de la VIDÉO, et la raison est dans le contenu : un titre rastérisé a
# des arêtes mathématiquement exactes que le cubique restaure, alors qu'une
# frame H.264 a déjà perdu son détail fin (chrominance stockée au quart de la
# résolution, hautes fréquences quantifiées) — ce que le cubique y rehausse
# inclut donc les artefacts du codec. Sous 0,5 dB rien ne se distingue sur une
# image fixe, et il s'agit ici de vidéo en mouvement.
#
# `skia.SamplingOptions()` tout court ne ferait PAS l'affaire : son défaut est
# `kNearest`, qui escalierait les bords. Le linéaire se demande explicitement.
# Les deux colonnes de chiffres se rejouent avec `sampling_measures.py`.
SAMPLING_VIDEO = skia.SamplingOptions(skia.FilterMode.kLinear)


def _cadre_centre(
    aspect_w: float, aspect_h: float, box_w: float, box_h: float
) -> skia.Rect:
    """Le plus grand rectangle de rapport `aspect_w:aspect_h` centré dans la boîte.

    Une seule fonction sert `cover` et `contain` parce que les deux posent la
    MÊME question dans deux sens : `cover` réduit la SOURCE au rapport de la
    boîte (ce qui rogne), `contain` réduit la DESTINATION au rapport de la
    source (ce qui laisse des bandes).
    """
    facteur = min(box_w / aspect_w, box_h / aspect_h)
    largeur, hauteur = aspect_w * facteur, aspect_h * facteur
    return skia.Rect.MakeXYWH(
        (box_w - largeur) / 2, (box_h - hauteur) / 2, largeur, hauteur
    )


def _cadrage(
    fit: str, region: skia.Rect, box_w: int, box_h: int
) -> tuple[skia.Rect, skia.Rect]:
    """Le rectangle LU dans la source et le rectangle PEINT dans la boîte.

    `region` est DÉJÀ la zone choisie (ou l'image entière). On la CADRE ensuite,
    jamais l'inverse : cadrer d'abord sur l'image entière puis chercher la zone
    dans le résultat appliquerait le recadrage au mauvais endroit dès que leurs
    rapports d'aspect diffèrent, et la boîte montrerait un bout de la zone
    voisine — un défaut qui ne lève pas.
    """
    larg, haut = region.width(), region.height()
    boite = skia.Rect.MakeWH(box_w, box_h)
    if fit == "cover":
        # Le plus grand cadre au rapport de la BOÎTE posé DANS la zone, ramené
        # à l'origine de l'image par la sienne : c'est ce décalage qui manque
        # quand la zone ne commence pas à (0, 0).
        crop = _cadre_centre(box_w, box_h, larg, haut)
        crop.offset(region.left(), region.top())
        return crop, boite
    if fit == "contain":
        return region, _cadre_centre(larg, haut, box_w, box_h)
    if fit == "stretch":
        return region, boite
    raise NotImplementedError(f"fit non géré: {fit}")


def _source_region(content: VideoContent, image: skia.Image) -> skia.Rect:
    """Le rectangle de la source LU par le calque, en pixels de l'image.

    Sans zone déclarée, c'est l'image ENTIÈRE : `MakeWH` pose exactement les
    bornes de l'image, donc le cadrage d'avant la zone retrouve ses pixels au
    bit. Avec une zone, les pourcentages sont projetés sur l'image DÉCODÉE —
    c'est la définition de la source qui sert d'unité, pas celle de la sortie.
    """
    zone = content.source_zone
    if zone is None:
        return skia.Rect.MakeWH(image.width(), image.height())
    return skia.Rect.MakeXYWH(
        zone.x / 100 * image.width(),
        zone.y / 100 * image.height(),
        zone.width / 100 * image.width(),
        zone.height / 100 * image.height(),
    )


def _pose_directe(image: skia.Image, src: skia.Rect, box_w: int, box_h: int) -> bool:
    """Vrai quand la boîte est la source, pixel pour pixel.

    Alors on rend l'image décodée TELLE QUELLE, sans surface intermédiaire :
    faire un aller-retour par `drawImageRect` à l'échelle 1 ferait quand même
    passer les pixels par le rééchantillonneur, et l'égalité au bit avec une
    extraction directe d'ffmpeg — le seul contrôle qui prouve qu'on ne convertit
    rien — serait perdue pour rien.
    """
    return (
        box_w == image.width()
        and box_h == image.height()
        and (src.left(), src.top()) == (0.0, 0.0)
        and (src.width(), src.height()) == (float(box_w), float(box_h))
    )


def _ajuste(
    image: skia.Image,
    region: skia.Rect,
    fit: str,
    shape: Optional[str],
    box_w: int,
    box_h: int,
) -> Raster:
    """Pose une image ajustée à la boîte — le corps commun du calque image.

    Le chemin de la vidéo et celui de l'image DIFFÈRENT sur tout ce qui précède
    l'image obtenue (d'où vient la frame, quelle zone est lue) et COÏNCIDENT sur
    tout ce qui suit (cadrage, découpe circulaire, pose directe). Ce corps est
    donc le tronc commun : le factoriser n'est pas une économie de lignes, c'est
    ce qui garantit que les deux natures ne divergeront jamais sur la géométrie.
    """
    src, dst = _cadrage(fit, region, box_w, box_h)
    rond = shape == "circle"
    if not rond and _pose_directe(image, src, box_w, box_h):
        return Raster(image, 0, 0)

    surface = skia.Surface(box_w, box_h)
    canvas = surface.getCanvas()
    # Transparent et non noir : en `contain` les bandes ne sont pas de l'image,
    # et c'est au composite de décider ce qu'on voit à travers — un calque posé
    # sur un autre doit le laisser paraître dans ses bandes.
    canvas.clear(skia.Color4f.kTransparent)
    if rond:
        # Caméra flottante, ou sticker rond : l'ellipse inscrite dans la boîte.
        # Le chemin est posé AVANT le dessin — clipser après ne retirerait rien,
        # et le coin laissé plein recouvrirait le fond sous une pastille carrée.
        # Le masque est une découpe du CONTENU : c'est pour lui seul qu'on
        # renonce à la pose directe, qui rendrait l'image décodée sans surface
        # où poser le chemin.
        chemin = skia.Path()
        chemin.addOval(skia.Rect.MakeWH(box_w, box_h))
        canvas.save()
        canvas.clipPath(chemin, True)
    canvas.drawImageRect(image, src, dst, SAMPLING_VIDEO)
    if rond:
        canvas.restore()
    return Raster(surface.makeImageSnapshot(), 0, 0)


def _rasterize_video(
    content: VideoContent, box_w: int, box_h: int, t: float, layer_start: float
) -> Raster:
    """La frame de la source visible à l'instant `t`, ajustée à la boîte.

    Le calcul du temps est la seule arithmétique qui compte ici : un calque
    actif depuis `layer_start` montre la source à `source_start + (t -
    layer_start)`. Passer `t` brut serait juste tant que le montage commence à
    zéro et faux au premier calque déplacé.
    """
    image = decodeur(content.path).image_at(
        content.source_start + (t - layer_start)
    )
    region = _source_region(content, image)
    return _ajuste(image, region, content.fit, content.shape, box_w, box_h)


def _rasterize_image(
    content: ImageContent, box_w: int, box_h: int, t: float, layer_start: float
) -> Raster:
    """L'image (fixe ou animée) visible à l'instant `t`, ajustée à la boîte.

    Deux horloges se raccordent ici. Le décodeur raisonne en temps de SOURCE
    (`index_at`, `image_at`), le montage en temps de scène : c'est `index_for`
    qui fait le pont, en repliant le temps écoulé depuis l'ouverture du calque
    sur un tour (`loop`) ou en le figeant (`hold`). La région lue est l'image
    ENTIÈRE : une image n'a pas de `source_zone`, c'est un fichier, pas une
    source à cadrer.
    """
    decodeur_image_ouvert = decodeur_image(content.path)
    image = decodeur_image_ouvert.image_for(t - layer_start, content.loop)
    region = skia.Rect.MakeWH(image.width(), image.height())
    return _ajuste(image, region, content.fit, content.shape, box_w, box_h)


def rasterize(
    layer: Layer, scene_w: int, scene_h: int, t: float = 0.0, scale: float = 1.0
) -> Raster:
    """Les pixels d'un calque, sur fond transparent, à la taille de sa box.

    La géométrie du calque est en % de la sortie : les dimensions de la scène
    servent d'unité de conversion (la police suit la HAUTEUR, comme le `cqh`
    de la preview).

    `t` ne sert qu'au karaoké : le rendu reste STATIQUE par frame, c'est le
    mot actif à cet instant qui change, pas une interpolation.

    `scale` est là pour la NETTETÉ : agrandir une image rastérisée ramollit le
    texte, parce que Skia rééchantillonne des pixels au lieu de retracer les
    contours. Un calque qu'on sait grossir doit donc être dessiné dense dès le
    départ. Rastériser à `scale`, c'est rastériser comme si la scène était
    `scale` fois plus grande : tout étant déjà en % de la scène, cette seule
    multiplication à l'entrée emporte la boîte, la police, l'épaisseur des
    contours et le rayon des flous — d'où l'absence de `* scale` dans le corps.
    """
    scene_w = round(scene_w * scale)
    scene_h = round(scene_h * scale)
    box_w = round(layer.width / 100 * scene_w)
    box_h = round(layer.height / 100 * scene_h)

    if isinstance(layer.content, TitleContent):
        raster = _rasterize_title(layer.content, box_w, box_h, scene_h, t, layer.start)
    elif isinstance(layer.content, VideoContent):
        raster = _rasterize_video(layer.content, box_w, box_h, t, layer.start)
    elif isinstance(layer.content, ImageContent):
        raster = _rasterize_image(layer.content, box_w, box_h, t, layer.start)
    elif isinstance(layer.content, SolidContent):
        raster = _rasterize_solid(layer.content, box_w, box_h, scene_h)
    else:
        raise NotImplementedError(f"kind non géré: {layer.kind}")

    # Le composite ne peut pas deviner la densité : on l'estampille, à lui
    # de rediviser pour que la taille à l'écran ne dépende pas de `scale`.
    raster.scale = scale
    return raster
