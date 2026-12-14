"""`title` : un titre stylé en un appel — le calque `title` et son contenu.

Le helper ne fait que REMPLIR les champs du cœur : tout ce qu'il rend se monte
à la main avec `Layer`, `TitleContent`, `Style`, `Stroke`, `Glow`, `Background`.
"""

from spell.contracts.title_anim import TITLE_ANIM, TitleAnimationSpec, frame_state
from spell.scene import (
    Animation,
    Background,
    Glow,
    Keyframe,
    Layer,
    RangeSelector,
    SolidFill,
    Stroke,
    Style,
    TextAnimator,
    TitleContent,
)

from ._grille import grille

ANIMATIONS = ("bounce", "fade", "slide", "typewriter")

# Ce que chaque propriété fait quand deux animations visent la même : les
# échelles et l'opacité se MULTIPLIENT, les déplacements s'ADDITIONNENT — la
# composition de `frame_state` (aperçu de l'éditeur et rendu l'appliquent ainsi).
_MULTIPLICATIF = ("scale_x", "scale_y", "opacity")


def _fusion(a: Animation | None, b: Animation | None) -> Animation | None:
    """Compose deux `Animation` cuites sur la même grille ; lève si elles divergent."""
    if a is None or b is None:
        return a or b
    pistes = {p: list(k) for p, k in a.tracks.items()}
    for prop, kb in b.tracks.items():
        ka = pistes.get(prop)
        if ka is None:
            pistes[prop] = list(kb)
            continue
        if [k.time for k in ka] != [k.time for k in kb]:
            raise ValueError(
                f"`animation` et `effect` n'ont pas les mêmes instants sur `{prop}` : "
                "cuire les deux avec le même fps et la même fenêtre start/end"
            )
        op = (lambda u, v: u * v) if prop in _MULTIPLICATIF else (lambda u, v: u + v)
        pistes[prop] = [Keyframe(x.time, op(x.value, y.value)) for x, y in zip(ka, kb)]
    return Animation(tracks=pistes)  # type: ignore[arg-type]


def _animer(
    nom: str, text: str, start: float, end: float, fps: float,
    ms: float | None, at: tuple[float, float, float, float],
    scene_size: tuple[float, float] | None,
) -> tuple[Animation | None, list[TextAnimator]]:
    """Traduit un nom d'animation d'ENTRÉE en keyframes (via `contracts.title_anim`).

    On appelle `frame_state`, la fonction de vérité partagée avec le front, une
    fois par frame. `dx` y est en FRACTIONS de la largeur de la boîte du titre ;
    `Transform.dx` est en PIXELS, d'où `scene_size` pour `slide`.
    """
    if nom not in ANIMATIONS:
        raise ValueError(f"animation inconnue {nom!r} ; attendu l'une de {ANIMATIONS}")
    if nom == "slide" and scene_size is None:
        raise ValueError("`slide` bouge en pixels : `scene_size=(largeur, hauteur)` en PIXELS est requis")
    ms = TITLE_ANIM["defaultInMs"] if ms is None else ms
    spec = TitleAnimationSpec(in_kind=nom, in_duration_ms=ms)
    duree = end - start
    points = grille(start, end, fps)
    etats = [frame_state(spec, None, 0.0, len(text), duree, rel) for _k, rel in points]
    # etat = (reveal_chars, cursor_on, opacity, scale, dx_fraction, dy_fraction)
    if nom == "typewriter":
        # Un `Transform` ne sait pas révéler des caractères, un animateur de texte
        # si : le sélecteur `char` cache (opacité 0) les unités dont le centre est
        # au-delà de `start`, et `start` avance avec le nombre de caractères révélés.
        n = max(1, len(text))
        revele = [Keyframe(rel, (e[0] if e[0] is not None else len(text)) / n)
                  for (_k, rel), e in zip(points, etats)]
        animateur = TextAnimator(
            selector=RangeSelector(unit="char", shape="square", start=revele),
            tracks={"opacity": [Keyframe(0.0, 0.0)]},
        )
        return None, [animateur]
    largeur_px = at[2] / 100.0 * scene_size[0] if scene_size else 0.0
    series = {
        "opacity": [e[2] for e in etats],
        "scale_x": [e[3] for e in etats],
        "scale_y": [e[3] for e in etats],
        "dx": [e[4] * largeur_px for e in etats],
    }
    pistes = {
        prop: [Keyframe(rel, v) for (_k, rel), v in zip(points, vals)]
        for prop, vals in series.items()
        if any(v != vals[0] for v in vals)
    }
    return (Animation(tracks=pistes) if pistes else None), []  # type: ignore[arg-type]


def title(
    text: str,
    *,
    at: tuple[float, float, float, float],
    size: float,
    font: str,
    end: float,
    color: str = "#FFFFFF",
    stroke: float = 0.0,
    stroke_color: str = "#000000",
    glow: float = 0.0,
    glow_color: str | None = None,
    background: str | Background | None = None,
    align: str = "center",
    start: float = 0.0,
    z: int = 0,
    animation: str | None = None,
    animation_ms: float | None = None,
    effect: Animation | None = None,
    fps: float | None = None,
    scene_size: tuple[float, float] | None = None,
    id: str = "title",
) -> Layer:
    """Un calque `title` : `text` dans la boîte `at`, habillé.

    GÉOMÉTRIE — l'unité de chaque paramètre :
      - `at` = (x, y, largeur, hauteur) de la boîte, chacun en POURCENTAGE de la
        scène (largeur pour x et largeur, hauteur pour y et hauteur) ;
      - `size` : taille de police, en POURCENTAGE de la HAUTEUR de la scène ;
      - `stroke` : épaisseur du contour, en POURCENTAGE de la HAUTEUR (0 = aucun) ;
      - `glow` : flou du halo extérieur, en POURCENTAGE de la HAUTEUR (0 = aucun) ;
      - `scene_size` : (largeur, hauteur) de la scène en PIXELS — requis par
        `animation="slide"` seulement, dont le déplacement est en pixels ;
      - `start`, `end` : secondes de scène ; `animation_ms` : millisecondes.

    HABILLAGE : `font` est un identifiant résolu dans le dossier de polices
    (`SPELL_FONTS_DIR`) ; `color`, `stroke_color`, `glow_color` (défaut : `color`)
    sont des couleurs `"#RRGGBB"` ; `background` est une couleur (une
    `Background` du cœur, aux réglages par défaut du cœur) ou une `Background`
    déjà montée ; `align` : `'left'`, `'center'` ou `'right'` (horizontal).

    ANIMATION : `animation` est l'un de `"bounce"`, `"fade"`, `"slide"`,
    `"typewriter"` (entrée, `animation_ms` de durée, 400 par défaut) ; elle est
    cuite UNE keyframe par frame et exige `fps`. `effect` est une `Animation`
    déjà cuite (`zoom_punch(...)`, `shake(...)`) ; avec `animation`, les deux se
    composent (échelles multipliées, déplacements additionnés) et doivent avoir
    été cuits sur la même fenêtre et le même `fps`. `typewriter` révèle les
    caractères par un animateur de texte, la mise en page restant celle du texte
    entier ; son curseur n'est pas rendu.
    """
    x, y, w, h = at
    strokes = [Stroke(width=stroke, fill=SolidFill(stroke_color))] if stroke > 0 else []
    glows = [Glow(blur=glow, fill=SolidFill(glow_color or color))] if glow > 0 else []
    if isinstance(background, str):
        background = Background(style=Style(fill=SolidFill(background)))
    animateurs: list[TextAnimator] = []
    cuite: Animation | None = None
    if animation is not None:
        if fps is None:
            raise ValueError("`animation` est cuite par frame : `fps` (images/seconde) est requis")
        cuite, animateurs = _animer(animation, text, start, end, fps, animation_ms, at, scene_size)
    return Layer(
        id=id, kind="title", z=z, start=start, end=end, x=x, y=y, width=w, height=h,
        content=TitleContent(
            text=text, font_id=font, font_size=size,
            style=Style(fill=SolidFill(color), strokes=strokes, glows=glows),
            horizontal_align=align,  # type: ignore[arg-type]
            background=background,
            animators=animateurs,
        ),
        animation=_fusion(cuite, effect),
    )
