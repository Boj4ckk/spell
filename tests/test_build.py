"""Le sucre est PUR : chaque helper de `spell.build` rend EXACTEMENT l'objet monté à la main.

Un test d'égalité mal écrit passe toujours ; ceux-ci comparent avec un objet
construit champ par champ, avec des valeurs NON PAR DÉFAUT partout où un défaut
du helper pourrait dériver (couleur, contour, alignement, fit...), et la math des
effets est recalculée ici depuis `contracts.curves`, pas depuis `build`.
"""

import math
from pathlib import Path

import pytest

import spell
from spell import build
from spell.contracts.curves import cubic_bezier_y, eval_title_effect_transform
from spell.contracts.title_anim import TITLE_ANIM
from spell.scene import (
    Animation,
    Background,
    Glow,
    ImageContent,
    Keyframe,
    Layer,
    RangeSelector,
    Scene,
    SolidContent,
    SolidFill,
    SourceZone,
    Stroke,
    Style,
    TextAnimator,
    TitleContent,
    VideoContent,
)

from .polices import necessite_polices

EFFETS = {
    "zoom_punch": "zoomPunch", "zoom_in": "zoomIn", "zoom_out": "zoomOut",
    "shake": "shake", "shake_zoom": "shakeZoom", "pulse": "pulse",
}
BOX = (432.0, 192.0)  # pixels


def _a_la_main(nom: str, start: float, end: float, fps: float, intensity: float = 0.6) -> Animation:
    """Les keyframes d'un effet, recalculées indépendamment de `build.effect`."""
    pistes: dict[str, list[Keyframe]] = {}
    k = 0
    while k / fps < end:
        t = k / fps
        if t >= start:
            rel = t - start
            s, fx, fy = eval_title_effect_transform(EFFETS[nom], intensity, end - start, rel)
            vals = {"scale_x": s, "scale_y": s, "dx": fx * BOX[0], "dy": fy * BOX[1]}
            for p in PISTES[nom]:
                pistes.setdefault(p, []).append(Keyframe(rel, vals[p]))
        k += 1
    return Animation(tracks=pistes)


PISTES = {
    "zoom_punch": ("scale_x", "scale_y"), "zoom_in": ("scale_x", "scale_y"),
    "zoom_out": ("scale_x", "scale_y"), "shake": ("dx", "dy"),
    "shake_zoom": ("scale_x", "scale_y", "dx", "dy"), "pulse": ("scale_x", "scale_y"),
}


def _cuire(nom: str, start: float, end: float, fps: float) -> Animation:
    f = getattr(build, nom)
    if nom in ("shake", "shake_zoom"):
        return f(start, end, fps=fps, box=BOX)
    return f(start, end, fps=fps)


# ── 1 test de pureté par helper ─────────────────────────────────────────────


def test_pur_solid() -> None:
    main = Layer(
        id="fond", kind="solid", z=3, start=0.5, end=2.0, x=10.0, y=20.0, width=30.0, height=40.0,
        content=SolidContent(style=Style(fill=SolidFill("#123456"))),
    )
    assert build.solid("#123456", end=2.0, start=0.5, at=(10, 20, 30, 40), z=3, id="fond") == main
    plein = build.solid("#000000", end=1.0)
    assert (plein.x, plein.y, plein.width, plein.height) == (0.0, 0.0, 100.0, 100.0)


def test_pur_title() -> None:
    main = Layer(
        id="t", kind="title", z=2, start=0.25, end=3.0, x=7.0, y=38.0, width=86.0, height=20.0,
        content=TitleContent(
            text="BONJOUR", font_id="anton", font_size=9.0,
            style=Style(
                fill=SolidFill("#FFEE00"),
                strokes=[Stroke(width=0.6, fill=SolidFill("#FF2D55"))],
                glows=[Glow(blur=1.5, fill=SolidFill("#00FFAA"))],
            ),
            horizontal_align="left",
            background=Background(style=Style(fill=SolidFill("#202020"))),
        ),
    )
    h = build.title(
        "BONJOUR", at=(7, 38, 86, 20), size=9, font="anton", end=3.0, start=0.25, color="#FFEE00",
        stroke=0.6, stroke_color="#FF2D55", glow=1.5, glow_color="#00FFAA", background="#202020",
        align="left", z=2, id="t",
    )
    assert h == main
    # Les défauts : pas de contour ni de halo ni de fond, blanc, centré.
    nu = build.title("X", at=(0, 0, 10, 10), size=5, font="anton", end=1.0)
    assert nu.content.style == Style(fill=SolidFill("#FFFFFF"))
    assert nu.content.horizontal_align == "center" and nu.content.background is None
    # Le halo prend la couleur du texte par défaut ; un `Background` monté passe tel quel.
    g = build.title("X", at=(0, 0, 10, 10), size=5, font="anton", end=1.0, color="#ABCDEF", glow=2.0)
    assert g.content.style.glows == [Glow(blur=2.0, fill=SolidFill("#ABCDEF"))]
    bg = Background(style=Style(fill=SolidFill("#111111")), mode="line", radius=0.5)
    assert build.title("X", at=(0, 0, 10, 10), size=5, font="anton", end=1.0, background=bg).content.background is bg


def test_pur_title_animation_bounce() -> None:
    fps, end = 30, 2.0
    kf = [
        Keyframe(k / fps, cubic_bezier_y(*TITLE_ANIM["bounceBezier"], min(1.0, (k / fps) / 0.4)))
        for k in range(int(end * fps))
    ]
    main = Layer(
        id="title", kind="title", z=0, start=0.0, end=end, x=7.0, y=38.0, width=86.0, height=20.0,
        content=TitleContent(text="SPELL", font_id="anton", font_size=9.0, style=Style(fill=SolidFill("#FFFFFF"))),
        animation=Animation(tracks={"scale_x": kf, "scale_y": list(kf)}),
    )
    h = build.title("SPELL", at=(7, 38, 86, 20), size=9, font="anton", end=end, animation="bounce", fps=fps)
    assert h == main


def test_pur_title_animation_fade_slide_typewriter() -> None:
    fps, end = 30, 1.0
    n = int(end * fps)
    fade = [Keyframe(k / fps, 1.0 - (1.0 - min(1.0, (k / fps) / 0.4)) ** 3) for k in range(n)]
    f = build.title("AB", at=(0, 0, 50, 10), size=5, font="anton", end=end, animation="fade", fps=fps)
    assert f.animation == Animation(tracks={"opacity": fade})
    # slide : fractions de boîte -> pixels, avec la largeur de la boîte (50 % de 600 px).
    s = build.title("AB", at=(0, 0, 50, 10), size=5, font="anton", end=end, animation="slide",
                    fps=fps, scene_size=(600, 800))
    dx = [Keyframe(k / fps, -TITLE_ANIM["slideDistance"] * (1.0 - min(1.0, (k / fps) / 0.4)) ** 3 * 300.0)
          for k in range(n)]
    assert s.animation == Animation(tracks={"dx": dx})
    # typewriter : un animateur de texte, aucune piste de calque.
    t = build.title("HELLO", at=(0, 0, 50, 10), size=5, font="anton", end=end, animation="typewriter", fps=fps)
    revele = [
        Keyframe(k / fps, math.floor((1.0 - (1.0 - min(1.0, (k / fps) / 0.4)) ** 2) * 5 + 0.5) / 5)
        for k in range(n)
    ]
    assert t.animation is None
    assert t.content.animators == [TextAnimator(
        selector=RangeSelector(unit="char", shape="square", start=revele),
        tracks={"opacity": [Keyframe(0.0, 0.0)]},
    )]


def test_pur_title_effect_compose() -> None:
    fps, end = 30, 1.0
    eff = build.zoom_in(0.0, end, fps=fps)
    anim = build.title("A", at=(0, 0, 50, 10), size=5, font="anton", end=end, animation="bounce", fps=fps)
    both = build.title("A", at=(0, 0, 50, 10), size=5, font="anton", end=end, animation="bounce", fps=fps, effect=eff)
    ref = anim.animation.tracks["scale_x"]
    za = eff.tracks["scale_x"]
    attendu = [Keyframe(a.time, a.value * b.value) for a, b in zip(ref, za, strict=True)]
    assert both.animation.tracks["scale_x"] == attendu
    # Seul `effect` : posé tel quel.
    assert build.title("A", at=(0, 0, 50, 10), size=5, font="anton", end=end, effect=eff).animation == eff


def test_pur_clip() -> None:
    main = Layer(
        id="v", kind="video", z=1, start=1.0, end=4.0, x=0.0, y=10.0, width=100.0, height=50.0,
        content=VideoContent(path="source.mp4", source_start=2.5, fit="contain",
                             source_zone=SourceZone(x=25.0, y=0.0, width=50.0, height=100.0)),
    )
    h = build.clip("source.mp4", at=(0, 10, 100, 50), start=1.0, end=4.0, source_start=2.5,
                   zone=(25, 0, 50, 100), z=1, fit="contain", id="v")
    assert h == main
    assert build.clip("a.mp4", at=(0, 0, 1, 1), start=0, end=1, zone=SourceZone(1, 2, 3, 4)).content.source_zone == \
        SourceZone(1, 2, 3, 4)
    plein = build.clip("a.mp4", at=(0, 0, 1, 1), start=0, end=1)
    assert plein.content.source_zone is None and plein.content.fit == "cover"


def test_pur_image() -> None:
    eff = build.pulse(0.0, 1.0, fps=30)
    main = Layer(
        id="logo", kind="image", z=4, start=0.0, end=1.0, x=80.0, y=5.0, width=15.0, height=8.0,
        content=ImageContent(path="logo.png", fit="cover"), animation=eff,
    )
    h = build.image("logo.png", at=(80, 5, 15, 8), start=0.0, end=1.0, z=4, fit="cover", effect=eff, id="logo")
    assert h == main
    assert build.image("l.png", at=(0, 0, 1, 1), end=1).content.fit == "contain"


@pytest.mark.parametrize("nom", list(EFFETS))
def test_pur_effet(nom: str) -> None:
    assert _cuire(nom, 0.0, 2.0, 30) == _a_la_main(nom, 0.0, 2.0, 30)
    # Fenêtre qui ne commence pas sur la grille : l'horloge est `k/fps - start`.
    assert _cuire(nom, 0.37, 1.9, 60) == _a_la_main(nom, 0.37, 1.9, 60)


def test_pur_stack() -> None:
    a = build.solid("#000000", end=1.0)
    b = build.solid("#111111", end=1.0)
    c = build.solid("#222222", end=1.0, z=9)
    d = build.solid("#333333", end=1.0)
    out = build.stack(a, b, c, d)
    assert [x.z for x in out] == [0, 1, 9, 3]
    # Même contenu, copies : les entrées ne bougent pas.
    assert [x.content for x in out] == [a.content, b.content, c.content, d.content]
    assert (b.z, d.z) == (0, 0)
    assert isinstance(out, list)


def test_scene_se_compose_a_la_main() -> None:
    """La composition reste `Scene(layers=[...])` : rien à ajouter à `Scene`."""
    s = Scene(540, 960, 30, 1.0, layers=build.stack(build.solid("#000000", end=1.0)))
    assert isinstance(s.layers, list) and not hasattr(s, "add")


# ── les erreurs : ce qui manque est dit, pas deviné ──────────────────────────


def test_erreurs() -> None:
    with pytest.raises(ValueError, match="fps"):
        build.title("X", at=(0, 0, 1, 1), size=1, font="f", end=1.0, animation="fade")
    with pytest.raises(ValueError, match="inconnue"):
        build.title("X", at=(0, 0, 1, 1), size=1, font="f", end=1.0, animation="spin", fps=30)
    with pytest.raises(ValueError, match="scene_size"):
        build.title("X", at=(0, 0, 1, 1), size=1, font="f", end=1.0, animation="slide", fps=30)
    with pytest.raises(ValueError, match="box"):
        build.shake(0.0, 1.0, fps=30, box=None)  # type: ignore[arg-type]


# ── 4 : la cadence des effets ────────────────────────────────────────────────


@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("nom", list(EFFETS))
def test_effets_une_keyframe_par_frame(nom: str, fps: int) -> None:
    """Le pas est de UNE frame, exactement : l'indice entier avance de 1 à chaque keyframe.

    On mesure en indices de frame (`(time + start) * fps`, ramené à l'entier le
    plus proche) : un pas de `1/fps` en flottant n'est pas représentable
    exactement (3/30 - 2/30 != 1/30 en IEEE-754), l'indice, lui, l'est. La
    mesure en secondes est faite par `test_effets_ecart_secondes`.
    """
    start, end = 0.0, 2.0
    anim = _cuire(nom, start, end, fps)
    for piste in anim.tracks.values():
        idx = [round((k.time + start) * fps) for k in piste]
        assert idx == list(range(idx[0], idx[0] + len(idx)))
        assert all(k.time == i / fps - start for k, i in zip(piste, idx, strict=True))  # au bit près
        assert len(piste) == round((end - start) * fps)


@pytest.mark.parametrize("fps", [30, 60])
def test_effets_ecart_secondes(fps: int) -> None:
    """L'écart brut au pas `1/fps` n'est que l'arrondi IEEE-754 de la soustraction."""
    pire = 0.0
    for nom in EFFETS:
        for piste in _cuire(nom, 0.0, 2.0, fps).tracks.values():
            pire = max(pire, max(abs((b.time - a.time) - 1 / fps) for a, b in zip(piste, piste[1:], strict=False)))
    assert pire < 1e-15


# ── 3 : build n'atteint pas le moteur ────────────────────────────────────────


def test_build_ignore_le_moteur() -> None:
    racine = Path(spell.__file__).parent / "build"
    for f in racine.glob("*.py"):
        for ligne in f.read_text().splitlines():
            s = ligne.strip()
            if s.startswith(("import ", "from ")):
                assert "spell.render" not in s and "spell.io" not in s and "skia" not in s, f"{f.name}: {s}"


# ── le sucre rend vraiment des pixels ────────────────────────────────────────


def _ink(scene: Scene, t: float) -> int:
    img = spell.render_frame(scene, t)
    import skia
    a = img.toarray(colorType=skia.kRGBA_8888_ColorType)
    # La frame est opaque : l'encre, c'est ce qui n'est pas le fond (noir ici).
    return int((a[..., :3].sum(axis=2) > 0).sum())


@necessite_polices
def test_typewriter_revele_les_caracteres() -> None:
    """Le helper rend de l'encre qui CROÎT : vide au début, pleine à la fin de l'entrée."""
    s = Scene(540, 960, 30, 2.0, layers=[build.title(
        "SPELL", at=(7, 38, 86, 20), size=9, font="anton", end=2.0, animation="typewriter", fps=30)])
    # À t=0 rien n'est révélé ; l'animation d'entrée dure 400 ms.
    debut, milieu, fin = _ink(s, 0.0), _ink(s, 0.2), _ink(s, 1.0)
    assert debut == 0 < milieu < fin, (debut, milieu, fin)


@necessite_polices
def test_exemple_readme_est_a_la_main() -> None:
    """Le calque `title` du README, monté à la main, rend les MÊMES pixels que le helper."""
    h = build.title("SPELL", at=(7, 38, 86, 20), size=9, font="anton", end=2.0, color="#FFFFFF",
                    stroke=0.6, stroke_color="#FF2D55")
    m = Layer(id="title", kind="title", z=0, start=0.0, end=2.0, x=7, y=38, width=86, height=20,
              content=TitleContent(text="SPELL", font_id="anton", font_size=9,
                                   style=Style(fill=SolidFill("#FFFFFF"),
                                               strokes=[Stroke(0.6, SolidFill("#FF2D55"))])))
    a = Scene(540, 960, 30, 2.0, layers=[h])
    b = Scene(540, 960, 30, 2.0, layers=[m])
    import skia
    ra = spell.render_frame(a, 1.0).toarray(colorType=skia.kRGBA_8888_ColorType)
    rb = spell.render_frame(b, 1.0).toarray(colorType=skia.kRGBA_8888_ColorType)
    assert (ra == rb).all() and ra[..., :3].sum() > 0
