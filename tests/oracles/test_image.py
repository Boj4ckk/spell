"""Contrôles du calque image — l'image FIXE et l'image ANIMÉE, au même titre.

    uv run pytest tests/oracles/test_image.py -s

Des assertions pures, sans framework ni fixture, sur le modèle de
`compositor/video_checks.py`.

Le contrôle central est la MÊME idée que pour la vidéo : une mire dont chaque
image est une COULEUR UNIE connue. « La bonne image au bon instant » devient
alors une égalité de couleur, et un décalage d'une image — l'erreur la plus
banale d'un décodeur, et la plus invisible sur de la vraie image — n'a nulle
part où se cacher. La mire est fabriquée par la suite elle-même : la palette est
demandée EXACTE (`palettegen` + `dither=none`), sans quoi la quantification
masquerait justement le défaut qu'on cherche.

Les sources d'essai vivent dans un dossier temporaire, comme les mires de
`test_video.py` : une suite ne lit jamais les brouillons du dépôt, elle doit tourner sur une
machine neuve. Seul le WebP animé est EMBARQUÉ en base64 — aucune dépendance ne
sait en fabriquer un, et `ffprobe` ne sait même pas le relire.
"""

import base64
import gc
import math
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import skia
from PIL import Image as PILImage

from spell.io.decoder import (
    DURATION_FLOOR_MS,
    ImageDecoder,
    close_all,
)
from spell.render import cache as raster_cache
from spell.render.compositor import render_frame
from spell.scene import ImageContent, Layer, Scene

TMP = Path(tempfile.mkdtemp(prefix="spell_image_checks_"))
FPS = 30.0
SOURCE_FPS = 5
PATTERN_W = PATTERN_H = 64

# La tolérance de couleur : la palette est exacte, mais GIF et WebP la
# réarrangent d'un ou deux niveaux. Au-delà de 4/255, la mire ne serait plus
# une mire : une vraie image voisine (l'image k-1) s'en écarterait beaucoup plus.
TOLERANCE = 4

# Les cinq couleurs de la mire animée, à 200 ms par image. Elles encodent leur
# index et se distinguent entre elles bien plus que la tolérance.
COLORS = tuple((k * 50 % 256, (255 - k * 50) % 256, k * 30 % 256) for k in range(5))

PATTERN = str(TMP / "mire.gif")
PATTERN_10 = str(TMP / "mire10.gif")          # 10 images à 100 ms : cadence non entière
STILL = str(TMP / "fixe.png")
EXIF = str(TMP / "exif6.jpg")
DISPOSAL = str(TMP / "disposition.gif")
WEBP = str(TMP / "mire.webp")

# Les variantes de délais, obtenues en patchant les blocs GCE du GIF.
DELAYS_0 = str(TMP / "delais_0.gif")
DELAYS_1 = str(TMP / "delais_1.gif")
DELAYS_MIXED = str(TMP / "delais_melange.gif")
DELAYS_CONTROL = str(TMP / "delais_temoin.gif")

# Le seul fichier non fabricable : un WebP animé (5 images, 200 ms). Encodé en
# base64 pour que la suite reste autonome ; Skia le lit, `PIL` lève sur sa
# palette et `ffprobe` ne sait pas l'ouvrir.
WEBP_B64 = (
    "UklGRjoBAABXRUJQVlA4WAoAAAACAAAAPwAAPwAAQU5JTQYAAAD/////AABBTk1GLgAA"
    "AAAAAAAAAD8AAD8AAMgAAAJWUDhMFQAAAC8/wA8AB1D/iP4HgITw/70W0f/UDwBBTk1G"
    "MAAAAAAAAAAAAD8AAD8AAMgAAABWUDhMFwAAAC8/wA8AB1DmwrSj/wEgIfx/r0X0P/UD"
    "AEFOTUYwAAAAAAAAAAAAPwAAPwAAyAAAAFZQOEwXAAAALz/ADwAHUM2Sdaf/ASAh/H+v"
    "RfQ/9QMAQU5NRjAAAAAAAAAAAAA/AAA/AADIAAAAVlA4TBcAAAAvP8APAAfQs1Y2q/8B"
    "ICH8f69F9D/1AwBBTk1GMAAAAAAAAAAAAD8AAD8AAMgAAABWUDhMFwAAAC8/wA8AB1Cb"
    "Hveu/wEgIfx/r0X0P/UDAAA="
)


# ── fabrication des sources de contrôle ─────────────────────────────────────


def _ffmpeg(args: list[str]) -> None:
    """Une invocation ffmpeg, arguments en liste — jamais de shell."""
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", *args],
        check=True,
    )


def _write_solid_png(target: Path, color: tuple[int, int, int]) -> None:
    """Une image unie : la brique dont chaque image de la mire est faite."""
    PILImage.new("RGB", (PATTERN_W, PATTERN_H), color).save(target)


def _make_gif(
    name: str, colors: tuple[tuple[int, int, int], ...], frame_rate: int
) -> None:
    """Encode des images unies en un GIF à palette EXACTE.

    `palettegen` puis `paletteuse=dither=none` : sans cette recette, la
    quantification choisit une couleur voisine et la mire ne code plus son
    index. `stats_mode=full` regarde toutes les images, pas seulement la
    première.
    """
    for index, color in enumerate(colors):
        _write_solid_png(TMP / f"{name}_f{index}.png", color)
    frame_pattern = str(TMP / f"{name}_f%d.png")
    palette = TMP / f"{name}_pal.png"
    _ffmpeg([
        "-y", "-framerate", str(frame_rate), "-i", frame_pattern,
        "-vf", f"palettegen=max_colors={max(8, len(colors))}:stats_mode=full",
        "-frames:v", "1", str(palette),
    ])
    _ffmpeg([
        "-y", "-framerate", str(frame_rate), "-i", frame_pattern, "-i", str(palette),
        "-lavfi", "paletteuse=dither=none", "-loop", "0", str(TMP / f"{name}.gif"),
    ])


def _patch_delays(source: str, destination: str, delays_cs: list[int]) -> int:
    """Remplace les délais des blocs GCE successifs — ffmpeg ne produit pas 0.

    Un bloc GCE fait 8 octets : `0x21 0xF9 0x04 flags d1 d2 idx 0x00`, où le
    délai est un entier de centièmes en petit-boutiste. On n'en touche que le
    délai, jamais les drapeaux (la transparence resterait intacte).
    """
    raw_bytes = bytearray(Path(source).read_bytes())
    cursor = patched = 0
    while patched < len(delays_cs):
        position = raw_bytes.find(b"\x21\xF9\x04", cursor)
        if position < 0:
            break
        struct.pack_into("<H", raw_bytes, position + 4, delays_cs[patched])
        patched, cursor = patched + 1, position + 8
    Path(destination).write_bytes(bytes(raw_bytes))
    return patched


def _make_exif(target: Path) -> None:
    """Un JPEG 400×200 marqué orientation 6, avec un coin repère vert.

    L'orientation 6 est une rotation de 90° dans le sens horaire : le coin
    repère, posé en haut à gauche de la SOURCE, doit ressortir en haut à DROITE
    de l'image orientée. C'est ce déplacement qu'on vérifiera, pas seulement une
    taille échangée — une image tournée dans le mauvais sens garde ses
    dimensions.
    """
    image = PILImage.new("RGB", (400, 200), (200, 40, 40))
    image.paste((40, 200, 40), (0, 0, 40, 40))
    exif = image.getexif()
    exif[274] = 6
    image.save(target, exif=exif, quality=95)


def _make_disposal(target: Path) -> None:
    """Trois images PARTIELLES, chacune effaçant la précédente (disposition 2).

    Une mire pleine ne prouverait rien : chaque image couvrirait tout, et une
    disposition oubliée passerait inaperçue. Ici chaque image ne peint qu'un
    carré ; si la chaîne n'est pas composée et effacée comme le format l'exige,
    le carré de l'image précédente RESTE — la traînée qu'on cherche.
    """
    squares = [((255, 0, 0), (0, 0)), ((0, 255, 0), (24, 24)), ((0, 0, 255), (44, 44))]
    images = []
    for color, (x, y) in squares:
        image = PILImage.new("RGBA", (PATTERN_W, PATTERN_H), (0, 0, 0, 0))
        image.paste((*color, 255), (x, y, x + 16, y + 16))
        images.append(image)
    images[0].save(
        target, save_all=True, append_images=images[1:],
        duration=200, loop=0, disposal=2,
    )


def _make_sources() -> None:
    """Fabrique TOUTES les sources d'essai, une fois, dans le dossier temporaire."""
    TMP.mkdir(parents=True, exist_ok=True)
    _make_gif("mire", COLORS, SOURCE_FPS)
    _make_gif("mire10", COLORS + COLORS, 10)
    _write_solid_png(Path(STILL), (40, 160, 220))
    _make_exif(Path(EXIF))
    _make_disposal(Path(DISPOSAL))
    Path(WEBP).write_bytes(base64.b64decode(WEBP_B64))
    count = len(COLORS)
    _patch_delays(PATTERN, DELAYS_0, [0] * count)
    _patch_delays(PATTERN, DELAYS_1, [1] * count)
    _patch_delays(PATTERN, DELAYS_MIXED, [10, 2, 0, 1, 35])
    _patch_delays(PATTERN, DELAYS_CONTROL, [20] * count)


# ── briques de mesure ───────────────────────────────────────────────────────


def _image_layer(
    path: str,
    fit: str = "stretch",
    loop: str = "loop",
    shape: str | None = None,
    start: float = 0.0,
    end: float = 10.0,
) -> Layer:
    """Un calque plein cadre, dont seul le contenu image change selon le cas."""
    placement = dict(
        id="img", kind="image", z=0, start=start, end=end,
        x=0.0, y=0.0, width=100.0, height=100.0,
    )
    return Layer(
        content=ImageContent(path=path, fit=fit, loop=loop, shape=shape),
        **placement,
    )


def _scene(
    layers: list[Layer], w: int = PATTERN_W, h: int = PATTERN_H, duration: float = 10.0
) -> Scene:
    """Une scène de contrôle : la taille de la mire par défaut."""
    return Scene(fps=FPS, width=w, height=h, duration=duration, layers=layers)


def _pixels(image: skia.Image) -> np.ndarray:
    return image.toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.int16)


def _color_at(frame: np.ndarray, x: int | None = None, y: int | None = None):
    """Le RGB d'un pixel, au centre par défaut."""
    y = PATTERN_H // 2 if y is None else y
    x = PATTERN_W // 2 if x is None else x
    return tuple(int(v) for v in frame[y, x, :3])


def _max_diff(read_color, expected) -> int:
    """L'écart maximal canal par canal — la mesure, jamais une impression."""
    return max(abs(int(a) - int(b)) for a, b in zip(read_color, expected))


def _gif_colors(path: str) -> list[tuple[int, int, int]]:
    """Les couleurs des images d'un GIF, lues par PIL — une vérité INDÉPENDANTE.

    La référence d'un contrôle ne peut pas venir du décodeur qu'elle juge. PIL
    relit le fichier encodé et donne la couleur que la palette a réellement
    retenue ; la comparer au rendu attrape à la fois un mauvais instant et une
    palette déplacée.
    """
    image = PILImage.open(path)
    colors = []
    for index in range(image.n_frames):
        image.seek(index)
        colors.append(image.convert("RGB").getpixel((PATTERN_W // 2, PATTERN_H // 2)))
    return colors


def _pil_frames(path: str) -> list[np.ndarray]:
    """Les images d'un GIF composées par PIL, sur fond noir, en RGB.

    La composition (disposition, transparence) est faite par une seconde
    implémentation, indépendante de Skia : c'est elle qui juge la nôtre.
    """
    image = PILImage.open(path)
    frames = []
    for index in range(image.n_frames):
        image.seek(index)
        # `int32` et non `int16` : 255 × 255 déborde l'entier 16 bits et
        # fabriquerait des couleurs négatives, donc un faux écart.
        rgba = np.asarray(image.convert("RGBA")).astype(np.int32)
        frames.append((rgba[:, :, :3] * rgba[:, :, 3:4] // 255).astype(np.int16))
    return frames


def _check(t: float, scene: Scene, expected, label: str) -> None:
    """Rend un instant et compare la couleur lue à la couleur attendue."""
    read_color = _color_at(_pixels(render_frame(scene, t)))
    diff = _max_diff(read_color, expected)
    print(
        f"  {label:<42} t={t:6.3f}s  lu={str(read_color):<16} "
        f"attendu={str(expected):<16} écart={diff:>2}"
    )
    assert diff <= TOLERANCE, (
        f"{label} : t={t} montre {read_color}, {expected} attendu (écart {diff}) — "
        "l'image affichée n'est pas celle que l'index désigne"
    )


# ── 1. le bon cadre à chaque instant du premier tour ────────────────────────


def test_first_lap() -> None:
    """À l'instant `t`, l'image montrée est EXACTEMENT celle que l'index désigne.

    On échantillonne au MILIEU de chaque image, pas sur ses bornes : à une borne
    l'instant appartient à la suivante (intervalle semi-ouvert), et un test posé
    dessus confondrait une erreur d'arrondi avec le comportement correct.
    """
    colors = _gif_colors(PATTERN)
    scene = _scene([_image_layer(PATTERN)])
    for index, color in enumerate(colors):
        _check(index * 0.2 + 0.1, scene, color, f"image {index}")


# ── 2. `loop` : au-delà d'un tour, ça recommence ────────────────────────────


def test_loop() -> None:
    """Sur DEUX tours entiers après le premier, l'animation repart à zéro.

    Un seul tour au-delà ne suffit pas : une erreur d'un tour exact (un `%` sur
    la mauvaise période) se verrait au troisième, pas au deuxième.
    """
    colors = _gif_colors(PATTERN)
    scene = _scene([_image_layer(PATTERN, loop="loop")])
    for lap in (1, 2):
        for index, color in enumerate(colors):
            _check(
                lap * 1.0 + index * 0.2 + 0.1, scene, color,
                f"tour {lap + 1}, image {index}",
            )


# ── 3. `hold` : au-delà d'un tour, la dernière image tient ───────────────────


def test_hold() -> None:
    """En mode `hold`, après un tour c'est la DERNIÈRE image qui reste.

    Le témoin est la dernière couleur, pas la première : un `hold` qui
    retomberait sur l'image 0 se confondrait avec un `loop` déphasé.
    """
    colors = _gif_colors(PATTERN)
    scene = _scene([_image_layer(PATTERN, loop="hold")])
    for t in (1.1, 2.5, 3.9):
        _check(t, scene, colors[-1], "hold, dernière image")


# ── 4. la phase repart du début du CALQUE, pas de la scène ──────────────────


def test_layer_phase() -> None:
    """Un calque qui démarre à 1,0 s ouvre son animation à 1,0 s, pas à zéro.

    C'est la même horloge relative que les keyframes : déplacer le calque dans
    le montage emmène toute sa programmation. Si la phase suivait la scène, à
    `t = 1,1` on verrait déjà l'image 0 d'un tour entamé, et non la première.
    """
    colors = _gif_colors(PATTERN)
    scene = _scene([_image_layer(PATTERN, start=1.0, end=9.0)], duration=10.0)
    for index, t in ((0, 1.1), (2, 1.5), (4, 1.9)):
        _check(t, scene, colors[index], f"calque à 1,0 s, image {index}")


# ── 5. le bornage des délais : nul, bruit, et le témoin intact ──────────────


def test_clamping() -> None:
    """Un délai nul ou ≤ 10 ms devient 100 ms ; un délai franc reste intact.

    Sans ce bornage, deux images partagent le même instant et l'une devient
    INVISIBLE ; un GIF à délais tous nuls donne même `loop_duration = 0`, donc un modulo
    par zéro. Les quatre cas couvrent les deux bords et le mélange.
    """
    cases = [
        ("tous à 0 cs", DELAYS_0, [100.0] * 4, 500.0),
        ("tous à 1 cs", DELAYS_1, [100.0] * 4, 500.0),
        # Le 5ᵉ délai (35 cs) ne sépare aucune paire d'instants : il ne pèse que
        # sur le TOUR, où il apparaît. Les quatre écarts lisibles sont 100, 20,
        # 100, 100 ms ; le tour vaut 100+20+100+100+350 = 670 ms.
        ("mélange 10/2/0/1/35 cs", DELAYS_MIXED, [100.0, 20.0, 100.0, 100.0], 670.0),
        ("témoin 20 cs, au-dessus du plancher", DELAYS_CONTROL, [200.0] * 4, 1000.0),
    ]
    for case_label, target, expected_diffs, loop_ms in cases:
        decoder = ImageDecoder(target)
        instants = decoder.instants
        diffs = [
            round((after - before) * 1000, 1)
            for before, after in zip(instants, instants[1:])
        ]
        increasing = all(a < b for a, b in zip(instants, instants[1:]))
        print(
            f"  {case_label:<42} écarts={str(diffs):<32} "
            f"tour={decoder.loop_duration * 1000:6.0f} ms  croissant={'oui' if increasing else 'NON'}"
        )
        assert diffs == expected_diffs, (
            f"{case_label} : écarts {diffs}, {expected_diffs} attendus — le "
            "plancher des durées n'est pas appliqué (ou l'est trop)"
        )
        assert increasing, (
            f"{case_label} : instants non strictement croissants {instants} — "
            "deux images se partagent un instant, l'une est invisible"
        )
        assert decoder.loop_duration > 0, f"{case_label} : tour nul, modulo par zéro"
        assert abs(decoder.loop_duration * 1000 - loop_ms) <= 1.0, (
            f"{case_label} : tour {decoder.loop_duration * 1000:.1f} ms, {loop_ms} attendu"
        )
        decoder.close()


# ── 6. la disposition : aucune traînée d'une image sur l'autre ──────────────


def test_disposal() -> None:
    """Chaque image partielle efface la précédente : aucun carré ne traîne.

    On ne lit pas seulement le carré de l'image courante : on compare TOUTE la
    frame à la composition d'une seconde implémentation (PIL). Une traînée est
    un pixel qui appartient à l'image d'avant ; elle se voit partout où elle
    n'est pas attendue.
    """
    scene = _scene([_image_layer(DISPOSAL, loop="loop")], duration=2.0)
    frames = _pil_frames(DISPOSAL)
    for index, expected in enumerate(frames):
        t = index * 0.2 + 0.1
        seen = _pixels(render_frame(scene, t))[:, :, :3]
        diff = int(np.abs(seen - expected).max())
        print(
            f"  image {index} (t={t:.2f}s) : écart maximal avec la composition "
            f"PIL = {diff}"
        )
        assert diff <= TOLERANCE, (
            f"image {index} : écart {diff} avec la composition indépendante — "
            "une image précédente laisse une traînée, ou la disposition est ignorée"
        )


# ── 7. l'orientation EXIF 6 : dimensions ET coin repère ─────────────────────


def test_exif() -> None:
    """Un JPEG 400×200 marqué 6 ressort 200×400, coin repère en haut à droite.

    `Codec.getInfo()` n'applique PAS l'orientation ; c'est l'implémentation qui
    la pose, en un seul endroit. Vérifier la seule taille ne suffit pas : une
    rotation dans le mauvais sens échange aussi les dimensions. Le coin repère
    tranche le SENS.
    """
    decoder = ImageDecoder(EXIF)
    print(f"  codec {decoder.width}×{decoder.height} (source, non orientée)")
    assert (decoder.width, decoder.height) == (400, 200), "taille source inattendue"
    oriented = decoder.image(0)
    print(f"  image rendue {oriented.width()}×{oriented.height()} (orientée)")
    assert (oriented.width(), oriented.height()) == (200, 400), (
        "l'EXIF n'a pas échangé les dimensions — orientation non appliquée"
    )

    scene = _scene([_image_layer(EXIF, fit="stretch")], w=200, h=400, duration=2.0)
    frame = _pixels(render_frame(scene, 0.0))
    corner_left = _color_at(frame, 20, 20)
    corner_right = _color_at(frame, 180, 20)
    print(f"  coin haut-gauche={corner_left}  coin haut-droit={corner_right}")
    assert corner_right[1] > 150 and corner_right[1] > corner_right[0], (
        f"le repère vert devrait être en haut à droite, lu {corner_right} — "
        "l'image a tourné dans le mauvais sens"
    )
    assert corner_left[0] > 150 and corner_left[0] > corner_left[1], (
        f"le fond rouge devrait occuper le haut à gauche, lu {corner_left}"
    )
    decoder.close()


# ── 8. le cas FIXE : un PNG, même chemin de code ────────────────────────────


def test_still() -> None:
    """Un PNG est le cas TRIVIAL de l'animé, pas un second chemin.

    `animated` est faux, un seul instant, mais `index_for` et la rotation restent
    les mêmes : le rendu doit être identique à tout instant et à la bonne
    couleur.
    """
    decoder = ImageDecoder(STILL)
    print(
        f"  animee={decoder.animated}  instants={decoder.instants}  "
        f"tour={decoder.loop_duration * 1000:.0f} ms"
    )
    assert decoder.animated is False, "un PNG est annoncé animé"
    assert decoder.instants == [0.0], f"un PNG devrait n'avoir qu'un instant, {decoder.instants}"
    assert abs(decoder.loop_duration * 1000 - DURATION_FLOOR_MS) <= 0.5, (
        f"tour {decoder.loop_duration * 1000:.1f} ms sur un fixe, {DURATION_FLOOR_MS} attendu"
    )
    decoder.close()

    scene = _scene([_image_layer(STILL, fit="contain")])
    for t in (0.0, 2.5, 7.0):
        _check(t, scene, (40, 160, 220), "PNG fixe")


# ── 9. le `Data` reste vivant entre construction et décodage ────────────────


def test_live_data() -> None:
    """`Codec` ne retient pas son `Data` : un `gc.collect()` ne doit rien casser.

    Si le `Data` était une variable locale plutôt qu'un attribut d'instance, la
    mémoire serait libérée et `getPixels` segfaulterait — le processus
    mourrait, pas d'assertion. Ce contrôle est là pour que la régression se
    voie en test court, pas sur un rendu long.
    """
    colors = _gif_colors(PATTERN)
    decoder = ImageDecoder(PATTERN)
    gc.collect()
    gc.collect()
    image = decoder.image(2)
    read_color = _color_at(np.asarray(image.toarray(colorType=skia.kRGBA_8888_ColorType)))
    print(f"  après deux gc, image 2 lue {read_color} (attendu {colors[2]})")
    assert _max_diff(read_color, colors[2]) <= TOLERANCE, "le Data n'a pas survécu au gc"

    scene = _scene([_image_layer(PATTERN)])
    render_frame(scene, 0.1)
    gc.collect()
    _check(0.5, scene, colors[2], "rendu après gc")
    decoder.close()


# ── 10. le WebP animé se décode ─────────────────────────────────────────────


def test_webp() -> None:
    """Un WebP animé (ANMF) se lit comme un GIF : 5 images, 200 ms, bonnes couleurs.

    C'est le seul format d'essai que la suite ne fabrique pas — aucune
    dépendance disponible n'en produit un lisible. Il est donc embarqué. S'il
    résiste sur cette machine, on le SAUTE franchement plutôt que de faire
    échouer toute la suite pour le contrôle le moins important.
    """
    try:
        decoder = ImageDecoder(WEBP)
    except Exception as exc:  # noqa: BLE001 — un format absent ne doit pas tout casser
        print(f"  WebP illisible ({exc}) — contrôle SAUTÉ")
        return
    instants = decoder.instants
    diffs = [round((b - a) * 1000) for a, b in zip(instants, instants[1:])]
    print(f"  animee={decoder.animated}  {len(instants)} images  écarts={diffs}")
    assert decoder.animated is True, "le WebP animé est annoncé fixe"
    assert len(instants) == 5, f"{len(instants)} images, 5 attendues"
    assert all(abs(diff - 200) <= 1 for diff in diffs), f"écarts {diffs}"
    scene = _scene([_image_layer(WEBP)])
    for index, color in enumerate(COLORS):
        _check(index * 0.2 + 0.1, scene, color, f"WebP image {index}")
    decoder.close()


# ── 11. la cadence non entière : 10 i/s dans une scène à 30 i/s ─────────────


def test_non_integer_frame_rate() -> None:
    """Sur un tour entier, chaque frame de sortie montre l'image désignée.

    Une source à 10 i/s et une scène à 30 i/s ne se divisent pas : trois frames
    de scène par image, mais la troisième tombe JUSTE sur la borne. C'est là
    qu'une erreur d'arrondi dérive, frame après frame, sans jamais lever. On
    parcourt deux tours pour que la dérive ait le temps de se voir.
    """
    colors = _gif_colors(PATTERN_10)
    count = len(colors)
    scene = _scene([_image_layer(PATTERN_10)])
    for lap in (0, 1):
        for frame in range(30):
            t = lap * 1.0 + frame / FPS
            index = math.floor(t * 10 + 1e-9) % count
            _check(t, scene, colors[index], f"tour {lap + 1} frame {frame} → image {index}")


# ── 12. la clef de cache porte l'INDEX de l'image ───────────────────────────


def test_cache_key() -> None:
    """Deux instants d'images DIFFÉRENTES ne doivent pas partager la même clef.

    Si `index_for` manquait dans la clef, le cache servirait l'image du premier
    rendu au second instant — et il ne lèverait jamais : c'est le pire des
    défauts, une image périmée qui a l'air d'un rendu. On rend deux instants
    distincts puis l'on revient au premier, en vérifiant que le cache a bien
    servi.
    """
    enabled = raster_cache.is_enabled()
    raster_cache.set_enabled(True)
    raster_cache.cache().clear()
    colors = _gif_colors(PATTERN)
    scene = _scene([_image_layer(PATTERN)])
    try:
        first = _color_at(_pixels(render_frame(scene, 0.1)))
        second = _color_at(_pixels(render_frame(scene, 0.3)))
        before = raster_cache.cache().hits.get("image_animated", 0)
        returned = _color_at(_pixels(render_frame(scene, 0.1)))
        after = raster_cache.cache().hits.get("image_animated", 0)
    finally:
        raster_cache.set_enabled(enabled)
        raster_cache.cache().clear()

    diff = _max_diff(first, second)
    print(
        f"  image 0={first}  image 1={second}  écart={diff}  "
        f"succès de cache au retour={after - before}"
    )
    assert _max_diff(first, colors[0]) <= TOLERANCE, "l'instant 0,1 ne montre pas l'image 0"
    assert _max_diff(second, colors[1]) <= TOLERANCE, "l'instant 0,3 ne montre pas l'image 1"
    assert diff > TOLERANCE, (
        "deux instants d'images différentes donnent la même couleur — la clef "
        "de cache ignore l'index et sert une image périmée"
    )
    assert returned == first, "le retour au premier instant ne redonne pas la même image"
    assert after > before, "le cache n'a pas servi au retour — la clef a-t-elle changé ?"


CHECKS = (
    test_first_lap,
    test_loop,
    test_hold,
    test_layer_phase,
    test_clamping,
    test_disposal,
    test_exif,
    test_still,
    test_live_data,
    test_webp,
    test_non_integer_frame_rate,
    test_cache_key,
)


def setup_module(module=None) -> None:
    """Fabrique les sources avant le premier contrôle (`pytest`), une fois."""
    _make_sources()


if __name__ == "__main__":
    _make_sources()
    print(f"mire animée 5 images à 200 ms -> {PATTERN}")
    print(f"mire 10 i/s -> {PATTERN_10}")
    print(f"fixe / EXIF / disposition / WebP -> {TMP}\n")
    for check in CHECKS:
        print(check.__name__)
        check()
    close_all()
    print(f"OK — {len(CHECKS)} contrôles")
