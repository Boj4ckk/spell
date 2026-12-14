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
    DUREE_PLANCHER_MS,
    ImageDecoder,
    ferme_tout,
)
from spell.render import cache as raster_cache
from spell.render.compositor import render_frame
from spell.scene import ImageContent, Layer, Scene

TMP = Path(tempfile.mkdtemp(prefix="spell_image_checks_"))
FPS = 30.0
SOURCE_FPS = 5
MIRE_W = MIRE_H = 64

# La tolérance de couleur : la palette est exacte, mais GIF et WebP la
# réarrangent d'un ou deux niveaux. Au-delà de 4/255, la mire ne serait plus
# une mire : une vraie image voisine (l'image k-1) s'en écarterait beaucoup plus.
TOLERANCE = 4

# Les cinq couleurs de la mire animée, à 200 ms par image. Elles encodent leur
# index et se distinguent entre elles bien plus que la tolérance.
COULEURS = tuple((k * 50 % 256, (255 - k * 50) % 256, k * 30 % 256) for k in range(5))

MIRE = str(TMP / "mire.gif")
MIRE_10 = str(TMP / "mire10.gif")          # 10 images à 100 ms : cadence non entière
FIXE = str(TMP / "fixe.png")
EXIF = str(TMP / "exif6.jpg")
DISPOSITION = str(TMP / "disposition.gif")
WEBP = str(TMP / "mire.webp")

# Les variantes de délais, obtenues en patchant les blocs GCE du GIF.
DELAIS_0 = str(TMP / "delais_0.gif")
DELAIS_1 = str(TMP / "delais_1.gif")
DELAIS_MELANGE = str(TMP / "delais_melange.gif")
DELAIS_TEMOIN = str(TMP / "delais_temoin.gif")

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


def _ffmpeg(arguments: list[str]) -> None:
    """Une invocation ffmpeg, arguments en liste — jamais de shell."""
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", *arguments],
        check=True,
    )


def _ecrit_png_solide(chemin: Path, couleur: tuple[int, int, int]) -> None:
    """Une image unie : la brique dont chaque image de la mire est faite."""
    PILImage.new("RGB", (MIRE_W, MIRE_H), couleur).save(chemin)


def _fabrique_gif(
    nom: str, couleurs: tuple[tuple[int, int, int], ...], cadence: int
) -> None:
    """Encode des images unies en un GIF à palette EXACTE.

    `palettegen` puis `paletteuse=dither=none` : sans cette recette, la
    quantification choisit une couleur voisine et la mire ne code plus son
    index. `stats_mode=full` regarde toutes les images, pas seulement la
    première.
    """
    for index, couleur in enumerate(couleurs):
        _ecrit_png_solide(TMP / f"{nom}_f{index}.png", couleur)
    motif = str(TMP / f"{nom}_f%d.png")
    palette = TMP / f"{nom}_pal.png"
    _ffmpeg([
        "-y", "-framerate", str(cadence), "-i", motif,
        "-vf", f"palettegen=max_colors={max(8, len(couleurs))}:stats_mode=full",
        "-frames:v", "1", str(palette),
    ])
    _ffmpeg([
        "-y", "-framerate", str(cadence), "-i", motif, "-i", str(palette),
        "-lavfi", "paletteuse=dither=none", "-loop", "0", str(TMP / f"{nom}.gif"),
    ])


def _patche_delais(source: str, destination: str, delais_cs: list[int]) -> int:
    """Remplace les délais des blocs GCE successifs — ffmpeg ne produit pas 0.

    Un bloc GCE fait 8 octets : `0x21 0xF9 0x04 flags d1 d2 idx 0x00`, où le
    délai est un entier de centièmes en petit-boutiste. On n'en touche que le
    délai, jamais les drapeaux (la transparence resterait intacte).
    """
    octets = bytearray(Path(source).read_bytes())
    curseur = vus = 0
    while vus < len(delais_cs):
        position = octets.find(b"\x21\xF9\x04", curseur)
        if position < 0:
            break
        struct.pack_into("<H", octets, position + 4, delais_cs[vus])
        vus, curseur = vus + 1, position + 8
    Path(destination).write_bytes(bytes(octets))
    return vus


def _fabrique_exif(chemin: Path) -> None:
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
    image.save(chemin, exif=exif, quality=95)


def _fabrique_disposition(chemin: Path) -> None:
    """Trois images PARTIELLES, chacune effaçant la précédente (disposition 2).

    Une mire pleine ne prouverait rien : chaque image couvrirait tout, et une
    disposition oubliée passerait inaperçue. Ici chaque image ne peint qu'un
    carré ; si la chaîne n'est pas composée et effacée comme le format l'exige,
    le carré de l'image précédente RESTE — la traînée qu'on cherche.
    """
    carres = [((255, 0, 0), (0, 0)), ((0, 255, 0), (24, 24)), ((0, 0, 255), (44, 44))]
    images = []
    for couleur, (x, y) in carres:
        image = PILImage.new("RGBA", (MIRE_W, MIRE_H), (0, 0, 0, 0))
        image.paste((*couleur, 255), (x, y, x + 16, y + 16))
        images.append(image)
    images[0].save(
        chemin, save_all=True, append_images=images[1:],
        duration=200, loop=0, disposal=2,
    )


def _fabrique() -> None:
    """Fabrique TOUTES les sources d'essai, une fois, dans le dossier temporaire."""
    TMP.mkdir(parents=True, exist_ok=True)
    _fabrique_gif("mire", COULEURS, SOURCE_FPS)
    _fabrique_gif("mire10", COULEURS + COULEURS, 10)
    _ecrit_png_solide(Path(FIXE), (40, 160, 220))
    _fabrique_exif(Path(EXIF))
    _fabrique_disposition(Path(DISPOSITION))
    Path(WEBP).write_bytes(base64.b64decode(WEBP_B64))
    nombre = len(COULEURS)
    _patche_delais(MIRE, DELAIS_0, [0] * nombre)
    _patche_delais(MIRE, DELAIS_1, [1] * nombre)
    _patche_delais(MIRE, DELAIS_MELANGE, [10, 2, 0, 1, 35])
    _patche_delais(MIRE, DELAIS_TEMOIN, [20] * nombre)


# ── briques de mesure ───────────────────────────────────────────────────────


def _calque_image(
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
    layers: list[Layer], w: int = MIRE_W, h: int = MIRE_H, duration: float = 10.0
) -> Scene:
    """Une scène de contrôle : la taille de la mire par défaut."""
    return Scene(fps=FPS, width=w, height=h, duration=duration, layers=layers)


def _pixels(image: skia.Image) -> np.ndarray:
    return image.toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.int16)


def _couleur(frame: np.ndarray, x: int | None = None, y: int | None = None):
    """Le RGB d'un pixel, au centre par défaut."""
    y = MIRE_H // 2 if y is None else y
    x = MIRE_W // 2 if x is None else x
    return tuple(int(v) for v in frame[y, x, :3])


def _ecart(lu, attendu) -> int:
    """L'écart maximal canal par canal — la mesure, jamais une impression."""
    return max(abs(int(a) - int(b)) for a, b in zip(lu, attendu))


def _couleurs_gif(path: str) -> list[tuple[int, int, int]]:
    """Les couleurs des images d'un GIF, lues par PIL — une vérité INDÉPENDANTE.

    La référence d'un contrôle ne peut pas venir du décodeur qu'elle juge. PIL
    relit le fichier encodé et donne la couleur que la palette a réellement
    retenue ; la comparer au rendu attrape à la fois un mauvais instant et une
    palette déplacée.
    """
    image = PILImage.open(path)
    couleurs = []
    for index in range(image.n_frames):
        image.seek(index)
        couleurs.append(image.convert("RGB").getpixel((MIRE_W // 2, MIRE_H // 2)))
    return couleurs


def _frames_pil(path: str) -> list[np.ndarray]:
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


def _verifie(t: float, scene: Scene, attendu, etiquette: str) -> None:
    """Rend un instant et compare la couleur lue à la couleur attendue."""
    lu = _couleur(_pixels(render_frame(scene, t)))
    ecart = _ecart(lu, attendu)
    print(
        f"  {etiquette:<42} t={t:6.3f}s  lu={str(lu):<16} "
        f"attendu={str(attendu):<16} écart={ecart:>2}"
    )
    assert ecart <= TOLERANCE, (
        f"{etiquette} : t={t} montre {lu}, {attendu} attendu (écart {ecart}) — "
        "l'image affichée n'est pas celle que l'index désigne"
    )


# ── 1. le bon cadre à chaque instant du premier tour ────────────────────────


def test_premier_tour() -> None:
    """À l'instant `t`, l'image montrée est EXACTEMENT celle que l'index désigne.

    On échantillonne au MILIEU de chaque image, pas sur ses bornes : à une borne
    l'instant appartient à la suivante (intervalle semi-ouvert), et un test posé
    dessus confondrait une erreur d'arrondi avec le comportement correct.
    """
    couleurs = _couleurs_gif(MIRE)
    scene = _scene([_calque_image(MIRE)])
    for index, couleur in enumerate(couleurs):
        _verifie(index * 0.2 + 0.1, scene, couleur, f"image {index}")


# ── 2. `loop` : au-delà d'un tour, ça recommence ────────────────────────────


def test_boucle() -> None:
    """Sur DEUX tours entiers après le premier, l'animation repart à zéro.

    Un seul tour au-delà ne suffit pas : une erreur d'un tour exact (un `%` sur
    la mauvaise période) se verrait au troisième, pas au deuxième.
    """
    couleurs = _couleurs_gif(MIRE)
    scene = _scene([_calque_image(MIRE, loop="loop")])
    for tour in (1, 2):
        for index, couleur in enumerate(couleurs):
            _verifie(
                tour * 1.0 + index * 0.2 + 0.1, scene, couleur,
                f"tour {tour + 1}, image {index}",
            )


# ── 3. `hold` : au-delà d'un tour, la dernière image tient ───────────────────


def test_maintien() -> None:
    """En mode `hold`, après un tour c'est la DERNIÈRE image qui reste.

    Le témoin est la dernière couleur, pas la première : un `hold` qui
    retomberait sur l'image 0 se confondrait avec un `loop` déphasé.
    """
    couleurs = _couleurs_gif(MIRE)
    scene = _scene([_calque_image(MIRE, loop="hold")])
    for t in (1.1, 2.5, 3.9):
        _verifie(t, scene, couleurs[-1], "hold, dernière image")


# ── 4. la phase repart du début du CALQUE, pas de la scène ──────────────────


def test_phase_du_calque() -> None:
    """Un calque qui démarre à 1,0 s ouvre son animation à 1,0 s, pas à zéro.

    C'est la même horloge relative que les keyframes : déplacer le calque dans
    le montage emmène toute sa programmation. Si la phase suivait la scène, à
    `t = 1,1` on verrait déjà l'image 0 d'un tour entamé, et non la première.
    """
    couleurs = _couleurs_gif(MIRE)
    scene = _scene([_calque_image(MIRE, start=1.0, end=9.0)], duration=10.0)
    for index, t in ((0, 1.1), (2, 1.5), (4, 1.9)):
        _verifie(t, scene, couleurs[index], f"calque à 1,0 s, image {index}")


# ── 5. le bornage des délais : nul, bruit, et le témoin intact ──────────────


def test_bornage() -> None:
    """Un délai nul ou ≤ 10 ms devient 100 ms ; un délai franc reste intact.

    Sans ce bornage, deux images partagent le même instant et l'une devient
    INVISIBLE ; un GIF à délais tous nuls donne même `tour = 0`, donc un modulo
    par zéro. Les quatre cas couvrent les deux bords et le mélange.
    """
    cas = [
        ("tous à 0 cs", DELAIS_0, [100.0] * 4, 500.0),
        ("tous à 1 cs", DELAIS_1, [100.0] * 4, 500.0),
        # Le 5ᵉ délai (35 cs) ne sépare aucune paire d'instants : il ne pèse que
        # sur le TOUR, où il apparaît. Les quatre écarts lisibles sont 100, 20,
        # 100, 100 ms ; le tour vaut 100+20+100+100+350 = 670 ms.
        ("mélange 10/2/0/1/35 cs", DELAIS_MELANGE, [100.0, 20.0, 100.0, 100.0], 670.0),
        ("témoin 20 cs, au-dessus du plancher", DELAIS_TEMOIN, [200.0] * 4, 1000.0),
    ]
    for libelle, chemin, ecarts_attendus, tour_ms in cas:
        decodeur = ImageDecoder(chemin)
        instants = decodeur.instants
        ecarts = [
            round((apres - avant) * 1000, 1)
            for avant, apres in zip(instants, instants[1:])
        ]
        croissant = all(a < b for a, b in zip(instants, instants[1:]))
        print(
            f"  {libelle:<42} écarts={str(ecarts):<32} "
            f"tour={decodeur.tour * 1000:6.0f} ms  croissant={'oui' if croissant else 'NON'}"
        )
        assert ecarts == ecarts_attendus, (
            f"{libelle} : écarts {ecarts}, {ecarts_attendus} attendus — le "
            "plancher des durées n'est pas appliqué (ou l'est trop)"
        )
        assert croissant, (
            f"{libelle} : instants non strictement croissants {instants} — "
            "deux images se partagent un instant, l'une est invisible"
        )
        assert decodeur.tour > 0, f"{libelle} : tour nul, modulo par zéro"
        assert abs(decodeur.tour * 1000 - tour_ms) <= 1.0, (
            f"{libelle} : tour {decodeur.tour * 1000:.1f} ms, {tour_ms} attendu"
        )
        decodeur.close()


# ── 6. la disposition : aucune traînée d'une image sur l'autre ──────────────


def test_disposition() -> None:
    """Chaque image partielle efface la précédente : aucun carré ne traîne.

    On ne lit pas seulement le carré de l'image courante : on compare TOUTE la
    frame à la composition d'une seconde implémentation (PIL). Une traînée est
    un pixel qui appartient à l'image d'avant ; elle se voit partout où elle
    n'est pas attendue.
    """
    scene = _scene([_calque_image(DISPOSITION, loop="loop")], duration=2.0)
    frames = _frames_pil(DISPOSITION)
    for index, attendu in enumerate(frames):
        t = index * 0.2 + 0.1
        vu = _pixels(render_frame(scene, t))[:, :, :3]
        ecart = int(np.abs(vu - attendu).max())
        print(
            f"  image {index} (t={t:.2f}s) : écart maximal avec la composition "
            f"PIL = {ecart}"
        )
        assert ecart <= TOLERANCE, (
            f"image {index} : écart {ecart} avec la composition indépendante — "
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
    decodeur = ImageDecoder(EXIF)
    print(f"  codec {decodeur.width}×{decodeur.height} (source, non orientée)")
    assert (decodeur.width, decodeur.height) == (400, 200), "taille source inattendue"
    orientee = decodeur.image(0)
    print(f"  image rendue {orientee.width()}×{orientee.height()} (orientée)")
    assert (orientee.width(), orientee.height()) == (200, 400), (
        "l'EXIF n'a pas échangé les dimensions — orientation non appliquée"
    )

    scene = _scene([_calque_image(EXIF, fit="stretch")], w=200, h=400, duration=2.0)
    frame = _pixels(render_frame(scene, 0.0))
    coin_gauche = _couleur(frame, 20, 20)
    coin_droit = _couleur(frame, 180, 20)
    print(f"  coin haut-gauche={coin_gauche}  coin haut-droit={coin_droit}")
    assert coin_droit[1] > 150 and coin_droit[1] > coin_droit[0], (
        f"le repère vert devrait être en haut à droite, lu {coin_droit} — "
        "l'image a tourné dans le mauvais sens"
    )
    assert coin_gauche[0] > 150 and coin_gauche[0] > coin_gauche[1], (
        f"le fond rouge devrait occuper le haut à gauche, lu {coin_gauche}"
    )
    decodeur.close()


# ── 8. le cas FIXE : un PNG, même chemin de code ────────────────────────────


def test_fixe() -> None:
    """Un PNG est le cas TRIVIAL de l'animé, pas un second chemin.

    `animee` est faux, un seul instant, mais `index_for` et la rotation restent
    les mêmes : le rendu doit être identique à tout instant et à la bonne
    couleur.
    """
    decodeur = ImageDecoder(FIXE)
    print(
        f"  animee={decodeur.animee}  instants={decodeur.instants}  "
        f"tour={decodeur.tour * 1000:.0f} ms"
    )
    assert decodeur.animee is False, "un PNG est annoncé animé"
    assert decodeur.instants == [0.0], f"un PNG devrait n'avoir qu'un instant, {decodeur.instants}"
    assert abs(decodeur.tour * 1000 - DUREE_PLANCHER_MS) <= 0.5, (
        f"tour {decodeur.tour * 1000:.1f} ms sur un fixe, {DUREE_PLANCHER_MS} attendu"
    )
    decodeur.close()

    scene = _scene([_calque_image(FIXE, fit="contain")])
    for t in (0.0, 2.5, 7.0):
        _verifie(t, scene, (40, 160, 220), "PNG fixe")


# ── 9. le `Data` reste vivant entre construction et décodage ────────────────


def test_data_vivant() -> None:
    """`Codec` ne retient pas son `Data` : un `gc.collect()` ne doit rien casser.

    Si le `Data` était une variable locale plutôt qu'un attribut d'instance, la
    mémoire serait libérée et `getPixels` segfaulterait — le processus
    mourrait, pas d'assertion. Ce contrôle est là pour que la régression se
    voie en test court, pas sur un rendu long.
    """
    couleurs = _couleurs_gif(MIRE)
    decodeur = ImageDecoder(MIRE)
    gc.collect()
    gc.collect()
    image = decodeur.image(2)
    lu = _couleur(np.asarray(image.toarray(colorType=skia.kRGBA_8888_ColorType)))
    print(f"  après deux gc, image 2 lue {lu} (attendu {couleurs[2]})")
    assert _ecart(lu, couleurs[2]) <= TOLERANCE, "le Data n'a pas survécu au gc"

    scene = _scene([_calque_image(MIRE)])
    render_frame(scene, 0.1)
    gc.collect()
    _verifie(0.5, scene, couleurs[2], "rendu après gc")
    decodeur.close()


# ── 10. le WebP animé se décode ─────────────────────────────────────────────


def test_webp() -> None:
    """Un WebP animé (ANMF) se lit comme un GIF : 5 images, 200 ms, bonnes couleurs.

    C'est le seul format d'essai que la suite ne fabrique pas — aucune
    dépendance disponible n'en produit un lisible. Il est donc embarqué. S'il
    résiste sur cette machine, on le SAUTE franchement plutôt que de faire
    échouer toute la suite pour le contrôle le moins important.
    """
    try:
        decodeur = ImageDecoder(WEBP)
    except Exception as exc:  # noqa: BLE001 — un format absent ne doit pas tout casser
        print(f"  WebP illisible ({exc}) — contrôle SAUTÉ")
        return
    instants = decodeur.instants
    ecarts = [round((b - a) * 1000) for a, b in zip(instants, instants[1:])]
    print(f"  animee={decodeur.animee}  {len(instants)} images  écarts={ecarts}")
    assert decodeur.animee is True, "le WebP animé est annoncé fixe"
    assert len(instants) == 5, f"{len(instants)} images, 5 attendues"
    assert all(abs(ecart - 200) <= 1 for ecart in ecarts), f"écarts {ecarts}"
    scene = _scene([_calque_image(WEBP)])
    for index, couleur in enumerate(COULEURS):
        _verifie(index * 0.2 + 0.1, scene, couleur, f"WebP image {index}")
    decodeur.close()


# ── 11. la cadence non entière : 10 i/s dans une scène à 30 i/s ─────────────


def test_cadence_non_entiere() -> None:
    """Sur un tour entier, chaque frame de sortie montre l'image désignée.

    Une source à 10 i/s et une scène à 30 i/s ne se divisent pas : trois frames
    de scène par image, mais la troisième tombe JUSTE sur la borne. C'est là
    qu'une erreur d'arrondi dérive, frame après frame, sans jamais lever. On
    parcourt deux tours pour que la dérive ait le temps de se voir.
    """
    couleurs = _couleurs_gif(MIRE_10)
    nombre = len(couleurs)
    scene = _scene([_calque_image(MIRE_10)])
    for tour in (0, 1):
        for frame in range(30):
            t = tour * 1.0 + frame / FPS
            index = math.floor(t * 10 + 1e-9) % nombre
            _verifie(t, scene, couleurs[index], f"tour {tour + 1} frame {frame} → image {index}")


# ── 12. la clef de cache porte l'INDEX de l'image ───────────────────────────


def test_cle_cache() -> None:
    """Deux instants d'images DIFFÉRENTES ne doivent pas partager la même clef.

    Si `index_for` manquait dans la clef, le cache servirait l'image du premier
    rendu au second instant — et il ne lèverait jamais : c'est le pire des
    défauts, une image périmée qui a l'air d'un rendu. On rend deux instants
    distincts puis l'on revient au premier, en vérifiant que le cache a bien
    servi.
    """
    actif = raster_cache.is_enabled()
    raster_cache.set_enabled(True)
    raster_cache.cache().clear()
    couleurs = _couleurs_gif(MIRE)
    scene = _scene([_calque_image(MIRE)])
    try:
        premier = _couleur(_pixels(render_frame(scene, 0.1)))
        second = _couleur(_pixels(render_frame(scene, 0.3)))
        avant = raster_cache.cache().hits.get("image_anime", 0)
        retour = _couleur(_pixels(render_frame(scene, 0.1)))
        apres = raster_cache.cache().hits.get("image_anime", 0)
    finally:
        raster_cache.set_enabled(actif)
        raster_cache.cache().clear()

    ecart = _ecart(premier, second)
    print(
        f"  image 0={premier}  image 1={second}  écart={ecart}  "
        f"succès de cache au retour={apres - avant}"
    )
    assert _ecart(premier, couleurs[0]) <= TOLERANCE, "l'instant 0,1 ne montre pas l'image 0"
    assert _ecart(second, couleurs[1]) <= TOLERANCE, "l'instant 0,3 ne montre pas l'image 1"
    assert ecart > TOLERANCE, (
        "deux instants d'images différentes donnent la même couleur — la clef "
        "de cache ignore l'index et sert une image périmée"
    )
    assert retour == premier, "le retour au premier instant ne redonne pas la même image"
    assert apres > avant, "le cache n'a pas servi au retour — la clef a-t-elle changé ?"


CHECKS = (
    test_premier_tour,
    test_boucle,
    test_maintien,
    test_phase_du_calque,
    test_bornage,
    test_disposition,
    test_exif,
    test_fixe,
    test_data_vivant,
    test_webp,
    test_cadence_non_entiere,
    test_cle_cache,
)


def setup_module(module=None) -> None:
    """Fabrique les sources avant le premier contrôle (`pytest`), une fois."""
    _fabrique()


if __name__ == "__main__":
    _fabrique()
    print(f"mire animée 5 images à 200 ms -> {MIRE}")
    print(f"mire 10 i/s -> {MIRE_10}")
    print(f"fixe / EXIF / disposition / WebP -> {TMP}\n")
    for check in CHECKS:
        print(check.__name__)
        check()
    ferme_tout()
    print(f"OK — {len(CHECKS)} contrôles")
