"""Contrôles des calques vidéo — le temps se vérifie EXACTEMENT.

    uv run pytest tests/oracles/test_video.py -s

Des assertions pures, sans framework ni fixture, sur le modèle de
`compositor/checks.py`.

Le contrôle central est la MIRE CODÉE EN COULEUR : une source où la frame `k`
est une couleur unie qui encode `k` (bleu = `k & 255`, vert = `k >> 8`),
encodée en ffv1 donc sans perte. « La bonne image au bon instant » devient
alors une égalité de couleur EXACTE, et un décalage d'une frame — l'erreur la
plus banale d'un décodeur, et la plus invisible sur de la vraie image — n'a
nulle part où se cacher. Le rouge y est une CONSTANTE : il n'encode rien, il
sert de témoin d'ordre des canaux, parce qu'une inversion rouge/bleu
déplacerait la constante et serait prise pour un décalage temporel.

Le second par ordre d'importance est SÉQUENTIEL CONTRE DÉSORDONNÉ : les mêmes
frames rendues dans l'ordre puis mélangées doivent être identiques au pixel.
C'est le seul oracle qui attrape une erreur d'ÉTAT du décodeur — un chemin
rapide qui avance d'une frame de trop, un repositionnement qui ne retombe pas
au bon endroit, un souvenir servi après la mort de son flux. Un décodeur
séquentiel qui mentirait sur sa position est indétectable autrement.
"""

import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import skia

from spell.io import decoder
from spell.io.decoder import PIXEL_FORMAT, decodeur
from spell.render.compositor import frames, render_frame
from spell.render.rasterizer import rasterize
from spell.scene import (
    Layer,
    Scene,
    Shadow,
    SolidFill,
    Stroke,
    Style,
    TitleContent,
    Transform,
    VideoContent,
)
from tests.polices import necessite_polices

# Les sources d'essai vivent dans un dossier temporaire PROPRE à la session :
# jamais dans l'arbre du dépôt, jamais un nom fixe partagé entre deux lancements.
_TMP = Path(tempfile.mkdtemp(prefix="spell_video_checks_"))

# Une source H.264 « réaliste » (High, B-frames, 1920×1080, 1380 frames à 30 i/s,
# comme un vrai clip) mais FABRIQUÉE de toutes
# pièces par ffmpeg (`testsrc2`) : aucun clip d'utilisateur n'entre dans `spell`.
# Elle porte ce que le contrôle lui demande — un flux qui RÉORDONNE vraiment.
REALISTE = _TMP / "synthetique_h264.mp4"
REALISTE_N = 1380

MIRE = str(_TMP / "video_checks_mire.mkv")
MIRE_W, MIRE_H, MIRE_N = 64, 64, 300
# Le rouge n'encode rien : c'est le témoin d'ordre des canaux (voir en tête).
TEMOIN_ROUGE = 77

# La mire de CADRAGE : 16:9, une seule frame, des marqueurs aux bords gauche et
# droit. C'est par eux qu'on distingue `cover` de `stretch` — tous deux
# remplissent la boîte, mais `cover` a ROGNÉ les bords, donc les marqueurs
# disparaissent. Sans eux, les deux ajustements rendraient la même mesure.
# Une mire à 24 i/s, pour une scène qui en fait 30 : les deux cadences ne
# coïncident pas toujours, et c'est la cadence de la SOURCE qui doit convertir
# l'instant en index — s'appuyer sur celle de la scène marcherait sur tout ce
# qui précède et casserait au premier rush importé.
MIRE_24 = str(_TMP / "video_checks_mire24.mkv")
MIRE_24_FPS, MIRE_24_N = 24.0, 120

# La mire à cadence VARIABLE : les frames que la source garde, sur une seconde
# à 30 i/s, et le filtre `select` qui les retient. Les deux disent la MÊME
# chose — l'une pour ffmpeg, l'autre pour l'oracle — et elles sont vérifiées
# l'une contre l'autre à la fabrication plutôt que supposées d'accord.
MIRE_VFR = str(_TMP / "video_checks_mire_vfr.mkv")
VFR_PLEIN = str(_TMP / "video_checks_mire_vfr_plein.mkv")
VFR_SOURCE_N = 30
VFR_SELECT = "lt(n,5)+between(n,12,14)+gte(n,25)"
VFR_GARDEES = (0, 1, 2, 3, 4, 12, 13, 14, 25, 26, 27, 28, 29)
# Le pas d'horodatage du Matroska, en secondes (vérifié : `time_base` 1/1000).
# L'horodatage stocké est l'arrondi de l'instant réel, donc un instant nominal
# peut se présenter jusqu'à un DEMI-pas sous l'horodatage de sa propre frame —
# la frame 14 d'une source à 30 i/s est datée 0,467 s quand 14/30 vaut
# 0,466667. C'est une propriété du CONTENEUR, pas du décodeur : l'oracle doit
# l'accorder lui aussi, sinon il reprocherait au décodeur d'avoir raison.
VFR_TICK = 0.001

CADRAGE = str(_TMP / "video_checks_cadrage.mkv")
CAD_W, CAD_H = 320, 180
MARQUEUR = 16  # largeur des bandes-marqueurs, en pixels source
FPS = 30.0


# ── fabrication des sources de contrôle ─────────────────────────────────────


def _encode_bgr0(
    path: str, width: int, height: int, images, fps: float = FPS
) -> None:
    """Pousse des frames `bgr0` brutes dans un ffv1 SANS PERTE.

    Sans perte et sans conversion : `bgr0` entre, `bgr0` sort, donc la couleur
    qu'on a écrite est au bit celle qu'on relira. Une mire en H.264 serait
    inutilisable — le sous-échantillonnage de chrominance déplacerait les
    valeurs et l'égalité exacte n'aurait plus de sens.
    """
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", PIXEL_FORMAT,
            "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "-", "-an", "-c:v", "ffv1", "-pix_fmt", PIXEL_FORMAT, path,
        ],
        stdin=subprocess.PIPE,
    )
    for octets in images:
        proc.stdin.write(octets)
    proc.stdin.close()
    assert proc.wait() == 0, f"la fabrication de {path} a échoué"


def _couleur_mire(k: int) -> tuple[int, int, int]:
    """La couleur de la frame `k` : `(bleu, vert, rouge)` en ordre `bgr0`."""
    return (k & 255, (k >> 8) & 255, TEMOIN_ROUGE)


def _frames_mire(nombre: int):
    """Les `nombre` premières frames de la mire, en octets `bgr0` bruts."""
    return (
        bytes([*_couleur_mire(k), 255]) * (MIRE_W * MIRE_H)
        for k in range(nombre)
    )


def _fabrique_mire() -> None:
    _encode_bgr0(MIRE, MIRE_W, MIRE_H, _frames_mire(MIRE_N))


def _fabrique_mire_24() -> None:
    _encode_bgr0(
        MIRE_24, MIRE_W, MIRE_H, _frames_mire(MIRE_24_N), fps=MIRE_24_FPS
    )


def _fabrique_mire_vfr() -> None:
    """La mire codée en couleur, mais à cadence VARIABLE — et sans perte.

    Deux temps, parce que du rawvideo n'a pas d'horodatage : on écrit d'abord
    une seconde de mire régulière, puis on en JETTE des frames en laissant
    passer les horodatages des survivantes (`-fps_mode passthrough`). Les
    écarts cessent alors d'être égaux sans qu'une seule couleur ait bougé —
    ffv1 `bgr0` des deux côtés, donc l'égalité de couleur exacte tient encore.

    La silhouette obtenue est celle d'un enregistrement d'écran : un début
    dense, un trou, une bouffée, un grand trou, une fin dense. Et le conteneur
    continue d'annoncer 30 i/s (vérifié) alors que le fichier n'a que 13 images
    pour une seconde — c'est exactement ce mensonge que l'ancien calcul croyait.
    """
    _encode_bgr0(VFR_PLEIN, MIRE_W, MIRE_H, _frames_mire(VFR_SOURCE_N))
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", VFR_PLEIN,
            "-vf", f"select='{VFR_SELECT}'",
            "-fps_mode", "passthrough",
            "-an", "-c:v", "ffv1", "-pix_fmt", PIXEL_FORMAT, MIRE_VFR,
        ],
        check=True,
    )


def _fabrique_cadrage() -> None:
    """Une frame 16:9 : marqueur vert à gauche, rouge à droite, gris au milieu."""
    ligne = (
        bytes([0, 255, 0, 255]) * MARQUEUR
        + bytes([128, 128, 128, 255]) * (CAD_W - 2 * MARQUEUR)
        + bytes([0, 0, 255, 255]) * MARQUEUR
    )
    _encode_bgr0(CADRAGE, CAD_W, CAD_H, [ligne * CAD_H])


# ── briques de mesure ───────────────────────────────────────────────────────


def _pixels(image: skia.Image) -> np.ndarray:
    return image.toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.int16)


def _calque_video(
    path: str = MIRE,
    source_start: float = 0.0,
    start: float = 0.0,
    end: float = 10.0,
    fit: str = "stretch",
    x: float = 0.0,
    y: float = 0.0,
    w: float = 100.0,
    h: float = 100.0,
    **kw,
) -> Layer:
    return Layer(
        id="v", kind="video", z=0, start=start, end=end,
        x=x, y=y, width=w, height=h,
        content=VideoContent(path=path, source_start=source_start, fit=fit),
        **kw,
    )


def _scene(layers: list[Layer], w: int = MIRE_W, h: int = MIRE_H,
           duration: float = 10.0) -> Scene:
    return Scene(width=w, height=h, fps=FPS, duration=duration, layers=layers)


def _k_lu(frame: np.ndarray, x: int = MIRE_W // 2, y: int = MIRE_H // 2) -> int:
    """Le `k` que la couleur du pixel central encode — et le témoin vérifié.

    Le témoin rouge est contrôlé ICI plutôt que dans un contrôle à part : une
    inversion rouge/bleu se présenterait comme un `k` absurde, et on veut que
    le message nomme la vraie cause au lieu de parler d'un décalage temporel.
    """
    r, g, b = (int(v) for v in frame[y, x, :3])
    assert r == TEMOIN_ROUGE, (
        f"témoin rouge lu à {r} au lieu de {TEMOIN_ROUGE} — "
        f"ordre des canaux faux (rgb0 au lieu de bgr0 ?), pixel RGB=({r},{g},{b})"
    )
    return b + (g << 8)


def _ffmpeg_extrait(path: str, index: int, width: int, height: int) -> bytes:
    """Les octets `bgr0` de la frame `index`, par une commande ffmpeg DIRECTE.

    La référence d'un contrôle ne peut pas être produite par le code qu'elle
    juge : cette extraction n'emprunte rien au décodeur — pas son processus
    persistant, pas son repositionnement biaisé, pas son tampon. `trim` compte
    les frames lui-même depuis le début du flux, ce qui est lent mais
    indiscutable.
    """
    octets = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", path,
            "-vf", f"trim=start_frame={index}:end_frame={index + 1}",
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", PIXEL_FORMAT, "-",
        ],
        capture_output=True, check=True,
    ).stdout
    attendu = width * height * 4
    assert len(octets) == attendu, (
        f"frame {index} : {len(octets)} octets extraits, {attendu} attendus"
    )
    return octets


def _enfants_ffmpeg() -> list[str]:
    """Les PID des processus ffmpeg encore enfants de celui-ci."""
    trouve = subprocess.run(
        ["pgrep", "-P", str(os.getpid()), "ffmpeg"],
        capture_output=True, text=True, check=False,
    )
    return [pid for pid in trouve.stdout.split() if pid]


def _rss_ko() -> int:
    """La mémoire résidente du processus, en Ko, lue dans `/proc`."""
    for ligne in Path("/proc/self/status").read_text().splitlines():
        if ligne.startswith("VmRSS:"):
            return int(ligne.split()[1])
    raise RuntimeError("VmRSS introuvable")


# ── 1. la mire : le temps vérifié EXACTEMENT ────────────────────────────────


def test_mire_temps() -> None:
    """À l'instant `t`, le calque montre EXACTEMENT la frame attendue.

    Les quatre situations que le modèle doit porter séparément : source alignée
    sur le montage, source décalée (`source_start`), calque qui ne commence pas
    à `t = 0`, et les deux bouts de l'extrait. Les trois premières se
    confondent quand le montage commence à zéro — c'est justement le cas sur
    lequel il ne faut PAS s'appuyer.
    """
    # (libellé, source_start, layer.start, t, k attendu)
    cas = [
        ("source_start=0, calque à 0", 0.0, 0.0, 0.0, 0),
        ("source_start=0, calque à 0", 0.0, 0.0, 1.0, 30),
        ("source_start=0, calque à 0", 0.0, 0.0, 3.0, 90),
        ("source_start non nul", 1.0, 0.0, 0.0, 30),
        ("source_start non nul", 1.0, 0.0, 2.0, 90),
        ("source_start fractionnaire", 0.5, 0.0, 0.0, 15),
        ("calque décalé", 0.0, 1.0, 1.0, 0),
        ("calque décalé", 0.0, 1.0, 2.5, 45),
        ("calque ET source décalés", 2.0, 1.0, 1.0, 60),
        ("calque ET source décalés", 2.0, 1.0, 3.0, 120),
        ("première frame de l'extrait", 0.0, 0.0, 0.0, 0),
        ("dernière frame de l'extrait", 0.0, 0.0, (MIRE_N - 1) / FPS, MIRE_N - 1),
    ]
    for libelle, source_start, start, t, attendu in cas:
        layer = _calque_video(source_start=source_start, start=start, end=99.0)
        vu = _k_lu(_pixels(render_frame(_scene([layer], duration=99.0), t)))
        print(
            f"  {libelle:<30} t={t:<7.4f} source={source_start:<4} "
            f"calque={start:<4} → frame {vu} (attendu {attendu})"
        )
        assert vu == attendu, (
            f"{libelle} : t={t} montre la frame {vu}, {attendu} attendue — "
            f"décalage de {vu - attendu} frame(s)"
        )

    # Le gel en fin de source : au-delà du dernier index la source n'a plus
    # rien, et c'est sa dernière image qui reste — pas du noir, qu'on prendrait
    # pour un bug de rendu.
    apres = _k_lu(_pixels(render_frame(
        _scene([_calque_video(end=99.0)], duration=99.0), (MIRE_N + 50) / FPS
    )))
    print(f"  au-delà de la source           → frame {apres} (gel sur {MIRE_N - 1})")
    assert apres == MIRE_N - 1, f"après la fin : frame {apres}"


def test_cadence_differente() -> None:
    """Une source à 24 i/s dans une scène à 30 i/s montre quand même la bonne frame.

    C'est la cadence de la SOURCE qui convertit un instant en index, jamais
    celle de la scène. Tous les contrôles ci-dessus utilisent une source à 30
    i/s dans une scène à 30 i/s, où les deux se confondent : sans ce
    contrôle-là, prendre la mauvaise des deux passerait inaperçu.
    """
    dec = decodeur(MIRE_24)
    print(f"  source sondée à {dec.fps} i/s, {dec.frames} frames")
    assert dec.fps == MIRE_24_FPS, f"cadence sondée {dec.fps}"
    scene = _scene([_calque_video(path=MIRE_24, end=99.0)], duration=99.0)
    for frame_scene in (0, 15, 30, 45, 75):
        t = frame_scene / FPS
        attendu = int(t * MIRE_24_FPS + 1e-9)
        vu = _k_lu(_pixels(render_frame(scene, t)))
        print(f"  frame de scène {frame_scene:3d} (t={t:.4f}) → frame source "
              f"{vu:3d} (attendu {attendu})")
        assert vu == attendu, (
            f"t={t} : frame source {vu}, {attendu} attendue — la cadence de la "
            "scène est-elle utilisée au lieu de celle de la source ?"
        )
    decoder.ferme_tout()


# ── 1 ter. l'index est en ordre de PRÉSENTATION ─────────────────────────────


def _pts_demuxes(path: str) -> list[float]:
    """Les instants de présentation DANS L'ORDRE OÙ LE CONTENEUR LES REND.

    Un démultiplexage nu, par une commande ffprobe à part, sans rien emprunter
    au décodeur : la référence d'un contrôle ne peut pas venir du code qu'elle
    juge. Un `pts_time` à `N/A` est ignoré ici — le cas est l'affaire du
    décodeur, pas celle de ce contrôle-ci.
    """
    sortie = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "packet=pts_time", "-of", "csv=p=0", path,
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    return [
        float(ligne) for ligne in sortie.split()
        if ligne and ligne != "N/A"
    ]


def test_index_trie() -> None:
    """L'index est trié par instant de présentation, la source ne l'est PAS.

    C'est le piège central de l'indexation par horodatage, et il est
    SILENCIEUX : un démultiplexeur rend les paquets en ordre de DÉCODAGE, parce
    qu'une image B se décode après l'image qu'elle précède à l'écran. Un index
    non trié n'empêche rien de fonctionner — les images se décodent, les
    couleurs sont justes — il rend simplement une frame voisine mais fausse.

    Les deux moitiés comptent. Que l'index SOIT trié ne prouve rien tout seul :
    sur un flux intra-seul (nos mires ffv1) l'ordre de décodage est déjà
    l'ordre de présentation, donc oublier le tri passerait inaperçu. Il faut
    donc aussi montrer qu'au moins une source RÉORDONNE vraiment, sans quoi ce
    contrôle est un contrôle toujours vert.
    """
    sources = [("mire", MIRE), ("mire VFR", MIRE_VFR), ("mire 24 i/s", MIRE_24)]
    if REALISTE.exists():
        sources.append(("source H.264 réaliste", str(REALISTE)))

    reordonne = []
    for libelle, path in sources:
        brut = _pts_demuxes(path)
        index = decodeur(path).instants
        trie = sorted(brut)
        desordre = sum(a != b for a, b in zip(brut, trie))
        reordonne.append(desordre > 0)
        print(f"  {libelle:<22} {len(index):5d} frames │ "
              f"{desordre:4d} paquets hors ordre de présentation à la sortie "
              f"du démultiplexeur")
        assert index == sorted(index), (
            f"{libelle} : l'index n'est pas trié — le tri par horodatage de "
            "présentation a-t-il été oublié ?"
        )
        assert len(index) == len(brut) and all(
            abs(a - b) <= 1e-6 for a, b in zip(index, trie)
        ), (
            f"{libelle} : l'index ne reprend pas les horodatages démultiplexés "
            "remis en ordre"
        )

    print(f"  {sum(reordonne)} source(s) sur {len(sources)} réordonnent vraiment")
    assert any(reordonne), (
        "aucune source de contrôle ne sort en désordre : le tri n'est gardé par "
        "rien ici, et l'oublier ne serait attrapé que par l'aller-retour "
        "bit-exact sur la source H.264 réaliste (absente ?)"
    )
    decoder.ferme_tout()


# ── 1 bis. la cadence VARIABLE : l'avant/après ──────────────────────────────


def _instant_vfr(rang: int) -> float:
    """L'instant de présentation de la frame de rang `rang` de la mire VFR.

    Par CONSTRUCTION, et non en interrogeant le fichier : la frame de rang
    `rang` est la `VFR_GARDEES[rang]`-ième d'une source à 30 i/s, donc elle
    porte son horodatage, que le Matroska arrondit à la milliseconde. Un oracle
    qui lirait l'index du décodeur ne jugerait plus rien.
    """
    return round(VFR_GARDEES[rang] / FPS / VFR_TICK) * VFR_TICK


def _rang_correct_vfr(t: float) -> int:
    """Le rang de la frame VISIBLE à l'instant `t` — la vérité attendue.

    « Visible » veut dire : la DERNIÈRE frame dont l'instant de présentation ne
    dépasse pas `t`. On ne peut pas se fier à `pts + durée` : la mire VFR porte
    des durées de paquet toutes égales à 0,033 s (vérifié) alors que ses écarts
    réels vont jusqu'à 0,367 s, donc les intervalles `[pts, pts + durée)`
    laissent de grands TROUS où aucune frame ne serait visible. Une frame tient
    l'écran jusqu'à la suivante, pas jusqu'à la fin de sa durée annoncée.
    """
    visibles = [
        rang for rang in range(len(VFR_GARDEES))
        if _instant_vfr(rang) <= t + VFR_TICK / 2
    ]
    return visibles[-1] if visibles else 0


def _rang_ancien_vfr(t: float, dec) -> int:
    """Le rang que l'ANCIEN calcul réclamait : `floor(t × fps)`, borné.

    Reproduit à l'identique, epsilon compris, pour que la colonne « avant » du
    tableau soit celle qui tournait vraiment et non une caricature.
    """
    return max(0, min(math.floor(t * dec.fps + 1e-6), dec.frames - 1))


def test_mire_vfr() -> None:
    """Sur une source à cadence VARIABLE, l'index montre la bonne frame.

    C'est l'avant/après de la correction, et il se lit en couleurs : la frame
    de rang `r` de la mire VFR est la couleur qui encode `VFR_GARDEES[r]`, donc
    « quelle frame est affichée » est une égalité EXACTE, pas une impression.

    L'ancien calcul y dérivait silencieusement — le conteneur annonce 30 i/s,
    le fichier n'a que 13 images pour une seconde — et le tableau donne, pour
    chaque instant, la frame qu'il réclamait, celle que l'index rend, et celle
    qui est juste. On vérifie les DEUX directions : que le nouvel index a
    raison partout, et que l'ancien calcul avait tort quelque part. Sans la
    seconde, la mire VFR pourrait être un fichier où rien ne se joue.
    """
    dec = decodeur(MIRE_VFR)
    print(f"  source annoncée à {dec.fps} i/s, index de {dec.frames} frames "
          f"pour {VFR_SOURCE_N / FPS:.3f} s")
    assert dec.frames == len(VFR_GARDEES), (
        f"index de {dec.frames} frames, {len(VFR_GARDEES)} attendues — la mire "
        "VFR n'a pas la silhouette prévue"
    )

    scene = _scene([_calque_video(path=MIRE_VFR, end=99.0)], duration=99.0)
    instants = (0.0, 0.100, 4 / FPS, 0.200, 0.300, 0.400, 14 / FPS,
                0.500, 0.700, 0.850, 0.900, 29 / FPS)
    derives = 0
    for t in instants:
        correct = _rang_correct_vfr(t)
        ancien = _rang_ancien_vfr(t, dec)
        nouveau = VFR_GARDEES.index(_k_lu(_pixels(render_frame(scene, t))))
        ecart = _instant_vfr(ancien) - _instant_vfr(correct)
        derives += ecart != 0.0
        print(
            f"  t={t:.4f} s │ avant rang {ancien:2d} à {_instant_vfr(ancien):.3f} s"
            f" │ après rang {nouveau:2d} à {_instant_vfr(nouveau):.3f} s"
            f" │ correct rang {correct:2d} à {_instant_vfr(correct):.3f} s"
            f" │ dérive d'avant {ecart:+.3f} s"
        )
        assert nouveau == correct, (
            f"t={t} : l'index montre le rang {nouveau} "
            f"({_instant_vfr(nouveau):.3f} s), le rang {correct} "
            f"({_instant_vfr(correct):.3f} s) est visible à cet instant"
        )
    print(f"  {derives} des {len(instants)} instants dérivaient avant la correction")
    assert derives >= len(instants) // 2, (
        f"l'ancien calcul ne dérivait que sur {derives} instants — la mire VFR "
        "ne met plus le défaut en évidence, le contrôle ne prouve rien"
    )
    decoder.ferme_tout()


# ── 2. séquentiel contre accès direct : l'état du décodeur ──────────────────


def test_sequentiel_vs_direct() -> None:
    """Les mêmes frames, dans l'ordre puis mélangées → identiques AU PIXEL.

    Le mélange contient des doublons exprès : ils sollicitent le souvenir de la
    dernière frame rendue, qui est la seule optimisation capable de servir une
    image périmée sans que rien ne le signale.
    """
    scene = _scene([_calque_video(end=99.0)], duration=99.0)
    indices = list(range(120))

    decoder.ferme_tout()
    ordonne = {k: _pixels(render_frame(scene, k / FPS)) for k in indices}

    melange = indices + indices[:30]
    random.Random(1234).shuffle(melange)
    decoder.ferme_tout()

    ecarts = 0
    for k in melange:
        frame = _pixels(render_frame(scene, k / FPS))
        if not (frame == ordonne[k]).all():
            ecarts += 1
            vu, att = _k_lu(frame), _k_lu(ordonne[k])
            print(f"    frame {k} : désordre montre {vu}, l'ordre montrait {att}")
    print(
        f"  {len(indices)} frames dans l'ordre, {len(melange)} en désordre "
        f"(dont {len(melange) - len(indices)} doublons) → {ecarts} divergence(s)"
    )
    assert ecarts == 0, f"{ecarts} frames diffèrent entre ordre et désordre"

    # Et le désordre doit montrer la BONNE frame, pas seulement la même qu'un
    # parcours ordonné également faux : les deux chemins pourraient se tromper
    # ensemble, la mire est là pour trancher dans l'absolu.
    faux = [k for k in melange if _k_lu(ordonne[k]) != k]
    assert not faux, f"frames dont la couleur ne correspond pas à l'index : {faux[:5]}"
    print("  et chacune encode bien son propre index (mire absolue)")


# ── 3. l'aller-retour bit-exact sur une source H.264 réaliste ───────────────────────


def test_aller_retour_exact() -> None:
    """Sans redimensionnement, le calque pose EXACTEMENT les octets d'ffmpeg.

    Scène 1920×1080, calque plein cadre, `stretch` : la boîte est la source
    pixel pour pixel, donc rien ne doit redimensionner ni convertir. L'égalité
    au bit n'est alors pas une chance, elle est structurelle — et c'est elle qui
    prouve que `bgr0` des deux côtés ne cache aucune permutation de canaux.
    """
    if not REALISTE.exists():
        print(f"  source H.264 réaliste absente ({REALISTE}) — contrôle SAUTÉ")
        return

    dec = decodeur(str(REALISTE))
    largeur, hauteur = dec.width, dec.height
    scene = _scene(
        [_calque_video(path=str(REALISTE), end=99.0, fit="stretch")],
        w=largeur, h=hauteur, duration=99.0,
    )
    for index in (0, 1, 37, 400, 1379):
        attendu = _ffmpeg_extrait(str(REALISTE), index, largeur, hauteur)
        raster = rasterize(scene.layers[0], largeur, hauteur, index / FPS)
        vu = raster.image.tobytes()
        if vu == attendu:
            print(f"  frame {index:5d} : {len(vu)} octets IDENTIQUES au bit")
            continue
        a = np.frombuffer(attendu, dtype=np.uint8).astype(np.int16)
        b = np.frombuffer(vu, dtype=np.uint8).astype(np.int16)
        ecart = np.abs(b - a)
        touches = int((ecart.reshape(-1, 4).max(axis=1) > 0).sum())
        par_canal = ecart.reshape(-1, 4).max(axis=0)
        raise AssertionError(
            f"frame {index} non bit-exacte : écart max par canal "
            f"B={par_canal[0]} G={par_canal[1]} R={par_canal[2]} "
            f"filler={par_canal[3]}, {touches} pixels touchés sur "
            f"{largeur * hauteur} ({touches / (largeur * hauteur):.4%})"
        )
    decoder.ferme_tout()


# ── 3 bis. l'image décodée est VRAIMENT opaque ──────────────────────────────


def test_remplissage_opaque() -> None:
    """Une frame décodée couvre ce qu'elle recouvre, quel que soit son remplissage.

    Ce contrôle garde le piège le plus coûteux du décodeur. Le 4ᵉ octet de
    `bgr0` est du remplissage et ffmpeg n'en garantit pas la valeur : 0xFF sur
    un décodage H.264, 0x00 sur un ffv1 — justement le conteneur des mires
    ci-dessus. Si le décodeur laisse passer un remplissage nul, Skia lit
    l'image comme transparente.

    Et le défaut est SILENCIEUX sur le chemin le plus naturel : posée sans
    redimensionner, l'image garde quand même ses couleurs sur fond noir. Il ne
    se révèle qu'à l'échelle. On teste donc les DEUX poses, sur un fond
    magenta qu'une image réellement opaque doit masquer entièrement.
    """
    for libelle, boite in (("pose directe", (CAD_W, CAD_H)),
                           ("pose redimensionnée", (CAD_W // 2, CAD_H * 2))):
        box_w, box_h = boite
        raster = rasterize(
            _calque_video(path=CADRAGE, end=99.0, fit="stretch"),
            box_w, box_h, 0.0,
        )
        surface = skia.Surface(box_w, box_h)
        canvas = surface.getCanvas()
        canvas.clear(skia.ColorMAGENTA)
        canvas.drawImage(raster.image, 0, 0)
        frame = _pixels(surface.makeImageSnapshot())
        # Le magenta est le seul endroit du plan où rouge et bleu sont hauts et
        # le vert nul : la mire n'en contient aucun, il ne peut venir que du fond.
        traverse = int((
            (frame[:, :, 0] > 200) & (frame[:, :, 1] < 60) & (frame[:, :, 2] > 200)
        ).sum())
        print(f"  {libelle:<22} boîte {box_w}×{box_h} : "
              f"{traverse} px de fond visibles à travers l'image")
        assert traverse == 0, (
            f"{libelle} : {traverse} px laissent voir le fond — l'octet de "
            "remplissage de bgr0 est pris pour un alpha transparent"
        )
    decoder.ferme_tout()


# ── 4. les trois ajustements, mesurés sur les pixels ────────────────────────


def _geometrie_fit(fit: str, box_w: int, box_h: int) -> dict:
    """Ce que les PIXELS racontent d'un ajustement — jamais ce que dit le modèle."""
    scene = _scene(
        [_calque_video(path=CADRAGE, end=99.0, fit=fit)],
        w=box_w, h=box_h, duration=99.0,
    )
    frame = _pixels(render_frame(scene, 0.0))
    peint = frame[:, :, :3].max(axis=2) > 0
    ys, xs = np.nonzero(peint)
    # Les marqueurs sont les bords de la SOURCE : vert pur à gauche, rouge pur
    # à droite. Leur présence dit si les côtés ont survécu au cadrage.
    vert = (frame[:, :, 1] > 200) & (frame[:, :, 0] < 60) & (frame[:, :, 2] < 60)
    rouge = (frame[:, :, 0] > 200) & (frame[:, :, 1] < 60) & (frame[:, :, 2] < 60)
    return {
        "remplissage": peint.sum() / (box_w * box_h),
        "hauteur": int(ys.max() - ys.min() + 1),
        "largeur": int(xs.max() - xs.min() + 1),
        "marqueurs": bool(vert.any()) and bool(rouge.any()),
    }


def _verifie_cover(mesure: dict, box_w: int, box_h: int) -> None:
    """Remplit toute la boîte, et a ROGNÉ les côtés.

    C'est le rognage qui sépare `cover` de `stretch` : tous deux remplissent la
    boîte, seul `cover` perd les bords de la source.
    """
    assert mesure["remplissage"] == 1.0, "cover laisse des trous"
    assert not mesure["marqueurs"], (
        "cover n'a rien rogné : les bords de la source sont encore là"
    )


def _verifie_contain(mesure: dict, box_w: int, box_h: int) -> None:
    """Laisse des bandes, et conserve toute la LARGEUR de la source."""
    attendu = round(box_w * CAD_H / CAD_W)
    assert mesure["remplissage"] < 1.0, "contain ne laisse aucune bande"
    assert mesure["largeur"] == box_w, (
        f"contain : largeur peinte {mesure['largeur']}, boîte {box_w}"
    )
    assert abs(mesure["hauteur"] - attendu) <= 1, (
        f"contain : hauteur peinte {mesure['hauteur']}, {attendu} attendue"
    )
    assert mesure["marqueurs"], "contain a rogné les bords, il ne doit pas"


def _verifie_stretch(mesure: dict, box_w: int, box_h: int) -> None:
    """Remplit toute la boîte EN GARDANT les bords : il déforme au lieu de rogner."""
    assert mesure["remplissage"] == 1.0, "stretch laisse des trous"
    assert mesure["marqueurs"], "stretch a rogné au lieu de déformer"


def test_ajustements() -> None:
    """Une source 16:9 dans une boîte 9:16 : `cover` rogne, `contain` bande, `stretch` déforme."""
    box_w, box_h = 180, 320  # 9:16, et la source de cadrage est 16:9
    verificateurs = {
        "cover": _verifie_cover,
        "contain": _verifie_contain,
        "stretch": _verifie_stretch,
    }
    for fit, verifie in verificateurs.items():
        mesure = _geometrie_fit(fit, box_w, box_h)
        print(
            f"  {fit:<8} remplissage {mesure['remplissage']:7.2%}  "
            f"zone peinte {mesure['largeur']}×{mesure['hauteur']}  "
            f"marqueurs de bord {'présents' if mesure['marqueurs'] else 'rognés'}"
        )
        verifie(mesure, box_w, box_h)


# ── 5. les bornes temporelles ───────────────────────────────────────────────


def test_bornes_temporelles() -> None:
    """Un calque vidéo sur `[1.0, 2.0)` à 30 i/s occupe exactement les frames 30 à 59."""
    scene = _scene([_calque_video(start=1.0, end=2.0)], duration=3.0)
    occupees = [
        k for k in range(round(scene.duration * FPS))
        if _pixels(render_frame(scene, k / FPS))[:, :, :3].max() > 0
    ]
    print(f"  frames non noires : {occupees[0]} à {occupees[-1]} ({len(occupees)} frames)")
    assert occupees == list(range(30, 60)), (
        f"occupées {occupees[0]}..{occupees[-1]}, 30..59 attendues "
        "— borne semi-ouverte [start, end) non respectée"
    )


# ── 6. aucun processus ffmpeg orphelin ──────────────────────────────────────


def test_aucun_processus_orphelin() -> None:
    """Un processus ouvert PENDANT le parcours, aucun APRÈS.

    Les deux moitiés comptent autant : zéro processus après le rendu prouve
    qu'on ne fuit pas, mais un seul processus pendant le rendu prouve qu'on
    n'en lance pas un par frame — le piège que ce module existe pour éviter.
    """
    decoder.ferme_tout()
    avant = _enfants_ffmpeg()
    assert not avant, f"des ffmpeg traînaient déjà : {avant}"

    scene = _scene([_calque_video(end=2.0)], duration=2.0)
    sequence = frames(scene)
    next(sequence)
    pendant = _enfants_ffmpeg()
    for _ in range(20):
        next(sequence)
    encore = _enfants_ffmpeg()
    print(f"  pendant le parcours : {len(pendant)} ffmpeg, après 21 frames : "
          f"{len(encore)} — et les mêmes PID : {pendant == encore}")
    assert len(pendant) == 1, f"{len(pendant)} processus pour une source"
    assert pendant == encore, (
        f"le processus a changé entre la frame 1 et la 21 ({pendant} → {encore}) "
        "— une invocation d'ffmpeg par frame ?"
    )

    list(sequence)  # on épuise la séquence : `frames` doit refermer en sortant
    apres = _enfants_ffmpeg()
    print(f"  après épuisement de `frames()` : {len(apres)} ffmpeg")
    assert not apres, f"processus orphelins après rendu : {apres}"


# ── 7. la mémoire ne croît pas avec la durée ────────────────────────────────


def test_memoire_constante() -> None:
    """Rendre 600 frames ne doit pas faire enfler la mémoire résidente."""
    scene = _scene([_calque_video(end=99.0)], duration=20.0)
    sequence = frames(scene)
    for _ in range(100):  # rodage : les allocations initiales ne comptent pas
        next(sequence)
    depart = _rss_ko()
    jalons = []
    for k in range(500):
        next(sequence)
        if (k + 1) % 125 == 0:
            jalons.append((k + 101, _rss_ko()))
    decoder.ferme_tout()
    for rendues, rss in jalons:
        print(f"  {rendues:4d} frames rendues : RSS {rss / 1024:8.1f} Mo "
              f"({(rss - depart) / 1024:+.1f} Mo)")
    croissance = (jalons[-1][1] - depart) / 1024
    assert croissance < 20.0, (
        f"la mémoire a crû de {croissance:.1f} Mo sur 500 frames — "
        "quelque chose retient les frames"
    )


# ── 8. le Transform traverse la vidéo ───────────────────────────────────────


def _barycentre(frame: np.ndarray) -> tuple[float, float]:
    poids = frame[:, :, :3].max(axis=2).astype(np.float64)
    ys, xs = np.nonzero(poids)
    masse = poids[ys, xs]
    total = masse.sum()
    return (
        float((xs * masse).sum() / total + 0.5),
        float((ys * masse).sum() / total + 0.5),
    )


def test_transform_video() -> None:
    """Rotation, échelle et opacité sur un calque VIDÉO, vérifiées en nombres.

    `Transform` s'applique au `Raster` et non au contenu : la vidéo doit donc
    en hériter sans une ligne de plus. Le vérifier plutôt que le supposer est
    tout l'intérêt de ce contrôle — et il mesure les mêmes grandeurs que
    `compositor/checks.py` sur les titres.
    """
    boite = dict(path=CADRAGE, end=99.0, fit="stretch", x=30.0, y=35.0, w=40.0, h=30.0)
    scene_w = scene_h = 400

    def frame(transform: Transform) -> np.ndarray:
        layer = _calque_video(transform=transform, **boite)
        return _pixels(render_frame(_scene([layer], w=scene_w, h=scene_h), 0.0))

    repos = frame(Transform())
    peint_repos = int((repos[:, :, :3].max(axis=2) > 0).sum())
    attendu = round(scene_w * 0.40) * round(scene_h * 0.30)
    print(f"  repos : {peint_repos} px peints (boîte {attendu})")
    assert abs(peint_repos - attendu) <= max(scene_w, scene_h), (
        f"au repos la vidéo couvre {peint_repos} px, {attendu} attendus"
    )

    # Rotation : une rotation pure CONSERVE la surface peinte.
    for angle in (15.0, 45.0, 90.0):
        vu = int((frame(Transform(rotation=angle))[:, :, :3].max(axis=2) > 0).sum())
        ecart = (vu - peint_repos) / peint_repos
        print(f"  rotation {angle:5.1f}° : {vu} px peints ({ecart:+.4%})")
        assert abs(ecart) < 0.02, f"rotation {angle}° : surface à {ecart:+.4%}"

    # Échelle : `scale_x = 2` double la largeur de la zone peinte.
    ys, xs = np.nonzero(repos[:, :, :3].max(axis=2) > 0)
    large_repos = xs.max() - xs.min() + 1
    for facteur in (2.0, 1.5):
        f = frame(Transform(scale_x=facteur))
        _, xs2 = np.nonzero(f[:, :, :3].max(axis=2) > 0)
        large = xs2.max() - xs2.min() + 1
        ratio = large / large_repos
        print(f"  scale_x={facteur} : largeur {large_repos} → {large} (×{ratio:.4f})")
        assert abs(ratio - facteur) < 0.05, f"scale_x={facteur} rendu ×{ratio:.4f}"

    # Translation : `dx`/`dy` déplacent le barycentre d'exactement `dx`/`dy`.
    base = _barycentre(repos)
    vu = _barycentre(frame(Transform(dx=40.0, dy=-25.0)))
    print(f"  dx=+40 dy=-25 : barycentre {base[0]:.2f},{base[1]:.2f} → "
          f"{vu[0]:.2f},{vu[1]:.2f}")
    assert abs((vu[0] - base[0]) - 40.0) < 0.5, f"dx rendu {vu[0] - base[0]:+.3f}"
    assert abs((vu[1] - base[1]) - -25.0) < 0.5, f"dy rendu {vu[1] - base[1]:+.3f}"

    # Opacité : le gris du milieu de la mire vaut 128 ; à 0,4 d'opacité sur un
    # fond noir il doit valoir 51. C'est la mesure, pas l'aspect, qui tranche.
    centre = (int(scene_h * 0.50), int(scene_w * 0.50))
    plein = int(repos[centre][0])
    translucide = int(frame(Transform(opacity=0.4))[centre][0])
    print(f"  opacité 0,4 : canal R {plein} → {translucide} "
          f"(attendu {round(plein * 0.4)})")
    assert abs(translucide - plein * 0.4) <= 2, (
        f"opacité : {translucide} au lieu de {round(plein * 0.4)} — "
        "le pinceau ne traverse pas la vidéo"
    )
    decoder.ferme_tout()


# ── 9. les deux chiffres de temps par frame ─────────────────────────────────


def _scene_demo(duration: float) -> Scene:
    """La scène de référence des mesures : portrait 1080×1920, `cover`, un titre."""
    titre = Layer(
        id="t", kind="title", z=10, start=0.0, end=99.0,
        x=8.0, y=70.0, width=84.0, height=14.0,
        content=TitleContent(
            text="LE TEXTE SE DETACHE",
            font_id="anton", font_size=6.5,
            style=Style(
                fill=SolidFill(color="#FFFFFF"),
                strokes=[Stroke(width=0.5, fill=SolidFill(color="#000000"))],
                shadows=[Shadow(dx=0.3, dy=0.4, blur=0.6,
                                fill=SolidFill(color="#000000"))],
            ),
        ),
    )
    video = _calque_video(path=str(REALISTE), end=99.0, fit="cover")
    return _scene([video, titre], w=1080, h=1920, duration=duration)


@necessite_polices
def test_chiffres_temps() -> None:
    """Le temps par frame, en parcours séquentiel puis en accès direct désordonné.

    Sans seuil : ce sont des CHIFFRES à rapporter, pas une assertion. Le seul
    invariant qu'on affirme est l'ordre de grandeur relatif — un accès
    désordonné paie des repositionnements, donc il doit coûter PLUS cher. S'il
    coûtait pareil, c'est que le parcours séquentiel repositionnait déjà à
    chaque frame.
    """
    if not REALISTE.exists():
        print(f"  source H.264 réaliste absente ({REALISTE}) — contrôle SAUTÉ")
        return

    nombre = 90
    scene = _scene_demo(nombre / FPS)

    decoder.ferme_tout()
    debut = time.perf_counter()
    for _ in frames(scene):
        pass
    sequentiel = (time.perf_counter() - debut) / nombre * 1000

    indices = list(range(nombre))
    random.Random(7).shuffle(indices)
    decoder.ferme_tout()
    debut = time.perf_counter()
    for k in indices:
        render_frame(scene, k / FPS)
    desordonne = (time.perf_counter() - debut) / nombre * 1000
    decoder.ferme_tout()

    print(f"  séquentiel 1080×1920 cover + titre : {sequentiel:7.2f} ms/frame")
    print(f"  accès direct désordonné            : {desordonne:7.2f} ms/frame")
    print(f"  surcoût du repositionnement        : ×{desordonne / sequentiel:.1f}")
    assert desordonne > sequentiel, (
        "le désordre ne coûte pas plus cher que l'ordre — "
        "le parcours séquentiel repositionne-t-il à chaque frame ?"
    )


# Lit toutes les frames de la source dans un processus fils et imprime combien
# il en a lues avant la première erreur (ou la fin).
_LECTEUR_STDIN = """
import sys
from spell.io.decoder import decodeur, DecoderError
d = decodeur(sys.argv[1])
n = len(d.instants)
lues = 0
try:
    for i in range(n):
        d.image(i)
        lues += 1
except DecoderError:
    pass
print(lues, n)
"""


def _frames_lues_stdin_q(path: str) -> tuple[int, int]:
    """(lues, attendues) par un fils dont le stdin porte un `q`."""
    env = {**os.environ, "PYTHONPATH": str(Path(decoder.__file__).parents[2])}
    sortie = subprocess.run(
        [sys.executable, "-c", _LECTEUR_STDIN, path],
        input=b"q\n" * 64, capture_output=True, env=env,
    ).stdout.split()
    return int(sortie[0]), int(sortie[1])


def test_stdin_ignore() -> None:
    """Un `q` sur le stdin du processus ne doit pas tronquer la lecture.

    ffmpeg lit stdin pour ses commandes clavier et quitte sur `q` ; sans
    `-nostdin` le flux est coupé en silence (stderr part à DEVNULL). Falsifié :
    sans l'option, ce contrôle voit moins de frames qu'attendu.
    """
    lues, attendues = _frames_lues_stdin_q(MIRE)
    print(f"  stdin « q » : {lues}/{attendues} frames lues")
    assert attendues >= 200, f"source trop courte ({attendues}) pour mesurer"
    assert lues == attendues, (
        f"lecture tronquée : {lues}/{attendues} frames avec un `q` sur stdin"
    )


CHECKS = (
    test_stdin_ignore,
    test_mire_temps,
    test_index_trie,
    test_mire_vfr,
    test_cadence_differente,
    test_sequentiel_vs_direct,
    test_aller_retour_exact,
    test_remplissage_opaque,
    test_ajustements,
    test_bornes_temporelles,
    test_aucun_processus_orphelin,
    test_memoire_constante,
    test_transform_video,
    test_chiffres_temps,
)


def _fabrique_reelle() -> None:
    """La source H.264 synthétique : `testsrc2` encodé en High avec B-frames."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "lavfi", "-i", f"testsrc2=size=1920x1080:rate=30:duration={REALISTE_N / 30}",
            "-frames:v", str(REALISTE_N), "-an", "-c:v", "libx264", "-profile:v", "high",
            "-preset", "veryfast", "-bf", "2", "-g", "60", "-pix_fmt", "yuv420p",
            str(REALISTE),
        ],
        check=True,
    )


def setup_module(module=None) -> None:
    """Fabrique les sources avant le premier contrôle (`pytest`), une fois."""
    _fabrique_mire()
    _fabrique_mire_24()
    _fabrique_mire_vfr()
    _fabrique_cadrage()
    _fabrique_reelle()


if __name__ == "__main__":
    _fabrique_mire()
    _fabrique_mire_24()
    _fabrique_mire_vfr()
    _fabrique_cadrage()
    _fabrique_reelle()
    print(f"mire {MIRE_N} frames {MIRE_W}×{MIRE_H} -> {MIRE}")
    print(f"mire VFR {len(VFR_GARDEES)} frames pour {VFR_SOURCE_N / FPS:.3f} s "
          f"-> {MIRE_VFR}")
    print(f"mire de cadrage {CAD_W}×{CAD_H} (16:9) -> {CADRAGE}\n")
    for check in CHECKS:
        print(check.__name__)
        check()
    decoder.ferme_tout()
    print(f"OK — {len(CHECKS)} contrôles")
