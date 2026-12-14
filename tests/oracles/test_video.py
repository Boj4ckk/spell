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
from spell.io.decoder import PIXEL_FORMAT, video_decoder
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
from tests.font_guard import needs_fonts

# Les sources d'essai vivent dans un dossier temporaire PROPRE à la session :
# jamais dans l'arbre du dépôt, jamais un nom fixe partagé entre deux lancements.
_TMP = Path(tempfile.mkdtemp(prefix="spell_video_checks_"))

# Une source H.264 « réaliste » (High, B-frames, 1920×1080, 1380 frames à 30 i/s,
# comme un vrai clip) mais FABRIQUÉE de toutes
# pièces par ffmpeg (`testsrc2`) : aucun clip d'utilisateur n'entre dans `spell`.
# Elle porte ce que le contrôle lui demande — un flux qui RÉORDONNE vraiment.
REALISTIC = _TMP / "synthetique_h264.mp4"
REALISTIC_N = 1380

PATTERN = str(_TMP / "video_checks_mire.mkv")
PATTERN_W, PATTERN_H, PATTERN_N = 64, 64, 300
# Le rouge n'encode rien : c'est le témoin d'ordre des canaux (voir en tête).
RED_CONTROL = 77

# La mire de CADRAGE : 16:9, une seule frame, des marqueurs aux bords gauche et
# droit. C'est par eux qu'on distingue `cover` de `stretch` — tous deux
# remplissent la boîte, mais `cover` a ROGNÉ les bords, donc les marqueurs
# disparaissent. Sans eux, les deux ajustements rendraient la même mesure.
# Une mire à 24 i/s, pour une scène qui en fait 30 : les deux cadences ne
# coïncident pas toujours, et c'est la cadence de la SOURCE qui doit convertir
# l'instant en index — s'appuyer sur celle de la scène marcherait sur tout ce
# qui précède et casserait au premier rush importé.
PATTERN_24 = str(_TMP / "video_checks_mire24.mkv")
PATTERN_24_FPS, PATTERN_24_N = 24.0, 120

# La mire à cadence VARIABLE : les frames que la source garde, sur une seconde
# à 30 i/s, et le filtre `select` qui les retient. Les deux disent la MÊME
# chose — l'une pour ffmpeg, l'autre pour l'oracle — et elles sont vérifiées
# l'une contre l'autre à la fabrication plutôt que supposées d'accord.
PATTERN_VFR = str(_TMP / "video_checks_mire_vfr.mkv")
VFR_FULL = str(_TMP / "video_checks_mire_vfr_plein.mkv")
VFR_SOURCE_N = 30
VFR_SELECT = "lt(n,5)+between(n,12,14)+gte(n,25)"
VFR_KEPT = (0, 1, 2, 3, 4, 12, 13, 14, 25, 26, 27, 28, 29)
# Le pas d'horodatage du Matroska, en secondes (vérifié : `time_base` 1/1000).
# L'horodatage stocké est l'arrondi de l'instant réel, donc un instant nominal
# peut se présenter jusqu'à un DEMI-pas sous l'horodatage de sa propre frame —
# la frame 14 d'une source à 30 i/s est datée 0,467 s quand 14/30 vaut
# 0,466667. C'est une propriété du CONTENEUR, pas du décodeur : l'oracle doit
# l'accorder lui aussi, sinon il reprocherait au décodeur d'avoir raison.
VFR_TICK = 0.001

FRAMING = str(_TMP / "video_checks_cadrage.mkv")
FRAMING_W, FRAMING_H = 320, 180
MARKER = 16  # largeur des bandes-marqueurs, en pixels source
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
    for raw_bytes in images:
        proc.stdin.write(raw_bytes)
    proc.stdin.close()
    assert proc.wait() == 0, f"la fabrication de {path} a échoué"


def _pattern_color(k: int) -> tuple[int, int, int]:
    """La couleur de la frame `k` : `(blue, green, red)` en ordre `bgr0`."""
    return (k & 255, (k >> 8) & 255, RED_CONTROL)


def _pattern_frames(count: int):
    """Les `count` premières frames de la mire, en octets `bgr0` bruts."""
    return (
        bytes([*_pattern_color(k), 255]) * (PATTERN_W * PATTERN_H)
        for k in range(count)
    )


def _make_pattern() -> None:
    _encode_bgr0(PATTERN, PATTERN_W, PATTERN_H, _pattern_frames(PATTERN_N))


def _make_pattern_24() -> None:
    _encode_bgr0(
        PATTERN_24, PATTERN_W, PATTERN_H, _pattern_frames(PATTERN_24_N), fps=PATTERN_24_FPS
    )


def _make_pattern_vfr() -> None:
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
    _encode_bgr0(VFR_FULL, PATTERN_W, PATTERN_H, _pattern_frames(VFR_SOURCE_N))
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", VFR_FULL,
            "-vf", f"select='{VFR_SELECT}'",
            "-fps_mode", "passthrough",
            "-an", "-c:v", "ffv1", "-pix_fmt", PIXEL_FORMAT, PATTERN_VFR,
        ],
        check=True,
    )


def _make_framing() -> None:
    """Une frame 16:9 : marqueur vert à gauche, rouge à droite, gris au milieu."""
    line = (
        bytes([0, 255, 0, 255]) * MARKER
        + bytes([128, 128, 128, 255]) * (FRAMING_W - 2 * MARKER)
        + bytes([0, 0, 255, 255]) * MARKER
    )
    _encode_bgr0(FRAMING, FRAMING_W, FRAMING_H, [line * FRAMING_H])


# ── briques de mesure ───────────────────────────────────────────────────────


def _pixels(image: skia.Image) -> np.ndarray:
    return image.toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.int16)


def _video_layer(
    path: str = PATTERN,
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


def _scene(layers: list[Layer], w: int = PATTERN_W, h: int = PATTERN_H,
           duration: float = 10.0) -> Scene:
    return Scene(width=w, height=h, fps=FPS, duration=duration, layers=layers)


def _read_k(frame: np.ndarray, x: int = PATTERN_W // 2, y: int = PATTERN_H // 2) -> int:
    """Le `k` que la couleur du pixel central encode — et le témoin vérifié.

    Le témoin rouge est contrôlé ICI plutôt que dans un contrôle à part : une
    inversion rouge/bleu se présenterait comme un `k` absurde, et on veut que
    le message nomme la vraie cause au lieu de parler d'un décalage temporel.
    """
    r, g, b = (int(v) for v in frame[y, x, :3])
    assert r == RED_CONTROL, (
        f"témoin rouge lu à {r} au lieu de {RED_CONTROL} — "
        f"ordre des canaux faux (rgb0 au lieu de bgr0 ?), pixel RGB=({r},{g},{b})"
    )
    return b + (g << 8)


def _ffmpeg_extract(path: str, index: int, width: int, height: int) -> bytes:
    """Les octets `bgr0` de la frame `index`, par une commande ffmpeg DIRECTE.

    La référence d'un contrôle ne peut pas être produite par le code qu'elle
    juge : cette extraction n'emprunte rien au décodeur — pas son processus
    persistant, pas son repositionnement biaisé, pas son tampon. `trim` compte
    les frames lui-même depuis le début du flux, ce qui est lent mais
    indiscutable.
    """
    raw_bytes = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", path,
            "-vf", f"trim=start_frame={index}:end_frame={index + 1}",
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", PIXEL_FORMAT, "-",
        ],
        capture_output=True, check=True,
    ).stdout
    expected = width * height * 4
    assert len(raw_bytes) == expected, (
        f"frame {index} : {len(raw_bytes)} octets extraits, {expected} attendus"
    )
    return raw_bytes


def _ffmpeg_children() -> list[str]:
    """Les PID des processus ffmpeg encore enfants de celui-ci."""
    found = subprocess.run(
        ["pgrep", "-P", str(os.getpid()), "ffmpeg"],
        capture_output=True, text=True, check=False,
    )
    return [pid for pid in found.stdout.split() if pid]


def _rss_ko() -> int:
    """La mémoire résidente du processus, en Ko, lue dans `/proc`."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError("VmRSS introuvable")


# ── 1. la mire : le temps vérifié EXACTEMENT ────────────────────────────────


def test_pattern_time() -> None:
    """À l'instant `t`, le calque montre EXACTEMENT la frame attendue.

    Les quatre situations que le modèle doit porter séparément : source alignée
    sur le montage, source décalée (`source_start`), calque qui ne commence pas
    à `t = 0`, et les deux bouts de l'extrait. Les trois premières se
    confondent quand le montage commence à zéro — c'est justement le cas sur
    lequel il ne faut PAS s'appuyer.
    """
    # (libellé, source_start, layer.start, t, k attendu)
    cases = [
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
        ("dernière frame de l'extrait", 0.0, 0.0, (PATTERN_N - 1) / FPS, PATTERN_N - 1),
    ]
    for label, source_start, start, t, expected in cases:
        layer = _video_layer(source_start=source_start, start=start, end=99.0)
        seen = _read_k(_pixels(render_frame(_scene([layer], duration=99.0), t)))
        print(
            f"  {label:<30} t={t:<7.4f} source={source_start:<4} "
            f"calque={start:<4} → frame {seen} (attendu {expected})"
        )
        assert seen == expected, (
            f"{label} : t={t} montre la frame {seen}, {expected} attendue — "
            f"décalage de {seen - expected} frame(s)"
        )

    # Le gel en fin de source : au-delà du dernier index la source n'a plus
    # rien, et c'est sa dernière image qui reste — pas du noir, qu'on prendrait
    # pour un bug de rendu.
    after = _read_k(_pixels(render_frame(
        _scene([_video_layer(end=99.0)], duration=99.0), (PATTERN_N + 50) / FPS
    )))
    print(f"  au-delà de la source           → frame {after} (gel sur {PATTERN_N - 1})")
    assert after == PATTERN_N - 1, f"après la fin : frame {after}"


def test_different_frame_rate() -> None:
    """Une source à 24 i/s dans une scène à 30 i/s montre quand même la bonne frame.

    C'est la cadence de la SOURCE qui convertit un instant en index, jamais
    celle de la scène. Tous les contrôles ci-dessus utilisent une source à 30
    i/s dans une scène à 30 i/s, où les deux se confondent : sans ce
    contrôle-là, prendre la mauvaise des deux passerait inaperçu.
    """
    dec = video_decoder(PATTERN_24)
    print(f"  source sondée à {dec.fps} i/s, {dec.frames} frames")
    assert dec.fps == PATTERN_24_FPS, f"cadence sondée {dec.fps}"
    scene = _scene([_video_layer(path=PATTERN_24, end=99.0)], duration=99.0)
    for frame_scene in (0, 15, 30, 45, 75):
        t = frame_scene / FPS
        expected = int(t * PATTERN_24_FPS + 1e-9)
        seen = _read_k(_pixels(render_frame(scene, t)))
        print(f"  frame de scène {frame_scene:3d} (t={t:.4f}) → frame source "
              f"{seen:3d} (attendu {expected})")
        assert seen == expected, (
            f"t={t} : frame source {seen}, {expected} attendue — la cadence de la "
            "scène est-elle utilisée au lieu de celle de la source ?"
        )
    decoder.close_all()


# ── 1 ter. l'index est en ordre de PRÉSENTATION ─────────────────────────────


def _demuxed_pts(path: str) -> list[float]:
    """Les instants de présentation DANS L'ORDRE OÙ LE CONTENEUR LES REND.

    Un démultiplexage nu, par une commande ffprobe à part, sans rien emprunter
    au décodeur : la référence d'un contrôle ne peut pas venir du code qu'elle
    juge. Un `pts_time` à `N/A` est ignoré ici — le cas est l'affaire du
    décodeur, pas celle de ce contrôle-ci.
    """
    output = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "packet=pts_time", "-of", "csv=p=0", path,
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    return [
        float(line) for line in output.split()
        if line and line != "N/A"
    ]


def test_sorted_index() -> None:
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
    sources = [("mire", PATTERN), ("mire VFR", PATTERN_VFR), ("mire 24 i/s", PATTERN_24)]
    if REALISTIC.exists():
        sources.append(("source H.264 réaliste", str(REALISTIC)))

    reordered = []
    for label, path in sources:
        raw = _demuxed_pts(path)
        index = video_decoder(path).instants
        sorted_values = sorted(raw)
        disorder = sum(a != b for a, b in zip(raw, sorted_values))
        reordered.append(disorder > 0)
        print(f"  {label:<22} {len(index):5d} frames │ "
              f"{disorder:4d} paquets hors ordre de présentation à la sortie "
              f"du démultiplexeur")
        assert index == sorted(index), (
            f"{label} : l'index n'est pas trié — le tri par horodatage de "
            "présentation a-t-il été oublié ?"
        )
        assert len(index) == len(raw) and all(
            abs(a - b) <= 1e-6 for a, b in zip(index, sorted_values)
        ), (
            f"{label} : l'index ne reprend pas les horodatages démultiplexés "
            "remis en ordre"
        )

    print(f"  {sum(reordered)} source(s) sur {len(sources)} réordonnent vraiment")
    assert any(reordered), (
        "aucune source de contrôle ne sort en désordre : le tri n'est gardé par "
        "rien ici, et l'oublier ne serait attrapé que par l'aller-retour "
        "bit-exact sur la source H.264 réaliste (absente ?)"
    )
    decoder.close_all()


# ── 1 bis. la cadence VARIABLE : l'avant/après ──────────────────────────────


def _instant_vfr(rank: int) -> float:
    """L'instant de présentation de la frame de rang `rank` de la mire VFR.

    Par CONSTRUCTION, et non en interrogeant le fichier : la frame de rang
    `rank` est la `VFR_KEPT[rank]`-ième d'une source à 30 i/s, donc elle
    porte son horodatage, que le Matroska arrondit à la milliseconde. Un oracle
    qui lirait l'index du décodeur ne jugerait plus rien.
    """
    return round(VFR_KEPT[rank] / FPS / VFR_TICK) * VFR_TICK


def _correct_vfr_rank(t: float) -> int:
    """Le rang de la frame VISIBLE à l'instant `t` — la vérité attendue.

    « Visible » veut dire : la DERNIÈRE frame dont l'instant de présentation ne
    dépasse pas `t`. On ne peut pas se fier à `pts + durée` : la mire VFR porte
    des durées de paquet toutes égales à 0,033 s (vérifié) alors que ses écarts
    réels vont jusqu'à 0,367 s, donc les intervalles `[pts, pts + durée)`
    laissent de grands TROUS où aucune frame ne serait visible. Une frame tient
    l'écran jusqu'à la suivante, pas jusqu'à la fin de sa durée annoncée.
    """
    visible = [
        rank for rank in range(len(VFR_KEPT))
        if _instant_vfr(rank) <= t + VFR_TICK / 2
    ]
    return visible[-1] if visible else 0


def _old_vfr_rank(t: float, dec) -> int:
    """Le rang que l'ANCIEN calcul réclamait : `floor(t × fps)`, borné.

    Reproduit à l'identique, epsilon compris, pour que la colonne « avant » du
    tableau soit celle qui tournait vraiment et non une caricature.
    """
    return max(0, min(math.floor(t * dec.fps + 1e-6), dec.frames - 1))


def test_pattern_vfr() -> None:
    """Sur une source à cadence VARIABLE, l'index montre la bonne frame.

    C'est l'avant/après de la correction, et il se lit en couleurs : la frame
    de rang `r` de la mire VFR est la couleur qui encode `VFR_KEPT[r]`, donc
    « quelle frame est affichée » est une égalité EXACTE, pas une impression.

    L'ancien calcul y dérivait silencieusement — le conteneur annonce 30 i/s,
    le fichier n'a que 13 images pour une seconde — et le tableau donne, pour
    chaque instant, la frame qu'il réclamait, celle que l'index rend, et celle
    qui est juste. On vérifie les DEUX directions : que le nouvel index a
    raison partout, et que l'ancien calcul avait tort quelque part. Sans la
    seconde, la mire VFR pourrait être un fichier où rien ne se joue.
    """
    dec = video_decoder(PATTERN_VFR)
    print(f"  source annoncée à {dec.fps} i/s, index de {dec.frames} frames "
          f"pour {VFR_SOURCE_N / FPS:.3f} s")
    assert dec.frames == len(VFR_KEPT), (
        f"index de {dec.frames} frames, {len(VFR_KEPT)} attendues — la mire "
        "VFR n'a pas la silhouette prévue"
    )

    scene = _scene([_video_layer(path=PATTERN_VFR, end=99.0)], duration=99.0)
    instants = (0.0, 0.100, 4 / FPS, 0.200, 0.300, 0.400, 14 / FPS,
                0.500, 0.700, 0.850, 0.900, 29 / FPS)
    drifted = 0
    for t in instants:
        correct = _correct_vfr_rank(t)
        old_rank = _old_vfr_rank(t, dec)
        new_rank = VFR_KEPT.index(_read_k(_pixels(render_frame(scene, t))))
        diff = _instant_vfr(old_rank) - _instant_vfr(correct)
        drifted += diff != 0.0
        print(
            f"  t={t:.4f} s │ avant rang {old_rank:2d} à {_instant_vfr(old_rank):.3f} s"
            f" │ après rang {new_rank:2d} à {_instant_vfr(new_rank):.3f} s"
            f" │ correct rang {correct:2d} à {_instant_vfr(correct):.3f} s"
            f" │ dérive d'avant {diff:+.3f} s"
        )
        assert new_rank == correct, (
            f"t={t} : l'index montre le rang {new_rank} "
            f"({_instant_vfr(new_rank):.3f} s), le rang {correct} "
            f"({_instant_vfr(correct):.3f} s) est visible à cet instant"
        )
    print(f"  {drifted} des {len(instants)} instants dérivaient avant la correction")
    assert drifted >= len(instants) // 2, (
        f"l'ancien calcul ne dérivait que sur {drifted} instants — la mire VFR "
        "ne met plus le défaut en évidence, le contrôle ne prouve rien"
    )
    decoder.close_all()


# ── 2. séquentiel contre accès direct : l'état du décodeur ──────────────────


def test_sequential_vs_direct() -> None:
    """Les mêmes frames, dans l'ordre puis mélangées → identiques AU PIXEL.

    Le mélange contient des doublons exprès : ils sollicitent le souvenir de la
    dernière frame rendue, qui est la seule optimisation capable de servir une
    image périmée sans que rien ne le signale.
    """
    scene = _scene([_video_layer(end=99.0)], duration=99.0)
    indices = list(range(120))

    decoder.close_all()
    ordered = {k: _pixels(render_frame(scene, k / FPS)) for k in indices}

    mixed = indices + indices[:30]
    random.Random(1234).shuffle(mixed)
    decoder.close_all()

    diffs = 0
    for k in mixed:
        frame = _pixels(render_frame(scene, k / FPS))
        if not (frame == ordered[k]).all():
            diffs += 1
            seen, ordered_k = _read_k(frame), _read_k(ordered[k])
            print(f"    frame {k} : désordre montre {seen}, l'ordre montrait {ordered_k}")
    print(
        f"  {len(indices)} frames dans l'ordre, {len(mixed)} en désordre "
        f"(dont {len(mixed) - len(indices)} doublons) → {diffs} divergence(s)"
    )
    assert diffs == 0, f"{diffs} frames diffèrent entre ordre et désordre"

    # Et le désordre doit montrer la BONNE frame, pas seulement la même qu'un
    # parcours ordonné également faux : les deux chemins pourraient se tromper
    # ensemble, la mire est là pour trancher dans l'absolu.
    wrong = [k for k in mixed if _read_k(ordered[k]) != k]
    assert not wrong, f"frames dont la couleur ne correspond pas à l'index : {wrong[:5]}"
    print("  et chacune encode bien son propre index (mire absolue)")


# ── 3. l'aller-retour bit-exact sur une source H.264 réaliste ───────────────────────


def test_round_trip_exact() -> None:
    """Sans redimensionnement, le calque pose EXACTEMENT les octets d'ffmpeg.

    Scène 1920×1080, calque plein cadre, `stretch` : la boîte est la source
    pixel pour pixel, donc rien ne doit redimensionner ni convertir. L'égalité
    au bit n'est alors pas une chance, elle est structurelle — et c'est elle qui
    prouve que `bgr0` des deux côtés ne cache aucune permutation de canaux.
    """
    if not REALISTIC.exists():
        print(f"  source H.264 réaliste absente ({REALISTIC}) — contrôle SAUTÉ")
        return

    dec = video_decoder(str(REALISTIC))
    src_w, src_h = dec.width, dec.height
    scene = _scene(
        [_video_layer(path=str(REALISTIC), end=99.0, fit="stretch")],
        w=src_w, h=src_h, duration=99.0,
    )
    for index in (0, 1, 37, 400, 1379):
        expected = _ffmpeg_extract(str(REALISTIC), index, src_w, src_h)
        raster = rasterize(scene.layers[0], src_w, src_h, index / FPS)
        seen = raster.image.tobytes()
        if seen == expected:
            print(f"  frame {index:5d} : {len(seen)} octets IDENTIQUES au bit")
            continue
        a = np.frombuffer(expected, dtype=np.uint8).astype(np.int16)
        b = np.frombuffer(seen, dtype=np.uint8).astype(np.int16)
        diff = np.abs(b - a)
        touched_count = int((diff.reshape(-1, 4).max(axis=1) > 0).sum())
        per_channel = diff.reshape(-1, 4).max(axis=0)
        raise AssertionError(
            f"frame {index} non bit-exacte : écart max par canal "
            f"B={per_channel[0]} G={per_channel[1]} R={per_channel[2]} "
            f"filler={per_channel[3]}, {touched_count} pixels touchés sur "
            f"{src_w * src_h} ({touched_count / (src_w * src_h):.4%})"
        )
    decoder.close_all()


# ── 3 bis. l'image décodée est VRAIMENT opaque ──────────────────────────────


def test_opaque_fill() -> None:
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
    for label, box_rect in (("pose directe", (FRAMING_W, FRAMING_H)),
                           ("pose redimensionnée", (FRAMING_W // 2, FRAMING_H * 2))):
        box_w, box_h = box_rect
        raster = rasterize(
            _video_layer(path=FRAMING, end=99.0, fit="stretch"),
            box_w, box_h, 0.0,
        )
        surface = skia.Surface(box_w, box_h)
        canvas = surface.getCanvas()
        canvas.clear(skia.ColorMAGENTA)
        canvas.drawImage(raster.image, 0, 0)
        frame = _pixels(surface.makeImageSnapshot())
        # Le magenta est le seul endroit du plan où rouge et bleu sont hauts et
        # le vert nul : la mire n'en contient aucun, il ne peut venir que du fond.
        show_through = int((
            (frame[:, :, 0] > 200) & (frame[:, :, 1] < 60) & (frame[:, :, 2] > 200)
        ).sum())
        print(f"  {label:<22} boîte {box_w}×{box_h} : "
              f"{show_through} px de fond visibles à travers l'image")
        assert show_through == 0, (
            f"{label} : {show_through} px laissent voir le fond — l'octet de "
            "remplissage de bgr0 est pris pour un alpha transparent"
        )
    decoder.close_all()


# ── 4. les trois ajustements, mesurés sur les pixels ────────────────────────


def _fit_geometry(fit: str, box_w: int, box_h: int) -> dict:
    """Ce que les PIXELS racontent d'un ajustement — jamais ce que dit le modèle."""
    scene = _scene(
        [_video_layer(path=FRAMING, end=99.0, fit=fit)],
        w=box_w, h=box_h, duration=99.0,
    )
    frame = _pixels(render_frame(scene, 0.0))
    painted = frame[:, :, :3].max(axis=2) > 0
    ys, xs = np.nonzero(painted)
    # Les marqueurs sont les bords de la SOURCE : vert pur à gauche, rouge pur
    # à droite. Leur présence dit si les côtés ont survécu au cadrage.
    green = (frame[:, :, 1] > 200) & (frame[:, :, 0] < 60) & (frame[:, :, 2] < 60)
    red = (frame[:, :, 0] > 200) & (frame[:, :, 1] < 60) & (frame[:, :, 2] < 60)
    return {
        "fill_ratio": painted.sum() / (box_w * box_h),
        "height": int(ys.max() - ys.min() + 1),
        "width": int(xs.max() - xs.min() + 1),
        "markers": bool(green.any()) and bool(red.any()),
    }


def _check_cover(measure: dict, box_w: int, box_h: int) -> None:
    """Remplit toute la boîte, et a ROGNÉ les côtés.

    C'est le rognage qui sépare `cover` de `stretch` : tous deux remplissent la
    boîte, seul `cover` perd les bords de la source.
    """
    assert measure["fill_ratio"] == 1.0, "cover laisse des trous"
    assert not measure["markers"], (
        "cover n'a rien rogné : les bords de la source sont encore là"
    )


def _check_contain(measure: dict, box_w: int, box_h: int) -> None:
    """Laisse des bandes, et conserve toute la LARGEUR de la source."""
    expected = round(box_w * FRAMING_H / FRAMING_W)
    assert measure["fill_ratio"] < 1.0, "contain ne laisse aucune bande"
    assert measure["width"] == box_w, (
        f"contain : largeur peinte {measure['width']}, boîte {box_w}"
    )
    assert abs(measure["height"] - expected) <= 1, (
        f"contain : hauteur peinte {measure['height']}, {expected} attendue"
    )
    assert measure["markers"], "contain a rogné les bords, il ne doit pas"


def _check_stretch(measure: dict, box_w: int, box_h: int) -> None:
    """Remplit toute la boîte EN GARDANT les bords : il déforme au lieu de rogner."""
    assert measure["fill_ratio"] == 1.0, "stretch laisse des trous"
    assert measure["markers"], "stretch a rogné au lieu de déformer"


def test_fits() -> None:
    """Une source 16:9 dans une boîte 9:16 : `cover` rogne, `contain` bande, `stretch` déforme."""
    box_w, box_h = 180, 320  # 9:16, et la source de cadrage est 16:9
    checkers = {
        "cover": _check_cover,
        "contain": _check_contain,
        "stretch": _check_stretch,
    }
    for fit, fit_check in checkers.items():
        measure = _fit_geometry(fit, box_w, box_h)
        print(
            f"  {fit:<8} remplissage {measure['fill_ratio']:7.2%}  "
            f"zone peinte {measure['width']}×{measure['height']}  "
            f"marqueurs de bord {'présents' if measure['markers'] else 'rognés'}"
        )
        fit_check(measure, box_w, box_h)


# ── 5. les bornes temporelles ───────────────────────────────────────────────


def test_time_bounds() -> None:
    """Un calque vidéo sur `[1.0, 2.0)` à 30 i/s occupe exactement les frames 30 à 59."""
    scene = _scene([_video_layer(start=1.0, end=2.0)], duration=3.0)
    occupied = [
        k for k in range(round(scene.duration * FPS))
        if _pixels(render_frame(scene, k / FPS))[:, :, :3].max() > 0
    ]
    print(f"  frames non noires : {occupied[0]} à {occupied[-1]} ({len(occupied)} frames)")
    assert occupied == list(range(30, 60)), (
        f"occupées {occupied[0]}..{occupied[-1]}, 30..59 attendues "
        "— borne semi-ouverte [start, end) non respectée"
    )


# ── 6. aucun processus ffmpeg orphelin ──────────────────────────────────────


def test_no_orphan_process() -> None:
    """Un processus ouvert PENDANT le parcours, aucun APRÈS.

    Les deux moitiés comptent autant : zéro processus après le rendu prouve
    qu'on ne fuit pas, mais un seul processus pendant le rendu prouve qu'on
    n'en lance pas un par frame — le piège que ce module existe pour éviter.
    """
    decoder.close_all()
    before = _ffmpeg_children()
    assert not before, f"des ffmpeg traînaient déjà : {before}"

    scene = _scene([_video_layer(end=2.0)], duration=2.0)
    sequence = frames(scene)
    next(sequence)
    during = _ffmpeg_children()
    for _ in range(20):
        next(sequence)
    after_end = _ffmpeg_children()
    print(f"  pendant le parcours : {len(during)} ffmpeg, après 21 frames : "
          f"{len(after_end)} — et les mêmes PID : {during == after_end}")
    assert len(during) == 1, f"{len(during)} processus pour une source"
    assert during == after_end, (
        f"le processus a changé entre la frame 1 et la 21 ({during} → {after_end}) "
        "— une invocation d'ffmpeg par frame ?"
    )

    list(sequence)  # on épuise la séquence : `frames` doit refermer en sortant
    after = _ffmpeg_children()
    print(f"  après épuisement de `frames()` : {len(after)} ffmpeg")
    assert not after, f"processus orphelins après rendu : {after}"


# ── 7. la mémoire ne croît pas avec la durée ────────────────────────────────


def test_constant_memory() -> None:
    """Rendre 600 frames ne doit pas faire enfler la mémoire résidente."""
    scene = _scene([_video_layer(end=99.0)], duration=20.0)
    sequence = frames(scene)
    for _ in range(100):  # rodage : les allocations initiales ne comptent pas
        next(sequence)
    baseline_kb = _rss_ko()
    milestones = []
    for k in range(500):
        next(sequence)
        if (k + 1) % 125 == 0:
            milestones.append((k + 101, _rss_ko()))
    decoder.close_all()
    for rendered_count, rss in milestones:
        print(f"  {rendered_count:4d} frames rendues : RSS {rss / 1024:8.1f} Mo "
              f"({(rss - baseline_kb) / 1024:+.1f} Mo)")
    growth = (milestones[-1][1] - baseline_kb) / 1024
    assert growth < 20.0, (
        f"la mémoire a crû de {growth:.1f} Mo sur 500 frames — "
        "quelque chose retient les frames"
    )


# ── 8. le Transform traverse la vidéo ───────────────────────────────────────


def _centroid(frame: np.ndarray) -> tuple[float, float]:
    weights = frame[:, :, :3].max(axis=2).astype(np.float64)
    ys, xs = np.nonzero(weights)
    mass = weights[ys, xs]
    total = mass.sum()
    return (
        float((xs * mass).sum() / total + 0.5),
        float((ys * mass).sum() / total + 0.5),
    )


def test_transform_video() -> None:
    """Rotation, échelle et opacité sur un calque VIDÉO, vérifiées en nombres.

    `Transform` s'applique au `Raster` et non au contenu : la vidéo doit donc
    en hériter sans une ligne de plus. Le vérifier plutôt que le supposer est
    tout l'intérêt de ce contrôle — et il mesure les mêmes grandeurs que
    `compositor/checks.py` sur les titres.
    """
    box_rect = dict(path=FRAMING, end=99.0, fit="stretch", x=30.0, y=35.0, w=40.0, h=30.0)
    scene_w = scene_h = 400

    def frame(transform: Transform) -> np.ndarray:
        layer = _video_layer(transform=transform, **box_rect)
        return _pixels(render_frame(_scene([layer], w=scene_w, h=scene_h), 0.0))

    rest = frame(Transform())
    rest_painted = int((rest[:, :, :3].max(axis=2) > 0).sum())
    expected = round(scene_w * 0.40) * round(scene_h * 0.30)
    print(f"  repos : {rest_painted} px peints (boîte {expected})")
    assert abs(rest_painted - expected) <= max(scene_w, scene_h), (
        f"au repos la vidéo couvre {rest_painted} px, {expected} attendus"
    )

    # Rotation : une rotation pure CONSERVE la surface peinte.
    for angle in (15.0, 45.0, 90.0):
        seen = int((frame(Transform(rotation=angle))[:, :, :3].max(axis=2) > 0).sum())
        diff = (seen - rest_painted) / rest_painted
        print(f"  rotation {angle:5.1f}° : {seen} px peints ({diff:+.4%})")
        assert abs(diff) < 0.02, f"rotation {angle}° : surface à {diff:+.4%}"

    # Échelle : `scale_x = 2` double la largeur de la zone peinte.
    ys, xs = np.nonzero(rest[:, :, :3].max(axis=2) > 0)
    rest_width = xs.max() - xs.min() + 1
    for factor in (2.0, 1.5):
        f = frame(Transform(scale_x=factor))
        _, xs2 = np.nonzero(f[:, :, :3].max(axis=2) > 0)
        rotated_width = xs2.max() - xs2.min() + 1
        ratio = rotated_width / rest_width
        print(f"  scale_x={factor} : largeur {rest_width} → {rotated_width} (×{ratio:.4f})")
        assert abs(ratio - factor) < 0.05, f"scale_x={factor} rendu ×{ratio:.4f}"

    # Translation : `dx`/`dy` déplacent le barycentre d'exactement `dx`/`dy`.
    base = _centroid(rest)
    seen = _centroid(frame(Transform(dx=40.0, dy=-25.0)))
    print(f"  dx=+40 dy=-25 : barycentre {base[0]:.2f},{base[1]:.2f} → "
          f"{seen[0]:.2f},{seen[1]:.2f}")
    assert abs((seen[0] - base[0]) - 40.0) < 0.5, f"dx rendu {seen[0] - base[0]:+.3f}"
    assert abs((seen[1] - base[1]) - -25.0) < 0.5, f"dy rendu {seen[1] - base[1]:+.3f}"

    # Opacité : le gris du milieu de la mire vaut 128 ; à 0,4 d'opacité sur un
    # fond noir il doit valoir 51. C'est la mesure, pas l'aspect, qui tranche.
    center = (int(scene_h * 0.50), int(scene_w * 0.50))
    full = int(rest[center][0])
    translucent = int(frame(Transform(opacity=0.4))[center][0])
    print(f"  opacité 0,4 : canal R {full} → {translucent} "
          f"(attendu {round(full * 0.4)})")
    assert abs(translucent - full * 0.4) <= 2, (
        f"opacité : {translucent} au lieu de {round(full * 0.4)} — "
        "le pinceau ne traverse pas la vidéo"
    )
    decoder.close_all()


# ── 9. les deux chiffres de temps par frame ─────────────────────────────────


def _demo_scene(duration: float) -> Scene:
    """La scène de référence des mesures : portrait 1080×1920, `cover`, un titre."""
    title = Layer(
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
    video = _video_layer(path=str(REALISTIC), end=99.0, fit="cover")
    return _scene([video, title], w=1080, h=1920, duration=duration)


@needs_fonts
def test_timing_figures() -> None:
    """Le temps par frame, en parcours séquentiel puis en accès direct désordonné.

    Sans seuil : ce sont des CHIFFRES à rapporter, pas une assertion. Le seul
    invariant qu'on affirme est l'ordre de grandeur relatif — un accès
    désordonné paie des repositionnements, donc il doit coûter PLUS cher. S'il
    coûtait pareil, c'est que le parcours séquentiel repositionnait déjà à
    chaque frame.
    """
    if not REALISTIC.exists():
        print(f"  source H.264 réaliste absente ({REALISTIC}) — contrôle SAUTÉ")
        return

    count = 90
    scene = _demo_scene(count / FPS)

    decoder.close_all()
    t_start = time.perf_counter()
    for _ in frames(scene):
        pass
    sequential = (time.perf_counter() - t_start) / count * 1000

    indices = list(range(count))
    random.Random(7).shuffle(indices)
    decoder.close_all()
    t_start = time.perf_counter()
    for k in indices:
        render_frame(scene, k / FPS)
    shuffled_ms = (time.perf_counter() - t_start) / count * 1000
    decoder.close_all()

    print(f"  séquentiel 1080×1920 cover + titre : {sequential:7.2f} ms/frame")
    print(f"  accès direct désordonné            : {shuffled_ms:7.2f} ms/frame")
    print(f"  surcoût du repositionnement        : ×{shuffled_ms / sequential:.1f}")
    assert shuffled_ms > sequential, (
        "le désordre ne coûte pas plus cher que l'ordre — "
        "le parcours séquentiel repositionne-t-il à chaque frame ?"
    )


# Lit toutes les frames de la source dans un processus fils et imprime combien
# il en a lues avant la première erreur (ou la fin).
_STDIN_READER = """
import sys
from spell.io.decoder import video_decoder, DecoderError
d = video_decoder(sys.argv[1])
n = len(d.instants)
read_count = 0
try:
    for i in range(n):
        d.image(i)
        read_count += 1
except DecoderError:
    pass
print(read_count, n)
"""


def _frames_read_with_stdin_q(path: str) -> tuple[int, int]:
    """(lues, attendues) par un fils dont le stdin porte un `q`."""
    env = {**os.environ, "PYTHONPATH": str(Path(decoder.__file__).parents[2])}
    output = subprocess.run(
        [sys.executable, "-c", _STDIN_READER, path],
        input=b"q\n" * 64, capture_output=True, env=env,
    ).stdout.split()
    return int(output[0]), int(output[1])


def test_stdin_ignored() -> None:
    """Un `q` sur le stdin du processus ne doit pas tronquer la lecture.

    ffmpeg lit stdin pour ses commandes clavier et quitte sur `q` ; sans
    `-nostdin` le flux est coupé en silence (stderr part à DEVNULL). Falsifié :
    sans l'option, ce contrôle voit moins de frames qu'attendu.
    """
    read_count, expected_frames = _frames_read_with_stdin_q(PATTERN)
    print(f"  stdin « q » : {read_count}/{expected_frames} frames lues")
    assert expected_frames >= 200, f"source trop courte ({expected_frames}) pour mesurer"
    assert read_count == expected_frames, (
        f"lecture tronquée : {read_count}/{expected_frames} frames avec un `q` sur stdin"
    )


CHECKS = (
    test_stdin_ignored,
    test_pattern_time,
    test_sorted_index,
    test_pattern_vfr,
    test_different_frame_rate,
    test_sequential_vs_direct,
    test_round_trip_exact,
    test_opaque_fill,
    test_fits,
    test_time_bounds,
    test_no_orphan_process,
    test_constant_memory,
    test_transform_video,
    test_timing_figures,
)


def _make_realistic() -> None:
    """La source H.264 synthétique : `testsrc2` encodé en High avec B-frames."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "lavfi", "-i", f"testsrc2=size=1920x1080:rate=30:duration={REALISTIC_N / 30}",
            "-frames:v", str(REALISTIC_N), "-an", "-c:v", "libx264", "-profile:v", "high",
            "-preset", "veryfast", "-bf", "2", "-g", "60", "-pix_fmt", "yuv420p",
            str(REALISTIC),
        ],
        check=True,
    )


def setup_module(module=None) -> None:
    """Fabrique les sources avant le premier contrôle (`pytest`), une fois."""
    _make_pattern()
    _make_pattern_24()
    _make_pattern_vfr()
    _make_framing()
    _make_realistic()


if __name__ == "__main__":
    _make_pattern()
    _make_pattern_24()
    _make_pattern_vfr()
    _make_framing()
    _make_realistic()
    print(f"mire {PATTERN_N} frames {PATTERN_W}×{PATTERN_H} -> {PATTERN}")
    print(f"mire VFR {len(VFR_KEPT)} frames pour {VFR_SOURCE_N / FPS:.3f} s "
          f"-> {PATTERN_VFR}")
    print(f"mire de cadrage {FRAMING_W}×{FRAMING_H} (16:9) -> {FRAMING}\n")
    for check in CHECKS:
        print(check.__name__)
        check()
    decoder.close_all()
    print(f"OK — {len(CHECKS)} contrôles")
