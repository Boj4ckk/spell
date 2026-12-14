"""Contrôles de l'encodeur — l'aller-retour se vérifie au BIT, pas à l'œil.

    uv run pytest tests/oracles/test_encoder.py -s

Le contrôle qui compte est l'ALLER-RETOUR SANS PERTE : la frame `k` ré-extraite
de la vidéo doit être STRICTEMENT identique à `render_frame(scene, k / fps)`.
C'est une égalité et non une ressemblance, parce que rien sur le trajet n'a le
droit de convertir : `bgr0` d'un bout à l'autre, ffv1 l'accepte nativement,
donc ni YUV ni sous-échantillonnage de chrominance.

Sa beauté est que la NATURE de l'écart nomme le bug — petits écarts sur les
couleurs saturées : une conversion YUV s'est glissée là ; rouge et bleu
échangés : l'ordre des octets ; écarts sur les seuls pixels semi-transparents :
l'alpha prémultiplié mal déclaré ; une frame entièrement différente : un
décalage d'indexation ; tout juste sauf la dernière : une erreur de compte.
D'où les nombres imprimés à chaque passage, même quand ça marche : le jour où
ça casse, ils désignent le coupable sans qu'on ait à chercher.

La scène d'essai est bâtie pour que chacun de ces écarts soit VISIBLE : des
couleurs saturées et asymétriques en rouge/bleu (un magenta se moquerait d'une
inversion), un calque qui n'existe qu'au milieu de la séquence, un calque
tourné, et un calque semi-opaque qui éprouve l'hypothèse d'alpha.

La non-régression des 10 PNG de `compositor/demos.py` et `compositor/main.py`
n'est pas ici : elle se mesure contre un rendu ANTÉRIEUR au changement, que le
dépôt ne porte pas. Elle se fait par empreintes, hors de ce fichier.
"""

import inspect
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np

from spell.io.encoder import (
    BYTES_PER_PIXEL,
    PIXEL_FORMAT,
    EncoderError,
    _command,
    encode,
    extract_frame,
    probe,
)
from spell.io.mesures import sonde
from spell.render.compositor import (
    frame_count,
    frames,
    render_frame,
)
from spell.scene import (
    AudioClip,
    Background,
    Layer,
    Scene,
    Shadow,
    SolidFill,
    Stroke,
    Style,
    TitleContent,
    Transform,
)
from tests.polices import necessite_polices

# Dossier temporaire PROPRE à la session : les sorties ne vont jamais dans le dépôt.
OUT = Path(tempfile.mkdtemp(prefix="spell_encoder_checks_"))

# Largeur IMPAIRE, délibérément : `tobytes()` rend le tampon natif de la
# surface, et une ligne complétée pour l'alignement y ajouterait des octets de
# bourrage que le tube prendrait pour des pixels. Mesuré sans bourrage
# (1081×33 : 142 692 octets, soit exactement 1081×33×4), mais une largeur
# ronde ne le prouverait jamais.
LARGEUR, HAUTEUR = 541, 961
FPS = 30.0

# 2 s à 30 i/s = 60 frames, indices 0 à 59. Le calque éphémère vit sur
# [1,0 ; 2,0) : il doit donc occuper les frames 30 à 59, ce qui met sa borne
# de SORTIE exactement sur la dernière frame — les deux pièges d'indexation
# (décalage d'une frame, frame de trop ou de moins) tombent au même endroit.
DUREE = 2.0
FLASH_START, FLASH_END = 1.0, 2.0

# La bande de lignes que SEUL le calque éphémère peut atteindre, en fraction de
# la hauteur. Détecter par les pixels et non par le modèle est tout l'intérêt :
# interroger `active_layers` reviendrait à demander au suspect de témoigner.
BANDE_FLASH = (0.72, 0.99)
SEUIL_ENCRE = 128

# Couleurs SATURÉES et ASYMÉTRIQUES en rouge/bleu. Le saturé trahit une
# conversion YUV, qui n'a pas de quoi représenter les primaires pleines ;
# l'asymétrie trahit l'inversion des octets, qu'un magenta (#FF00FF, invariant
# par échange R↔B) laisserait passer sans un mot.
ROUGE = Style(fill=SolidFill(color="#FF2A00"))
BLEU = Style(fill=SolidFill(color="#0A5CFF"))
BLANC = Style(
    fill=SolidFill(color="#FFFFFF"),
    strokes=[Stroke(width=0.3, fill=SolidFill(color="#101010"))],
    shadows=[Shadow(dx=0.06, dy=0.06, blur=0.12, fill=SolidFill(color="#000000"))],
)


# ── la scène d'essai ────────────────────────────────────────────────────────


def _titre(
    text: str, style: Style, fond: Optional[Style] = None
) -> TitleContent:
    return TitleContent(
        text=text, font_id="anton", font_size=6.0, style=style,
        background=Background(style=fond) if fond is not None else None,
    )


def _scene(
    width: int = LARGEUR,
    height: int = HAUTEUR,
    duration: float = DUREE,
    fps: float = FPS,
) -> Scene:
    """Trois calques, un piège chacun — la même scène sert tous les contrôles.

    Paramétrée plutôt que recopiée : les contrôles de mémoire et de temps
    réclament d'autres tailles et d'autres durées, et deux scènes jumelles qui
    divergeraient d'un détail rendraient leurs verdicts incomparables.
    """
    return Scene(
        width=width, height=height, fps=fps, duration=duration,
        layers=[
            # Permanent, habillé : contour et ombre débordent de la boîte, donc
            # le composite passe par le chemin du débord sur toute la séquence.
            Layer(
                id="permanent", kind="title", z=1,
                start=0.0, end=duration,
                x=6.0, y=8.0, width=88.0, height=12.0,
                content=_titre("HILITE", BLANC, fond=BLEU),
            ),
            # Tourné, agrandi, SEMI-OPAQUE : l'opacité passe par le pinceau et
            # produit des pixels mi-chemin du fond — exactement ceux sur
            # lesquels un alpha prémultiplié mal déclaré se verrait.
            Layer(
                id="tourne", kind="title", z=2,
                start=0.0, end=duration,
                x=20.0, y=42.0, width=60.0, height=12.0,
                content=_titre("TOURNE", ROUGE),
                transform=Transform(rotation=15.0, scale_x=1.25, scale_y=1.25,
                                    opacity=0.6),
            ),
            # Éphémère, dans sa propre bande de lignes.
            Layer(
                id="flash", kind="title", z=3,
                start=FLASH_START, end=FLASH_END,
                x=6.0, y=78.0, width=88.0, height=12.0,
                content=_titre("FLASH", ROUGE, fond=BLEU),
            ),
        ],
    )


# ── briques de mesure ───────────────────────────────────────────────────────


def _bgra(octets: bytes, scene: Scene) -> np.ndarray:
    """Les octets du tube en tableau (H, W, 4), dans l'ordre natif B, G, R, X."""
    return np.frombuffer(octets, np.uint8).reshape(
        scene.height, scene.width, BYTES_PER_PIXEL
    )


def _ecart(rendu: bytes, relu: bytes, scene: Scene) -> dict:
    """Tout ce qu'il faut pour NOMMER un écart, pas seulement le constater.

    Seuls les trois canaux de couleur sont comparés : le quatrième octet est
    déclaré comme du remplissage de part et d'autre, Skia y laisse 255 et le
    décodeur y met 0. Le comparer ferait échouer un aller-retour parfait sur un
    octet qui ne porte aucune information — et l'hypothèse qui autorise à
    l'ignorer est elle-même vérifiée, par `test_opacite`.
    """
    a = _bgra(rendu, scene).astype(np.int16)
    b = _bgra(relu, scene).astype(np.int16)
    d = np.abs(a[:, :, :3] - b[:, :, :3])
    touche = d.max(axis=2) > 0
    bleu, vert, rouge = (int(v) for v in d.max(axis=(0, 1)))
    detail = {"max_B": bleu, "max_V": vert, "max_R": rouge,
              "pixels": int(touche.sum())}
    if detail["pixels"]:
        ys, xs = np.nonzero(touche)
        y, x = int(ys[0]), int(xs[0])
        detail["bbox"] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        detail["lignes"] = len(np.unique(ys))
        detail["premier"] = (x, y, tuple(int(v) for v in a[y, x]),
                             tuple(int(v) for v in b[y, x]))
    return detail


def _encre_bande(image) -> int:
    """Le nombre de pixels peints dans la bande réservée au calque éphémère."""
    octets = np.frombuffer(image.tobytes(), np.uint8).reshape(
        image.height(), image.width(), BYTES_PER_PIXEL
    )
    haut = int(BANDE_FLASH[0] * image.height())
    bas = int(BANDE_FLASH[1] * image.height())
    bande = octets[haut:bas, :, :3]
    return int((bande.max(axis=2) >= SEUIL_ENCRE).sum())


def _rss_ko() -> int:
    """La mémoire résidente du processus, en Ko — lue dans /proc, sans dépendance."""
    for ligne in Path("/proc/self/status").read_text().splitlines():
        if ligne.startswith("VmRSS:"):
            return int(ligne.split()[1])
    raise RuntimeError("VmRSS introuvable : la mesure ne peut pas être affirmée")


# ── LE SIGNAL ───────────────────────────────────────────────────────────────


@necessite_polices
def test_aller_retour_bit_exact() -> None:
    """La frame ré-extraite est IDENTIQUE à celle rendue. Plusieurs frames.

    La première, la dernière, et celle qui tombe pile sur la borne d'entrée du
    calque éphémère : une seule frame juste ne dit rien, puisque chaque forme
    d'échec frappe un endroit différent de la séquence.
    """
    scene = _scene()
    # `pixel_format` EXPLICITE : l'égalité au bit est une propriété du couple
    # (ffv1, bgr0), pas du défaut de l'encodeur — qui est `yuv420p` pour la
    # sortie, et ne l'aurait donc pas préservée.
    chemin = encode(scene, OUT / "encoder_signal.mkv", pixel_format=PIXEL_FORMAT)
    dernier = frame_count(scene) - 1
    frontiere = round(FLASH_START * scene.fps)
    for k in (0, frontiere, frontiere - 1, dernier):
        rendu = render_frame(scene, k / scene.fps).tobytes()
        detail = _ecart(rendu, extract_frame(chemin, scene, k), scene)
        print(f"  frame {k:>2} : écart max B/V/R {detail['max_B']}/"
              f"{detail['max_V']}/{detail['max_R']}  "
              f"pixels touchés {detail['pixels']}  {detail.get('premier', '')}")
        assert detail["pixels"] == 0, (
            f"frame {k} : l'aller-retour n'est pas au bit — {detail}"
        )


# ── les sept contrôles ──────────────────────────────────────────────────────


@necessite_polices
def test_compte_de_frames() -> None:
    """Le conteneur annonce exactement `round(duration * fps)` frames.

    Lu par `ffprobe -count_frames`, qui DÉCODE pour compter : un compte écrit
    dans l'en-tête ne prouverait que l'intention de l'encodeur.
    """
    for duration, attendu in ((2.0, 60), (2.49, 75), (2.51, 75)):
        scene = _scene(duration=duration)
        # 2,49 s et 2,51 s encadrent 75,0 frames : l'arrondi au plus proche en
        # rend 75 des deux côtés, là où un plafonnement en rendrait 76 à
        # gauche. C'est la durée qui fait foi, pas la grille.
        assert frame_count(scene) == attendu, "le compte du modèle a changé"
        lu = probe(encode(scene, OUT / "encoder_compte.mkv"))
        print(f"  durée {duration} s → modèle {attendu}, conteneur {lu['frames']}")
        assert lu["frames"] == attendu, (
            f"durée {duration} s : {lu['frames']} frames dans le conteneur, "
            f"{attendu} attendues"
        )


@necessite_polices
def test_cadence_et_duree() -> None:
    """`fps` exactement celle de la scène, durée à moins d'une période près."""
    scene = _scene()
    # `pixel_format=PIXEL_FORMAT` explicite : le défaut de sortie est désormais
    # `yuv420p`, et ce contrôle prouve précisément l'absence de conversion — il
    # doit donc réclamer le format du tube pour que l'assertion ait un sens.
    lu = probe(encode(scene, OUT / "encoder_cadence.mkv", pixel_format=PIXEL_FORMAT))
    periode = 1.0 / scene.fps
    print(f"  fps {lu['fps']} (scène {scene.fps})  durée {lu['duration']:.4f} s "
          f"(scène {scene.duration})  pix_fmt {lu['pix_fmt']}  "
          f"{lu['width']}×{lu['height']}")
    assert lu["fps"] == scene.fps, f"cadence {lu['fps']} au lieu de {scene.fps}"
    assert abs(lu["duration"] - scene.duration) < periode, (
        f"durée {lu['duration']} s, écart supérieur à une frame"
    )
    assert (lu["width"], lu["height"]) == (scene.width, scene.height), (
        "la largeur impaire a été rabotée en route"
    )
    assert lu["pix_fmt"] == PIXEL_FORMAT, (
        f"la piste est en {lu['pix_fmt']} : quelque chose a converti, et "
        f"l'égalité au bit n'était alors qu'une chance"
    )


@necessite_polices
def test_bornes_de_calque() -> None:
    """Un calque sur [1,0 ; 2,0) à 30 i/s occupe EXACTEMENT les frames 30 à 59.

    Deux mesures, par les PIXELS dans les deux cas. Le balayage complet se fait
    sur `frames()`, là où vit l'indexation ; les trois frames décisives — la
    dernière d'avant, la première d'après, la dernière de la séquence — sont
    reprises sur la vidéo DÉCODÉE, pour que la chaîne entière soit jugée et pas
    seulement le générateur.
    """
    scene = _scene()
    presence = [_encre_bande(image) > 0 for image in frames(scene)]
    vus = [k for k, p in enumerate(presence) if p]
    attendus = list(range(round(FLASH_START * scene.fps),
                          round(FLASH_END * scene.fps)))
    print(f"  rendu : frames {vus[0]} à {vus[-1]} ({len(vus)} frames), "
          f"attendu {attendus[0]} à {attendus[-1]} ({len(attendus)})")
    assert vus == attendus, (
        f"le calque éphémère occupe {vus[0]}–{vus[-1]} au lieu de "
        f"{attendus[0]}–{attendus[-1]}"
    )

    chemin = encode(scene, OUT / "encoder_bornes.mkv")
    for k, doit in ((attendus[0] - 1, False), (attendus[0], True),
                    (attendus[-1], True)):
        octets = extract_frame(chemin, scene, k)
        bande = _bgra(octets, scene)[
            int(BANDE_FLASH[0] * scene.height):int(BANDE_FLASH[1] * scene.height),
            :, :3,
        ]
        encre = int((bande.max(axis=2) >= SEUIL_ENCRE).sum())
        print(f"  décodé : frame {k} → {encre} pixels d'encre, attendu "
              f"{'du' if doit else 'rien'}")
        assert (encre > 0) is doit, (
            f"frame {k} décodée : {encre} pixels d'encre, le calque devrait "
            f"être {'présent' if doit else 'absent'}"
        )


@necessite_polices
def test_opacite() -> None:
    """Toute frame produite a un alpha de 255 PARTOUT.

    C'est l'hypothèse qui autorise à déclarer le quatrième octet comme du
    remplissage, et donc à ne jamais avoir à dé-multiplier l'alpha de Skia.
    Elle tient parce que `toile()` efface au noir OPAQUE — mais une hypothèse
    non vérifiée est une hypothèse qui se brisera en silence, et le calque
    semi-opaque de la scène est précisément là pour la mettre à l'épreuve.
    """
    scene = _scene()
    pire = 255
    for k, image in enumerate(frames(scene)):
        alpha = _bgra(image.tobytes(), scene)[:, :, 3]
        mini = int(alpha.min())
        pire = min(pire, mini)
        assert mini == 255, (
            f"frame {k} : alpha descend à {mini} sur "
            f"{int((alpha < 255).sum())} pixels — l'export sans alpha n'est "
            f"plus légitime"
        )
    print(f"  {frame_count(scene)} frames, alpha minimal observé {pire}")


def _poids_ko(scene: Scene, frames_retenues: int) -> int:
    """Ce que coûteraient `frames_retenues` frames de cette scène, en Ko."""
    taille = scene.width * scene.height * BYTES_PER_PIXEL
    return frames_retenues * taille // 1024


@necessite_polices
def test_memoire_constante() -> None:
    """La mémoire ne croît pas avec la durée — prouvé par la MESURE.

    Deux encodages de même taille d'image, dans un rapport de dix sur la durée.
    Le seuil est volontairement exprimé en nombre de FRAMES VIVANTES et non en
    fraction de ce qu'une liste coûterait : une borne en fraction se relâcherait
    d'autant que la séquence s'allonge, alors que l'invariant à prouver est que
    la durée n'entre pas dans l'équation.

    La mesure finit par son ÉTALONNAGE, et c'est le morceau qui compte : une
    sonde qui rend « +0 Ko » ne prouve rien tant qu'on n'a pas montré qu'elle
    sait voir quelque chose. On retient donc délibérément la séquence dans une
    liste, et la sonde doit s'en apercevoir. Étalonnée APRÈS les encodages :
    libérer 120 Mio avant les aurait fait tourner dans une réserve déjà
    concédée par l'allocateur, et un encodeur qui matérialiserait tout y
    passerait inaperçu.
    """
    assert inspect.isgenerator(frames(_scene())), (
        "frames() n'est pas un générateur : toute la séquence est en mémoire"
    )
    # Un premier encodage pour chauffer : polices, Skia et l'allocateur
    # réservent au premier passage, et cette réserve n'est pas de la croissance.
    encode(_scene(width=540, height=960, duration=0.5), OUT / "encoder_chauffe.mkv")
    mesures = {}
    for duration in (2.0, 20.0):
        scene = _scene(width=540, height=960, duration=duration)
        n = frame_count(scene)
        avant = _rss_ko()
        encode(scene, OUT / "encoder_memoire.mkv")
        mesures[duration] = croissance = _rss_ko() - avant
        print(f"  {duration:>4} s / {n:>3} frames : RSS {avant} → "
              f"{avant + croissance} Ko (+{croissance}) ; la séquence retenue "
              f"pèserait {_poids_ko(scene, n)} Ko")
        assert croissance < _poids_ko(scene, 3), (
            f"{duration} s : la mémoire a crû de {croissance} Ko, soit plus de "
            f"trois frames vivantes — l'encodeur en retient"
        )
    assert mesures[20.0] <= max(mesures[2.0], 0) + 2048, (
        f"dix fois plus de frames ont coûté {mesures[20.0]} Ko contre "
        f"{mesures[2.0]} Ko : la mémoire suit la durée"
    )

    scene = _scene(width=540, height=960, duration=2.0)
    avant = _rss_ko()
    retenues = list(frames(scene))
    vu = _rss_ko() - avant
    attendu = _poids_ko(scene, len(retenues))
    del retenues
    print(f"  étalonnage : {frame_count(scene)} frames RETENUES dans une liste "
          f"→ RSS +{vu} Ko pour {attendu} Ko de pixels")
    assert vu > attendu / 2, (
        f"la sonde n'a vu que {vu} Ko en retenant {attendu} Ko de frames : "
        f"elle ne mesure rien, et les verdicts ci-dessus ne valent rien"
    )


@necessite_polices
def test_echec_ffmpeg_leve() -> None:
    """Une invocation invalide LÈVE, avec la plainte d'ffmpeg dedans.

    Un encodeur qui échoue en silence laisse un fichier tronqué que personne ne
    remarque avant la livraison. Deux façons de rater, qui ne se ressemblent
    pas : un codec inconnu, qu'ffmpeg refuse AVANT d'ouvrir le tube — l'écriture
    de la première frame part alors dans le vide et doit malgré tout remonter la
    cause réelle ; et un conteneur qui ne sait pas porter ffv1, refusé au
    moment de l'écriture.
    """
    scene = _scene(duration=1 / FPS)
    for libelle, kwargs, path in (
        ("codec inconnu", {"codec": "pas_un_codec"}, OUT / "encoder_rate.mkv"),
        ("conteneur incompatible", {}, OUT / "encoder_rate.wav"),
    ):
        try:
            encode(scene, path, **kwargs)
        except EncoderError as e:
            premiere = str(e).strip().splitlines()[-1]
            print(f"  {libelle} → EncoderError : {premiere[:96]}")
            assert "ffmpeg" in str(e), "la commande fautive n'est pas dans l'exception"
            assert premiere, "l'exception ne porte pas le stderr d'ffmpeg"
            continue
        raise AssertionError(f"{libelle} : aucune exception, l'échec est silencieux")


@necessite_polices
def test_non_regression_rendu() -> None:
    """`render_frame` est intact : `frames()` n'est que sa répétition.

    La vraie non-régression se joue sur les 10 PNG, par empreintes, hors d'ici
    (ce fichier n'a pas de référence d'avant le changement). Ce contrôle garde
    le point de jonction : la frame `k` de la séquence doit être EXACTEMENT
    celle que `render_frame` rend à `k / fps`, sinon le générateur a introduit
    un échantillonnage de son cru.
    """
    scene = _scene()
    for k, image in enumerate(frames(scene)):
        attendu = render_frame(scene, k / scene.fps).tobytes()
        assert image.tobytes() == attendu, (
            f"frame {k} : la séquence diverge de render_frame(scene, {k}/fps)"
        )
    print(f"  {frame_count(scene)} frames identiques à render_frame(scene, k/fps)")


# ── les mesures, sans seuil ─────────────────────────────────────────────────


def mesure_temps() -> None:
    """Le temps par frame et le total pour 10 s en 1080×1920.

    Sans seuil : c'est le chiffre qui décidera si le cache de rastérisation doit
    passer devant le reste de la feuille de route. Le rendu est mesuré à part de
    l'encodage, sinon on ne saurait pas lequel des deux coûte.
    """
    scene = _scene(width=1080, height=1920, duration=10.0)
    render_frame(scene, 0.0)  # chauffe : la première frame paie les polices
    depart = time.perf_counter()
    octets = sum(len(image.tobytes()) for image in frames(scene))
    rendu = time.perf_counter() - depart
    depart = time.perf_counter()
    chemin = encode(scene, OUT / "encoder_temps.mkv")
    total = time.perf_counter() - depart
    n = frame_count(scene)
    print(f"  1080×1920, {scene.duration} s, {n} frames, {octets / 2**20:.0f} Mio bruts")
    print(f"  rendu seul      : {rendu:.2f} s  ({rendu / n * 1000:.1f} ms/frame)")
    print(f"  rendu + encodage: {total:.2f} s  ({total / n * 1000:.1f} ms/frame)")
    print(f"  encodage seul   : {total - rendu:.2f} s  "
          f"({(total - rendu) / n * 1000:.1f} ms/frame)")
    print(f"  -> {chemin}  ({chemin.stat().st_size / 2**20:.1f} Mio)")


def demo() -> None:
    """La vidéo à regarder : un calque qui apparaît et disparaît, un transformé.

    En ffv1 pour rester la sortie du contrat, et en H.264 à côté parce qu'un
    .mkv en ffv1 ne s'ouvre pas dans un navigateur — c'est la même scène, pas
    la même destination.
    """
    scene = _scene(width=1080, height=1920, duration=4.0)
    for nom, kwargs in (
        ("encoder_demo.mkv", {}),
        ("encoder_demo.mp4", {"codec": "libx264", "pixel_format": "yuv420p"}),
    ):
        chemin = encode(scene, OUT / nom, **kwargs)
        print(f"  -> {chemin.resolve()}  "
              f"({chemin.stat().st_size / 2**20:.2f} Mio, "
              f"{frame_count(scene)} frames, {scene.duration} s)")


# ── le court-circuit de l'audio (étape 1) ───────────────────────────────────


# La commande attendue pour une scène SANS audio, écrite EN DUR : c'est l'oracle
# du court-circuit, et il doit être indépendant du code qu'il juge — comparer
# `_command` à `_command` ne prouverait rien. `-an` y figure, et c'est le point :
# une scène muette sort exactement comme avant que l'audio existe. Les valeurs
# viennent de `_scene()` : 541×961, 30.0 i/s, ffv1 en sortie yuv420p.
COMMANDE_MUETTE = [
    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
    "-f", "rawvideo",
    "-pix_fmt", "bgr0",
    "-s", "541x961",
    "-r", "30.0",
    "-i", "-",
    "-an",
    "-c:v", "ffv1",
    "-pix_fmt", "yuv420p",
    "x.mkv",
]


def test_court_circuit_commande() -> None:
    """`_command` rend EXACTEMENT la liste d'avant, `-an` compris, sans audio.

    C'est le contrôle le plus fort du lot : il échoue en millisecondes, sans
    ffmpeg ni fichier, avec un message qui nomme l'élément qui a bougé. Une liste
    « équivalente » ne suffit pas — la discipline du projet n'est pas « le
    résultat se ressemble », c'est « le chemin est le même ». La liste attendue
    est écrite EN DUR : la comparer à `_command` reviendrait à demander au
    suspect de témoigner.
    """
    obtenu = _command(_scene(), "x.mkv", "ffv1", "yuv420p")
    # Élément par élément, plutôt qu'une égalité de listes : le message doit dire
    # LEQUEL a changé, pas seulement que « ça a changé ».
    assert len(obtenu) == len(COMMANDE_MUETTE), (
        f"{len(obtenu)} arguments au lieu de {len(COMMANDE_MUETTE)} :\n"
        f"  obtenu  : {obtenu}\n  attendu : {COMMANDE_MUETTE}"
    )
    for i, (a, b) in enumerate(zip(COMMANDE_MUETTE, obtenu)):
        assert a == b, (
            f"argument {i} : {b!r} au lieu de {a!r} — le court-circuit "
            f"bit-exact de la scène sans audio a bougé"
        )
    print(f"  {len(obtenu)} arguments, identiques à la liste littérale (\"-an\" compris)")


def test_scene_audio_vide() -> None:
    """`Scene` sans argument `audio` : une LISTE vide, pas un flottant proche de zéro.

    C'est le niveau 1 du court-circuit : la liste vide par défaut fait passer
    tout appelant existant sans qu'il change. Le distinguer d'un `0.0` n'est pas
    une coquetterie — `if not scene.audio` est un test EXACT, ce qu'une
    comparaison de flottants n'est jamais.
    """
    scene = _scene()
    assert isinstance(scene.audio, list), (
        f"`Scene.audio` est un {type(scene.audio).__name__}, pas une liste"
    )
    assert scene.audio == [], f"`Scene().audio` vaut {scene.audio!r}, pas []"
    assert not scene.audio, "la liste vide ne doit pas être tenue pour vraie"
    print(f"  scene.audio == {scene.audio!r}, de type {type(scene.audio).__name__}")


@necessite_polices
def test_audio_produit_piste() -> None:
    """Une scène qui PORTE de l'audio produit un livrable QUI A une piste audio.

    Ce contrôle REMPLACE `test_audio_non_implemente` (étape 1), qui exigeait une
    `NotImplementedError` : à l'étape 2 une scène sonore ne lève plus, elle rend
    du son. Le muxage en `-c:v copy` encode l'AAC UNE SEULE FOIS à la fusion — et
    c'est bien là, sur le CONTENEUR, que la piste se lit : `ffprobe` doit y
    trouver un flux audio de la longueur du montage, pas un fichier muet.
    """
    scene = _scene(width=540, height=960)
    wav = OUT / "encoder_audio_src.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
         "-t", str(scene.duration), str(wav)],
        check=True,
    )
    scene.audio = [AudioClip(path=str(wav), start_sample=0,
                             end_sample=round(scene.duration * 48000))]
    chemin = encode(scene, OUT / "encoder_audio.mp4",
                    codec="libx264", pixel_format="yuv420p")
    lu = sonde(chemin)
    print(f"  encode(scène sonore) → piste {lu['codec']} {lu['sample_rate']} Hz "
          f"{lu['channels']} canaux, duration_ts={lu['duration_ts']}, "
          f"start_pts={lu['start_pts']}")
    assert lu["codec"] == "aac", f"la piste audio est en {lu['codec']}, pas en AAC"
    assert lu["duration_ts"] == round(scene.duration * 48000), (
        f"duration_ts={lu['duration_ts']} : la piste audio n'a pas la longueur du montage"
    )
    assert lu["start_pts"] == 0, (
        f"start_pts={lu['start_pts']} : l'audio ne démarre pas avec la vidéo"
    )


CHECKS = (
    test_aller_retour_bit_exact,
    test_compte_de_frames,
    test_cadence_et_duree,
    test_bornes_de_calque,
    test_opacite,
    test_memoire_constante,
    test_echec_ffmpeg_leve,
    test_non_regression_rendu,
    test_court_circuit_commande,
    test_scene_audio_vide,
    test_audio_produit_piste,
    mesure_temps,
    demo,
)


if __name__ == "__main__":
    for check in CHECKS:
        print(check.__name__)
        check()
    print(f"OK — {len(CHECKS) - 2} contrôles, 2 mesures")
