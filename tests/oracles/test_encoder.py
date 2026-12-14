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
from spell.io.measures import probe_audio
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
from tests.font_guard import needs_fonts

# Dossier temporaire PROPRE à la session : les sorties ne vont jamais dans le dépôt.
OUT = Path(tempfile.mkdtemp(prefix="spell_encoder_checks_"))

# Largeur IMPAIRE, délibérément : `tobytes()` rend le tampon natif de la
# surface, et une ligne complétée pour l'alignement y ajouterait des octets de
# bourrage que le tube prendrait pour des pixels. Mesuré sans bourrage
# (1081×33 : 142 692 octets, soit exactement 1081×33×4), mais une largeur
# ronde ne le prouverait jamais.
SCENE_WIDTH, SCENE_HEIGHT = 541, 961
FPS = 30.0

# 2 s à 30 i/s = 60 frames, indices 0 à 59. Le calque éphémère vit sur
# [1,0 ; 2,0) : il doit donc occuper les frames 30 à 59, ce qui met sa borne
# de SORTIE exactement sur la dernière frame — les deux pièges d'indexation
# (décalage d'une frame, frame de trop ou de moins) tombent au même endroit.
DURATION = 2.0
FLASH_START, FLASH_END = 1.0, 2.0

# La bande de lignes que SEUL le calque éphémère peut atteindre, en fraction de
# la hauteur. Détecter par les pixels et non par le modèle est tout l'intérêt :
# interroger `active_layers` reviendrait à demander au suspect de témoigner.
FLASH_BAND = (0.72, 0.99)
INK_THRESHOLD = 128

# Couleurs SATURÉES et ASYMÉTRIQUES en rouge/bleu. Le saturé trahit une
# conversion YUV, qui n'a pas de quoi représenter les primaires pleines ;
# l'asymétrie trahit l'inversion des octets, qu'un magenta (#FF00FF, invariant
# par échange R↔B) laisserait passer sans un mot.
RED = Style(fill=SolidFill(color="#FF2A00"))
BLUE = Style(fill=SolidFill(color="#0A5CFF"))
WHITE = Style(
    fill=SolidFill(color="#FFFFFF"),
    strokes=[Stroke(width=0.3, fill=SolidFill(color="#101010"))],
    shadows=[Shadow(dx=0.06, dy=0.06, blur=0.12, fill=SolidFill(color="#000000"))],
)


# ── la scène d'essai ────────────────────────────────────────────────────────


def _title(
    text: str, style: Style, background_style: Optional[Style] = None
) -> TitleContent:
    return TitleContent(
        text=text, font_id="anton", font_size=6.0, style=style,
        background=Background(style=background_style) if background_style is not None else None,
    )


def _scene(
    width: int = SCENE_WIDTH,
    height: int = SCENE_HEIGHT,
    duration: float = DURATION,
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
                content=_title("HILITE", WHITE, background_style=BLUE),
            ),
            # Tourné, agrandi, SEMI-OPAQUE : l'opacité passe par le pinceau et
            # produit des pixels mi-chemin du fond — exactement ceux sur
            # lesquels un alpha prémultiplié mal déclaré se verrait.
            Layer(
                id="rotated", kind="title", z=2,
                start=0.0, end=duration,
                x=20.0, y=42.0, width=60.0, height=12.0,
                content=_title("TOURNE", RED),
                transform=Transform(rotation=15.0, scale_x=1.25, scale_y=1.25,
                                    opacity=0.6),
            ),
            # Éphémère, dans sa propre bande de lignes.
            Layer(
                id="flash", kind="title", z=3,
                start=FLASH_START, end=FLASH_END,
                x=6.0, y=78.0, width=88.0, height=12.0,
                content=_title("FLASH", RED, background_style=BLUE),
            ),
        ],
    )


# ── briques de mesure ───────────────────────────────────────────────────────


def _bgra(raw_bytes: bytes, scene: Scene) -> np.ndarray:
    """Les octets du tube en tableau (H, W, 4), dans l'ordre natif B, G, R, X."""
    return np.frombuffer(raw_bytes, np.uint8).reshape(
        scene.height, scene.width, BYTES_PER_PIXEL
    )


def _diff_report(rendered: bytes, reread: bytes, scene: Scene) -> dict:
    """Tout ce qu'il faut pour NOMMER un écart, pas seulement le constater.

    Seuls les trois canaux de couleur sont comparés : le quatrième octet est
    déclaré comme du remplissage de part et d'autre, Skia y laisse 255 et le
    décodeur y met 0. Le comparer ferait échouer un aller-retour parfait sur un
    octet qui ne porte aucune information — et l'hypothèse qui autorise à
    l'ignorer est elle-même vérifiée, par `test_opacity`.
    """
    a = _bgra(rendered, scene).astype(np.int16)
    b = _bgra(reread, scene).astype(np.int16)
    d = np.abs(a[:, :, :3] - b[:, :, :3])
    touched = d.max(axis=2) > 0
    blue, green, red = (int(v) for v in d.max(axis=(0, 1)))
    details = {"max_B": blue, "max_G": green, "max_R": red,
              "pixels": int(touched.sum())}
    if details["pixels"]:
        ys, xs = np.nonzero(touched)
        y, x = int(ys[0]), int(xs[0])
        details["bbox"] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        details["rows"] = len(np.unique(ys))
        details["first"] = (x, y, tuple(int(v) for v in a[y, x]),
                             tuple(int(v) for v in b[y, x]))
    return details


def _band_ink(image) -> int:
    """Le nombre de pixels peints dans la bande réservée au calque éphémère."""
    raw_bytes = np.frombuffer(image.tobytes(), np.uint8).reshape(
        image.height(), image.width(), BYTES_PER_PIXEL
    )
    top = int(FLASH_BAND[0] * image.height())
    bottom = int(FLASH_BAND[1] * image.height())
    band = raw_bytes[top:bottom, :, :3]
    return int((band.max(axis=2) >= INK_THRESHOLD).sum())


def _rss_ko() -> int:
    """La mémoire résidente du processus, en Ko — lue dans /proc, sans dépendance."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError("VmRSS introuvable : la mesure ne peut pas être affirmée")


# ── LE SIGNAL ───────────────────────────────────────────────────────────────


@needs_fonts
def test_round_trip_bit_exact() -> None:
    """La frame ré-extraite est IDENTIQUE à celle rendue. Plusieurs frames.

    La première, la dernière, et celle qui tombe pile sur la borne d'entrée du
    calque éphémère : une seule frame juste ne dit rien, puisque chaque forme
    d'échec frappe un endroit différent de la séquence.
    """
    scene = _scene()
    # `pixel_format` EXPLICITE : l'égalité au bit est une propriété du couple
    # (ffv1, bgr0), pas du défaut de l'encodeur — qui est `yuv420p` pour la
    # sortie, et ne l'aurait donc pas préservée.
    out_path = encode(scene, OUT / "encoder_signal.mkv", pixel_format=PIXEL_FORMAT)
    last = frame_count(scene) - 1
    boundary = round(FLASH_START * scene.fps)
    for k in (0, boundary, boundary - 1, last):
        rendered = render_frame(scene, k / scene.fps).tobytes()
        details = _diff_report(rendered, extract_frame(out_path, scene, k), scene)
        print(f"  frame {k:>2} : écart max B/V/R {details['max_B']}/"
              f"{details['max_G']}/{details['max_R']}  "
              f"pixels touchés {details['pixels']}  {details.get('first', '')}")
        assert details["pixels"] == 0, (
            f"frame {k} : l'aller-retour n'est pas au bit — {details}"
        )


# ── les sept contrôles ──────────────────────────────────────────────────────


@needs_fonts
def test_frame_count() -> None:
    """Le conteneur annonce exactement `round(duration * fps)` frames.

    Lu par `ffprobe -count_frames`, qui DÉCODE pour compter : un compte écrit
    dans l'en-tête ne prouverait que l'intention de l'encodeur.
    """
    for duration, expected in ((2.0, 60), (2.49, 75), (2.51, 75)):
        scene = _scene(duration=duration)
        # 2,49 s et 2,51 s encadrent 75,0 frames : l'arrondi au plus proche en
        # rend 75 des deux côtés, là où un plafonnement en rendrait 76 à
        # gauche. C'est la durée qui fait foi, pas la grille.
        assert frame_count(scene) == expected, "le compte du modèle a changé"
        probed = probe(encode(scene, OUT / "encoder_compte.mkv"))
        print(f"  durée {duration} s → modèle {expected}, conteneur {probed['frames']}")
        assert probed["frames"] == expected, (
            f"durée {duration} s : {probed['frames']} frames dans le conteneur, "
            f"{expected} attendues"
        )


@needs_fonts
def test_frame_rate_and_duration() -> None:
    """`fps` exactement celle de la scène, durée à moins d'une période près."""
    scene = _scene()
    # `pixel_format=PIXEL_FORMAT` explicite : le défaut de sortie est désormais
    # `yuv420p`, et ce contrôle prouve précisément l'absence de conversion — il
    # doit donc réclamer le format du tube pour que l'assertion ait un sens.
    probed = probe(encode(scene, OUT / "encoder_cadence.mkv", pixel_format=PIXEL_FORMAT))
    period = 1.0 / scene.fps
    print(f"  fps {probed['fps']} (scène {scene.fps})  durée {probed['duration']:.4f} s "
          f"(scène {scene.duration})  pix_fmt {probed['pix_fmt']}  "
          f"{probed['width']}×{probed['height']}")
    assert probed["fps"] == scene.fps, f"cadence {probed['fps']} au lieu de {scene.fps}"
    assert abs(probed["duration"] - scene.duration) < period, (
        f"durée {probed['duration']} s, écart supérieur à une frame"
    )
    assert (probed["width"], probed["height"]) == (scene.width, scene.height), (
        "la largeur impaire a été rabotée en route"
    )
    assert probed["pix_fmt"] == PIXEL_FORMAT, (
        f"la piste est en {probed['pix_fmt']} : quelque chose a converti, et "
        f"l'égalité au bit n'était alors qu'une chance"
    )


@needs_fonts
def test_layer_bounds() -> None:
    """Un calque sur [1,0 ; 2,0) à 30 i/s occupe EXACTEMENT les frames 30 à 59.

    Deux mesures, par les PIXELS dans les deux cas. Le balayage complet se fait
    sur `frames()`, là où vit l'indexation ; les trois frames décisives — la
    dernière d'avant, la première d'après, la dernière de la séquence — sont
    reprises sur la vidéo DÉCODÉE, pour que la chaîne entière soit jugée et pas
    seulement le générateur.
    """
    scene = _scene()
    present = [_band_ink(image) > 0 for image in frames(scene)]
    seen_frames = [k for k, p in enumerate(present) if p]
    expected_frames = list(range(round(FLASH_START * scene.fps),
                          round(FLASH_END * scene.fps)))
    print(f"  rendu : frames {seen_frames[0]} à {seen_frames[-1]} ({len(seen_frames)} frames), "
          f"attendu {expected_frames[0]} à {expected_frames[-1]} ({len(expected_frames)})")
    assert seen_frames == expected_frames, (
        f"le calque éphémère occupe {seen_frames[0]}–{seen_frames[-1]} au lieu de "
        f"{expected_frames[0]}–{expected_frames[-1]}"
    )

    out_path = encode(scene, OUT / "encoder_bornes.mkv")
    for k, should_show in ((expected_frames[0] - 1, False), (expected_frames[0], True),
                    (expected_frames[-1], True)):
        raw_bytes = extract_frame(out_path, scene, k)
        band = _bgra(raw_bytes, scene)[
            int(FLASH_BAND[0] * scene.height):int(FLASH_BAND[1] * scene.height),
            :, :3,
        ]
        ink = int((band.max(axis=2) >= INK_THRESHOLD).sum())
        print(f"  décodé : frame {k} → {ink} pixels d'encre, attendu "
              f"{'du' if should_show else 'rien'}")
        assert (ink > 0) is should_show, (
            f"frame {k} décodée : {ink} pixels d'encre, le calque devrait "
            f"être {'présent' if should_show else 'absent'}"
        )


@needs_fonts
def test_opacity() -> None:
    """Toute frame produite a un alpha de 255 PARTOUT.

    C'est l'hypothèse qui autorise à déclarer le quatrième octet comme du
    remplissage, et donc à ne jamais avoir à dé-multiplier l'alpha de Skia.
    Elle tient parce que `blank_surface()` efface au noir OPAQUE — mais une hypothèse
    non vérifiée est une hypothèse qui se brisera en silence, et le calque
    semi-opaque de la scène est précisément là pour la mettre à l'épreuve.
    """
    scene = _scene()
    worst = 255
    for k, image in enumerate(frames(scene)):
        alpha = _bgra(image.tobytes(), scene)[:, :, 3]
        minimum = int(alpha.min())
        worst = min(worst, minimum)
        assert minimum == 255, (
            f"frame {k} : alpha descend à {minimum} sur "
            f"{int((alpha < 255).sum())} pixels — l'export sans alpha n'est "
            f"plus légitime"
        )
    print(f"  {frame_count(scene)} frames, alpha minimal observé {worst}")


def _weight_kb(scene: Scene, retained_frames: int) -> int:
    """Ce que coûteraient `retained_frames` frames de cette scène, en Ko."""
    frame_bytes = scene.width * scene.height * BYTES_PER_PIXEL
    return retained_frames * frame_bytes // 1024


@needs_fonts
def test_constant_memory() -> None:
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
    growth_by_duration = {}
    for duration in (2.0, 20.0):
        scene = _scene(width=540, height=960, duration=duration)
        n = frame_count(scene)
        before = _rss_ko()
        encode(scene, OUT / "encoder_memoire.mkv")
        growth_by_duration[duration] = growth = _rss_ko() - before
        print(f"  {duration:>4} s / {n:>3} frames : RSS {before} → "
              f"{before + growth} Ko (+{growth}) ; la séquence retenue "
              f"pèserait {_weight_kb(scene, n)} Ko")
        assert growth < _weight_kb(scene, 3), (
            f"{duration} s : la mémoire a crû de {growth} Ko, soit plus de "
            f"trois frames vivantes — l'encodeur en retient"
        )
    assert growth_by_duration[20.0] <= max(growth_by_duration[2.0], 0) + 2048, (
        f"dix fois plus de frames ont coûté {growth_by_duration[20.0]} Ko contre "
        f"{growth_by_duration[2.0]} Ko : la mémoire suit la durée"
    )

    scene = _scene(width=540, height=960, duration=2.0)
    before = _rss_ko()
    retained = list(frames(scene))
    seen = _rss_ko() - before
    expected = _weight_kb(scene, len(retained))
    del retained
    print(f"  étalonnage : {frame_count(scene)} frames RETENUES dans une liste "
          f"→ RSS +{seen} Ko pour {expected} Ko de pixels")
    assert seen > expected / 2, (
        f"la sonde n'a vu que {seen} Ko en retenant {expected} Ko de frames : "
        f"elle ne mesure rien, et les verdicts ci-dessus ne valent rien"
    )


@needs_fonts
def test_ffmpeg_failure_raises() -> None:
    """Une invocation invalide LÈVE, avec la plainte d'ffmpeg dedans.

    Un encodeur qui échoue en silence laisse un fichier tronqué que personne ne
    remarque avant la livraison. Deux façons de rater, qui ne se ressemblent
    pas : un codec inconnu, qu'ffmpeg refuse AVANT d'ouvrir le tube — l'écriture
    de la première frame part alors dans le vide et doit malgré tout remonter la
    cause réelle ; et un conteneur qui ne sait pas porter ffv1, refusé au
    moment de l'écriture.
    """
    scene = _scene(duration=1 / FPS)
    for label, kwargs, path in (
        ("codec inconnu", {"codec": "pas_un_codec"}, OUT / "encoder_rate.mkv"),
        ("conteneur incompatible", {}, OUT / "encoder_rate.wav"),
    ):
        try:
            encode(scene, path, **kwargs)
        except EncoderError as e:
            first_line = str(e).strip().splitlines()[-1]
            print(f"  {label} → EncoderError : {first_line[:96]}")
            assert "ffmpeg" in str(e), "la commande fautive n'est pas dans l'exception"
            assert first_line, "l'exception ne porte pas le stderr d'ffmpeg"
            continue
        raise AssertionError(f"{label} : aucune exception, l'échec est silencieux")


@needs_fonts
def test_render_non_regression() -> None:
    """`render_frame` est intact : `frames()` n'est que sa répétition.

    La vraie non-régression se joue sur les 10 PNG, par empreintes, hors d'ici
    (ce fichier n'a pas de référence d'avant le changement). Ce contrôle garde
    le point de jonction : la frame `k` de la séquence doit être EXACTEMENT
    celle que `render_frame` rend à `k / fps`, sinon le générateur a introduit
    un échantillonnage de son cru.
    """
    scene = _scene()
    for k, image in enumerate(frames(scene)):
        expected = render_frame(scene, k / scene.fps).tobytes()
        assert image.tobytes() == expected, (
            f"frame {k} : la séquence diverge de render_frame(scene, {k}/fps)"
        )
    print(f"  {frame_count(scene)} frames identiques à render_frame(scene, k/fps)")


# ── les mesures, sans seuil ─────────────────────────────────────────────────


def measure_time() -> None:
    """Le temps par frame et le total pour 10 s en 1080×1920.

    Sans seuil : c'est le chiffre qui décidera si le cache de rastérisation doit
    passer devant le reste de la feuille de route. Le rendu est mesuré à part de
    l'encodage, sinon on ne saurait pas lequel des deux coûte.
    """
    scene = _scene(width=1080, height=1920, duration=10.0)
    render_frame(scene, 0.0)  # chauffe : la première frame paie les polices
    origin = time.perf_counter()
    raw_bytes = sum(len(image.tobytes()) for image in frames(scene))
    rendered = time.perf_counter() - origin
    origin = time.perf_counter()
    out_path = encode(scene, OUT / "encoder_temps.mkv")
    total = time.perf_counter() - origin
    n = frame_count(scene)
    print(f"  1080×1920, {scene.duration} s, {n} frames, {raw_bytes / 2**20:.0f} Mio bruts")
    print(f"  rendu seul      : {rendered:.2f} s  ({rendered / n * 1000:.1f} ms/frame)")
    print(f"  rendu + encodage: {total:.2f} s  ({total / n * 1000:.1f} ms/frame)")
    print(f"  encodage seul   : {total - rendered:.2f} s  "
          f"({(total - rendered) / n * 1000:.1f} ms/frame)")
    print(f"  -> {out_path}  ({out_path.stat().st_size / 2**20:.1f} Mio)")


def demo() -> None:
    """La vidéo à regarder : un calque qui apparaît et disparaît, un transformé.

    En ffv1 pour rester la sortie du contrat, et en H.264 à côté parce qu'un
    .mkv en ffv1 ne s'ouvre pas dans un navigateur — c'est la même scène, pas
    la même destination.
    """
    scene = _scene(width=1080, height=1920, duration=4.0)
    for name, kwargs in (
        ("encoder_demo.mkv", {}),
        ("encoder_demo.mp4", {"codec": "libx264", "pixel_format": "yuv420p"}),
    ):
        out_path = encode(scene, OUT / name, **kwargs)
        print(f"  -> {out_path.resolve()}  "
              f"({out_path.stat().st_size / 2**20:.2f} Mio, "
              f"{frame_count(scene)} frames, {scene.duration} s)")


# ── le court-circuit de l'audio (étape 1) ───────────────────────────────────


# La commande attendue pour une scène SANS audio, écrite EN DUR : c'est l'oracle
# du court-circuit, et il doit être indépendant du code qu'il juge — comparer
# `_command` à `_command` ne prouverait rien. `-an` y figure, et c'est le point :
# une scène muette sort exactement comme avant que l'audio existe. Les valeurs
# viennent de `_scene()` : 541×961, 30.0 i/s, ffv1 en sortie yuv420p.
SILENT_COMMAND = [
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


def test_command_short_circuit() -> None:
    """`_command` rend EXACTEMENT la liste d'avant, `-an` compris, sans audio.

    C'est le contrôle le plus fort du lot : il échoue en millisecondes, sans
    ffmpeg ni fichier, avec un message qui nomme l'élément qui a bougé. Une liste
    « équivalente » ne suffit pas — la discipline du projet n'est pas « le
    résultat se ressemble », c'est « le chemin est le même ». La liste attendue
    est écrite EN DUR : la comparer à `_command` reviendrait à demander au
    suspect de témoigner.
    """
    actual = _command(_scene(), "x.mkv", "ffv1", "yuv420p")
    # Élément par élément, plutôt qu'une égalité de listes : le message doit dire
    # LEQUEL a changé, pas seulement que « ça a changé ».
    assert len(actual) == len(SILENT_COMMAND), (
        f"{len(actual)} arguments au lieu de {len(SILENT_COMMAND)} :\n"
        f"  obtenu  : {actual}\n  attendu : {SILENT_COMMAND}"
    )
    for i, (a, b) in enumerate(zip(SILENT_COMMAND, actual)):
        assert a == b, (
            f"argument {i} : {b!r} au lieu de {a!r} — le court-circuit "
            f"bit-exact de la scène sans audio a bougé"
        )
    print(f"  {len(actual)} arguments, identiques à la liste littérale (\"-an\" compris)")


def test_scene_empty_audio() -> None:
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


@needs_fonts
def test_audio_produces_track() -> None:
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
    out_path = encode(scene, OUT / "encoder_audio.mp4",
                    codec="libx264", pixel_format="yuv420p")
    probed = probe_audio(out_path)
    print(f"  encode(scène sonore) → piste {probed['codec']} {probed['sample_rate']} Hz "
          f"{probed['channels']} canaux, duration_ts={probed['duration_ts']}, "
          f"start_pts={probed['start_pts']}")
    assert probed["codec"] == "aac", f"la piste audio est en {probed['codec']}, pas en AAC"
    assert probed["duration_ts"] == round(scene.duration * 48000), (
        f"duration_ts={probed['duration_ts']} : la piste audio n'a pas la longueur du montage"
    )
    assert probed["start_pts"] == 0, (
        f"start_pts={probed['start_pts']} : l'audio ne démarre pas avec la vidéo"
    )


CHECKS = (
    test_round_trip_bit_exact,
    test_frame_count,
    test_frame_rate_and_duration,
    test_layer_bounds,
    test_opacity,
    test_constant_memory,
    test_ffmpeg_failure_raises,
    test_render_non_regression,
    test_command_short_circuit,
    test_scene_empty_audio,
    test_audio_produces_track,
    measure_time,
    demo,
)


if __name__ == "__main__":
    for check in CHECKS:
        print(check.__name__)
        check()
    print(f"OK — {len(CHECKS) - 2} contrôles, 2 mesures")
