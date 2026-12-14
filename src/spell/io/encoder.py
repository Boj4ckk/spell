"""L'encodage d'une scène — l'orchestrateur qui confie les frames à ffmpeg.

Le partage des rôles est strict : le compositeur produit des frames, ffmpeg
encode. Le sens de dépendance l'est aussi — ce module connaît le compositeur
(et l'audio), aucun des deux ne le connaît. L'invariant n'est pas confié à la
bonne volonté : `services/edition/encoder` est déclaré dans la section
`packages` d'`architecture/architecture.json` avec le compositeur et l'audio
pour voisins autorisés, donc l'inversion fait rougir la gate d'architecture.

Ce module n'est PAS le seul à parler à ffmpeg, contrairement à ce qu'il
annonçait : `compositor/decoder.py` tient déjà un processus ffmpeg ouvert par
source. C'est le seul à ENCODER, ce qui suffit au découpage — la preuve reste
que le compositeur ne connaît pas ce module, pas un monopole inexact.

Les contrôles de ce module restent, côté HiLite, dans le paquet `encoder` de son
arbre ; `spell` n'embarque pas ses instruments (autre phase).
"""

import contextlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Union

from spell.io import audio as plan_audio
from spell.render.compositor import frames
from spell.scene import Scene

Chemin = Union[str, Path]

# Le format du TUBE, et celui de la piste encodée : le MÊME, choisi pour qu'il
# n'y ait rien à convertir entre les deux.
#
# `skia.Image.tobytes()` rend les octets natifs de la surface, mesurés
# `kBGRA_8888` prémultipliés — et 20× moins cher qu'un détour par `toarray()`
# (0,54 ms contre 11,05 ms sur une frame 1080×1920), parce qu'il partage le
# tampon interne au lieu de le recopier et de permuter les canaux.
#
# `bgr0` déclare ces mêmes octets en annonçant le 4ᵉ comme du REMPLISSAGE, et
# désamorce les deux pièges d'un coup : l'ORDRE DES OCTETS, parce qu'on décrit
# le BGRA de Skia tel qu'il est au lieu de le dire `rgba` — l'inversion
# rouge/bleu est silencieuse sur des gris ; et l'ALPHA PRÉMULTIPLIÉ, parce
# qu'un octet de remplissage n'est plus un alpha et que plus personne ne peut
# le dé-multiplier de travers.
#
# ffv1 accepte `bgr0` NATIVEMENT — vérifié : `ffmpeg -h encoder=ffv1` le liste
# et n'offre aucun `gbrp` 8 bits. Rien ne passe donc par swscale : aucune
# conversion vers YUV, aucun sous-échantillonnage de chrominance. L'égalité au
# bit de l'aller-retour n'est pas une chance, elle est structurelle.
#
# ATTENTION : ceci est le format du TUBE, celui qu'on DÉCLARE à l'entrée du
# rawvideo — pas celui de la SORTIE. Confondre les deux était le défaut : un
# défaut de sortie `bgr0` est refusé par libx264, qui retombe alors en silence
# sur `yuv444p` — un encodage qui « marche » sans être celui qu'on a demandé.
# La sortie a donc son propre défaut, `yuv420p` (voir `encode`).
PIXEL_FORMAT = "bgr0"
BYTES_PER_PIXEL = 4

# Le débit de l'AAC est DÉCLARÉ. §0 le range parmi les « inconnues gratuites » :
# ne pas le fixer revient à hériter du défaut de l'encodeur, qui peut changer
# sans qu'une ligne du dépôt bouge. 192 kb/s est confortable pour de la stéréo
# 48 kHz, et c'est le seul endroit où l'AAC est encodé (jamais d'ADTS, §3.1).
DEBIT_AAC = "192k"


class EncoderError(RuntimeError):
    """Un échec d'ffmpeg, qui PORTE sa sortie d'erreur.

    Elle existe pour que l'échec soit bruyant : un encodeur qui échoue en
    silence laisse un fichier tronqué que personne ne remarque avant la
    livraison, et le diagnostic est précisément dans le stderr d'ffmpeg.
    """


def _echec(args: list[str], code: int, erreur: bytes) -> EncoderError:
    """L'exception d'un appel raté : la commande, puis la plainte d'ffmpeg."""
    return EncoderError(
        f"{args[0]} a rendu {code}\n"
        f"  commande : {' '.join(args)}\n"
        f"{erreur.decode(errors='replace').strip()}"
    )


def _capture(args: list[str]) -> bytes:
    """Lance l'outil et rend sa sortie standard — ou lève avec son stderr.

    Jamais de `shell=True` : les arguments restent une liste, donc un chemin
    qui contient une espace ou un point-virgule n'est jamais réinterprété.
    """
    done = subprocess.run(args, capture_output=True, check=False)
    if done.returncode:
        raise _echec(args, done.returncode, done.stderr)
    return done.stdout


def _command(
    scene: Scene, path: Chemin, codec: str, pixel_format: str
) -> list[str]:
    """La commande d'encodage, isolée pour être lisible dans un message d'erreur.

    La cadence et la taille sont DÉCLARÉES à l'entrée : du rawvideo n'a pas
    d'en-tête, donc ffmpeg ne peut les deviner, et s'y tromper décalerait
    silencieusement toute la séquence.
    """
    return [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", PIXEL_FORMAT,
        "-s", f"{scene.width}x{scene.height}",
        "-r", str(scene.fps),
        "-i", "-",
        "-an",  # l'audio est hors périmètre : vidéo muette
        "-c:v", codec,
        "-pix_fmt", pixel_format,
        str(path),
    ]


def _plan_audio(scene: Scene) -> plan_audio.Plan:
    """Traduit `scene.audio` en plan audio — un `Clip` de plan par `AudioClip`.

    L'indirection est honnête (§5.3) : c'est l'ENCODEUR qui orchestre les deux
    côtés, donc le paquet `audio` ne connaît pas `Scene`. Les clips inaudibles
    (gain nul, durée nulle) sont filtrés par `planifie`, si bien qu'une scène
    dont tous les clips sont inaudibles rend un plan VIDE — traité comme une
    scène sans audio, court-circuit muet compris (§5.2).
    """
    return plan_audio.planifie(
        plan_audio.Clip(
            path=c.path,
            start_sample=c.start_sample,
            end_sample=c.end_sample,
            source_start_sample=c.source_start_sample,
            gain=c.gain,
        )
        for c in scene.audio
    )


def _encode_video(
    scene: Scene, path: Chemin, codec: str, pixel_format: str
) -> Path:
    """Encode TOUTE la scène, muette, dans `path` — le chemin d'aujourd'hui.

    Les frames descendent une par une dans le tube et sont oubliées aussitôt :
    la séquence n'est jamais matérialisée, donc la mémoire de l'encodeur ne
    dépend pas de la durée du montage. Pas de séquence de PNG sur le disque non
    plus — compresser puis décompresser chaque frame coûterait des minutes par
    montage pour rien.
    """
    args = _command(scene, path, codec, pixel_format)
    # `-loglevel error` ne dit rien quand tout va bien : le tube d'erreur ne
    # peut donc pas se remplir pendant qu'on écrit les frames, et on peut le
    # lire après coup sans risque d'interblocage.
    with subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    ) as proc:
        try:
            for image in frames(scene):
                proc.stdin.write(image.tobytes())
        except BrokenPipeError:
            # ffmpeg est déjà mort. Ne pas relever ICI : son stderr nomme la
            # cause réelle, alors que la rupture du tube n'en est que le
            # symptôme — et c'est la cause qu'on veut dans l'exception.
            pass
        finally:
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()
        erreur = proc.stderr.read()
    if proc.returncode:
        raise _echec(args, proc.returncode, erreur)
    return Path(path)


def _commande_mux(video: Chemin, audio: Chemin, path: Chemin) -> list[str]:
    """Le muxage : la vidéo muette et sa piste audio réunies.

    `-c:v copy` ne décode ni ne réencode un seul paquet vidéo : c'est ce qui
    garantit que les OCTETS encodés de la piste vidéo sont identiques à ceux du
    rendu muet (§3.13, mesuré). La garantie porte sur le FLUX, pas sur la
    séquence ré-extraite — la durée du conteneur change avec l'audio, donc une
    ré-extraction en cadence constante duplique une frame AU DÉBUT (§3.11).

    L'audio est déjà du PCM ; il est encodé en AAC ici, UNE SEULE FOIS, à la
    fusion. C'est la leçon que Remotion a tirée de ses tranches Lambda
    (`audioConcatenation: 'encode-at-merge'`) et l'inverse du piège ADTS (§3.1).
    """
    return [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video),
        "-i", str(audio),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", DEBIT_AAC,
        str(path),
    ]


def encode(
    scene: Scene,
    path: Chemin,
    *,
    codec: str = "ffv1",
    pixel_format: str = "yuv420p",
) -> Path:
    """Encode toute la scène dans `path`, et rend le chemin.

    `pixel_format` est celui de la SORTIE, et son défaut est `yuv420p`, PAS le
    format du tube (`PIXEL_FORMAT`, `bgr0`). Les deux sont distincts : le tube
    est ce qu'on écrit à ffmpeg en entrée, la sortie est ce que le codec grave.
    `bgr0` convient au tube parce que ffv1 l'accepte nativement ; en sortie il
    est refusé par libx264, et ffmpeg retombe alors en silence sur `yuv444p`.
    Qui veut l'égalité au bit en sortie demande `bgr0` explicitement.

    DEUX CHEMINS, et un seul remuxage :

    1. `scene.audio` vide (ou rendu vide par le filtre des clips inaudibles) :
       on rend EXACTEMENT la commande d'aujourd'hui, `-an` compris, et AUCUNE
       passe de muxage. Le fichier que l'encodeur écrit EST le livrable — un
       remuxage « neutre » serait la faute que B6 a déjà évitée du côté `amix`.
    2. `scene.audio` non vide : la vidéo muette d'abord, la piste audio ensuite,
       le muxage en `-c:v copy` enfin. La vidéo est écrite une fois pour toutes,
       donc un échec audio n'oblige pas à recalculer les frames — qui coûtent
       douze fois l'audio (§3.13).
    """
    plan = _plan_audio(scene)
    if plan.est_vide:
        return _encode_video(scene, path, codec, pixel_format)
    return _encode_avec_audio(scene, path, codec, pixel_format, plan)


def _encode_avec_audio(
    scene: Scene,
    path: Chemin,
    codec: str,
    pixel_format: str,
    plan: plan_audio.Plan,
) -> Path:
    """Vidéo muette -> piste audio -> muxage `-c:v copy`, par fichiers de travail.

    Les intermédiaires vivent dans un dossier temporaire du système et sont
    supprimés en sortie : le disque ne garde que le livrable, et la scène muette
    n'écrit AUCUN intermédiaire (elle ne passe pas par ici).

    La vidéo de travail a la MÊME extension que le livrable : c'est le conteneur
    final qui décide quels codecs il accepte, et un `-c:v copy` vers `path` ne
    peut copier que ce que `path` sait porter.
    """
    path = Path(path)
    travail = Path(tempfile.mkdtemp(prefix="spell-audio-"))
    try:
        video = travail / f"video{path.suffix}"
        audio = travail / "audio.wav"
        _encode_video(scene, video, codec, pixel_format)
        plan_audio.ecrit(plan, audio)
        _capture(_commande_mux(video, audio, path))
    finally:
        shutil.rmtree(travail, ignore_errors=True)
    return path


def extract_frame(path: Chemin, scene: Scene, index: int) -> bytes:
    """Les octets `bgr0` de la frame `index`, RÉ-EXTRAITS du conteneur.

    Relire la vidéo au lieu de croire ce qu'on a écrit est tout l'intérêt du
    contrôle : c'est le seul chemin qui traverse réellement l'encodeur, le
    conteneur et le décodeur.

    `trim` plutôt que `select=eq(n\\,k)` : ses paramètres se séparent par un
    `:` et n'ont donc aucune virgule à échapper pour l'analyseur de filtres.

    La taille est vérifiée ici parce qu'un décodage court ne lève pas : ffmpeg
    rend simplement moins d'octets, et une comparaison sur un tampon tronqué
    passerait pour une réussite.
    """
    octets = _capture([
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(path),
        "-vf", f"trim=start_frame={index}:end_frame={index + 1}",
        "-frames:v", "1",
        "-f", "rawvideo",
        "-pix_fmt", PIXEL_FORMAT,
        "-",
    ])
    attendu = scene.width * scene.height * BYTES_PER_PIXEL
    if len(octets) != attendu:
        raise EncoderError(
            f"frame {index} : {len(octets)} octets ré-extraits, {attendu} attendus"
        )
    return octets


def probe(path: Chemin) -> dict:
    """Ce que le CONTENEUR annonce : frames comptées, cadence, durée, format.

    `-count_frames` décode pour compter au lieu de lire l'en-tête : un compte
    annoncé par les métadonnées ne prouve pas que les frames sont là, et c'est
    exactement ce qu'un encodage tronqué raconterait.

    La durée vient du conteneur et non du flux : un flux ffv1 en Matroska ne
    porte pas toujours sa propre durée, alors que le conteneur, lui, la connaît.
    """
    lu = json.loads(_capture([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames,r_frame_rate,pix_fmt,width,height:format=duration",
        "-of", "json",
        str(path),
    ]))
    flux = lu["streams"][0]
    num, den = (int(n) for n in flux["r_frame_rate"].split("/"))
    return {
        "frames": int(flux["nb_read_frames"]),
        "fps": num / den,
        "duration": float(lu["format"]["duration"]),
        "pix_fmt": flux["pix_fmt"],
        "width": int(flux["width"]),
        "height": int(flux["height"]),
    }
