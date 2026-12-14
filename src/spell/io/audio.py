"""LE PLAN AUDIO — des clips traduits en arguments ffmpeg, sans connaître `Scene`.

Ce module est le pendant sonore de `mire.py` et `mesures.py` : il n'importe RIEN
du projet. Il reçoit des chemins, des entiers d'échantillons et des gains, et
rend une liste d'arguments ffmpeg — jamais une `Scene`. C'est la contrainte
d'architecture du choix (a) de §5.3 : le module est éprouvable sans skia, et
c'est l'ENCODEUR qui traduit `scene.audio` en `Clip`, parce qu'il orchestre déjà
les deux côtés.

TOUT EST EN ÉCHANTILLONS. Une frame à 30 i/s vaut exactement 1600 échantillons à
48 kHz (`48000 / 30`, reste nul), donc un instant de montage exprimé en frames se
traduit SANS arrondi. `atrim=start_sample=…:end_sample=…` prend des entiers, là
où la variante en secondes réintroduirait le flottant qu'on cherche à éviter :
deux coupes adjacentes calculées indépendamment pourraient arrondir du même côté
et perdre ou dupliquer un échantillon (§3.3).

TROIS FILTRES PAR CLIP, plus un `concat` dur quand il y en a plusieurs, et aucun
ne TRAITE le son :

  - `atrim`   découpe la fenêtre de source, en échantillons ;
  - `apad`    rembourre à la longueur EXACTE du segment, par `whole_len` — un
              entier d'échantillons, pas une durée flottante. Sans lui, une
              source dont l'audio est plus court que la vidéo laisserait un trou
              qui décalerait tout ce qui suit (§3.12) ;
  - `asetpts` cale les horodatages sur zéro POUR LE MUXEUR, et non pour
              `adelay`/`concat` qui n'en ont pas besoin (§3.4). L'omettre ne
              casse rien de visible : le flux audio démarre alors 378 ms après la
              vidéo dans le conteneur, et un contrôle écrit en wav ne le voit
              pas parce qu'un wav ne porte pas d'horodatage de départ.

La normalisation, le mixage, la vitesse et le timbre sont les étapes 3 à 6 : les
livrer ici serait livrer du non vérifié.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Union

Chemin = Union[str, Path]

SAMPLE_RATE = 48000
# Le format de l'intermédiaire audio : du PCM, JAMAIS de l'ADTS. Un ADTS n'a
# aucun champ pour porter l'amorce de l'encodeur AAC, donc le muxeur la joue
# comme du contenu et tout le son sort 1024 échantillons en retard (§3.1).
PCM = "pcm_s16le"


@dataclass(frozen=True)
class Clip:
    """Un son posé sur la ligne de temps du montage, EN ÉCHANTILLONS.

    `start_sample`/`end_sample` sont la fenêtre de MONTAGE — où le son se pose ;
    `source_start_sample` la fenêtre de SOURCE — où on le lit. Le clip lit donc
    `source_start_sample` pendant `end_sample - start_sample` échantillons : les
    deux horloges sont explicites, comme `VideoContent.source_start` pour
    l'image, parce qu'elles ne coïncident que par hasard.
    """

    path: str
    start_sample: int
    end_sample: int
    source_start_sample: int = 0
    gain: float = 1.0

    @property
    def duree(self) -> int:
        """La longueur du clip sur la ligne de temps, en échantillons."""
        return self.end_sample - self.start_sample


def est_audible(clip: Clip) -> bool:
    """Un clip inaudible n'est PAS de l'audio.

    Deux cas dégénérés : un gain nul, et une durée nulle ou négative. Une scène
    dont TOUS les clips sont dans ce cas n'est pas une scène sans audio — la
    liste n'est pas vide — mais son PLAN, lui, doit l'être (§5.2). Sans ce tri,
    on construirait une passe de muxage pour du silence et on perdrait le
    bit-exact de la scène muette pour rien.
    """
    return clip.gain != 0.0 and clip.end_sample > clip.start_sample


@dataclass(frozen=True)
class Plan:
    """Les clips AUDIBLES d'une scène, figés — ou rien.

    Un plan vide est l'équivalent d'une liste vide : l'appelant garde alors le
    court-circuit muet (`-an`, aucune passe). Le test est une longueur de tuple,
    pas une comparaison de flottants proche de zéro (la leçon de R3/R4 portée au
    modèle).
    """

    clips: tuple[Clip, ...]

    @property
    def est_vide(self) -> bool:
        return not self.clips


def planifie(clips: Iterable[Clip]) -> Plan:
    """Filtre les clips inaudibles et rend le plan. Une liste vide rend un plan vide."""
    return Plan(tuple(clip for clip in clips if est_audible(clip)))


def _filtres(clip: Clip) -> str:
    """La chaîne `atrim` + `apad` + `asetpts` d'un clip, en échantillons.

    `end_sample` de l'`atrim` vaut `source_start_sample + duree` : c'est la
    fenêtre lue dans la SOURCE, pas la fenêtre de montage. Les confondre ne lève
    pas — on lit simplement le mauvais morceau, d'autant plus faux que le
    segment est loin du début de la source.

    `apad=whole_len=…` fixe un MINIMUM de longueur en échantillons : si la source
    en fournit déjà assez, il ne fait rien ; sinon il complète par du silence
    EXACT. C'est la parade à §3.12, où l'audio d'une source réelle manque de
    928 ms et où l'ancien pipeline n'était sauvé que par le rembourrage implicite
    de `concat`, que personne n'avait écrit.
    """
    debut = clip.source_start_sample
    fin = debut + clip.duree
    return (
        f"atrim=start_sample={debut}:end_sample={fin},"
        f"apad=whole_len={clip.duree},"
        f"asetpts=PTS-STARTPTS"
    )


def commande(plan: Plan, sortie: Chemin) -> list[str]:
    """Les arguments ffmpeg qui écrivent la piste audio (PCM) dans `sortie`.

    Jamais `shell=True` : les arguments restent une liste, donc un chemin qui
    contient une espace n'est jamais réinterprété.

    Un plan vide n'a PAS de commande : l'appelant garde le court-circuit muet.

    UN CLIP et PLUSIEURS CLIPS prennent deux chemins distincts, et c'est voulu :
    un clip unique ne passe JAMAIS par `concat`, comme l'ancien rendu
    (`layout_builder`, « single-segment exports skip the concat filter »). C'est
    ce qui garantit que le cas qui marchait déjà reste identique à l'octet.
    """
    if plan.est_vide:
        raise ValueError("un plan vide n'a pas de commande : garder le muet")
    for clip in plan.clips:
        if clip.gain != 1.0:
            raise NotImplementedError(
                f"gain {clip.gain} : l'application du gain est l'étape 4"
            )
    base = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if len(plan.clips) == 1:
        clip = plan.clips[0]
        return [
            *base,
            "-i", str(clip.path),
            "-vn",  # une sortie PCM ne porte que de l'audio : on ne lit pas la vidéo
            "-af", _filtres(clip),
            "-c:a", PCM,
            str(sortie),
        ]
    return [
        *base,
        *(arg for clip in plan.clips for arg in ("-i", str(clip.path))),
        "-filter_complex", _graphe(plan),
        "-map", "[sortie]",
        "-c:a", PCM,
        str(sortie),
    ]


def _graphe(plan: Plan) -> str:
    """Le graphe de N clips : une chaîne par clip, puis `concat n=N v=0 a=1`.

    Le raccord est DUR, comme celui de l'ancien rendu : ni fondu, ni `afade`, ni
    recouvrement. Les bornes sont des entiers d'échantillons et le parseur
    garantit `fin(k) == début(k+1)` : le montage est déjà jointif, donc ni
    `adelay`, ni `amix`, ni arrondi n'ont lieu d'être. Chaque branche est
    rembourrée à la longueur EXACTE de son segment (`apad`), si bien que le
    `concat` ne reçoit que des entrées de la longueur annoncée : une source trop
    courte laisserait sinon un trou qui décalerait tous les segments suivants.

    Chaque clip lit sa propre entrée `-i` (`[k:a]`) : l'audio d'un montage vient
    parfois de la même source à des fenêtres qui ne se suivent pas, et une
    entrée partagée obligerait à la scinder (`asplit`) pour rien.
    """
    n = len(plan.clips)
    chaines = [f"[{k}:a]{_filtres(clip)}[a{k}]" for k, clip in enumerate(plan.clips)]
    entrees = "".join(f"[a{k}]" for k in range(n))
    return ";".join([*chaines, f"{entrees}concat=n={n}:v=0:a=1[sortie]"])


def ecrit(plan: Plan, sortie: Chemin) -> Path:
    """Exécute `commande` et rend le chemin écrit — lève si ffmpeg échoue.

    La lecture de la sortie d'erreur est ce qui rend l'échec BRUYANT : une passe
    audio ratée en silence laisserait un wav tronqué que personne ne remarque.
    """
    args = commande(plan, sortie)
    fait = subprocess.run(args, capture_output=True, check=False)
    if fait.returncode:
        raise RuntimeError(
            f"{args[0]} a rendu {fait.returncode}\n"
            f"  commande : {' '.join(args)}\n"
            f"{fait.stderr.decode(errors='replace').strip()}"
        )
    return Path(sortie)
