"""L'AUDIO d'un montage : des clips posés sur la ligne de temps, en échantillons."""

from dataclasses import dataclass


@dataclass
class AudioClip:
    """Un son posé sur la ligne de temps du montage, EN ÉCHANTILLONS.

    Les bornes sont des ENTIERS d'échantillons et non des secondes : une frame
    à 30 i/s vaut exactement 1600 échantillons à 48 kHz (48000/30, reste nul),
    donc la conversion depuis les frames est exacte et aucune borne n'a besoin
    d'être arrondie. Des secondes flottantes auraient réintroduit l'arrondi que
    cette exactitude offre gratuitement.

    `source_start_sample` est le décalage ENTRE LES DEUX HORLOGES, comme
    `VideoContent.source_start` pour l'image : le clip actif sur
    [start_sample, end_sample) lit la source à partir de `source_start_sample`.
    """
    path: str
    start_sample: int
    end_sample: int
    source_start_sample: int = 0
    gain: float = 1.0
