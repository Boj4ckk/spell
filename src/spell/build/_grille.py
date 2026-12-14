"""La grille de rendu : les instants où une keyframe doit tomber.

Module privé de `build/`. Un effet cuit ou une animation de titre émet UNE
keyframe par frame rendue ; ce module est l'unique endroit qui dit lesquelles.
Le moteur échantillonne la frame `k` à `t = k / fps` et garde un calque actif
sur `start <= t < end` : on reprend ce prédicat à l'identique, sans quoi une
keyframe tomberait entre deux instants de rendu et l'interpolateur se remettrait
à travailler (parité exacte perdue).
"""

import math


def grille(start: float, end: float, fps: float) -> list[tuple[int, float]]:
    """Les `(k, temps_relatif)` des frames où un calque `[start, end)` est actif.

    `start` et `end` sont en SECONDES de scène, `fps` en images par seconde.
    `temps_relatif` est la valeur à écrire dans `Keyframe.time` (secondes,
    relatif au `start` du calque).

    On écrit `k / fps - start` et NON `(k - k0) / fps` : les deux valent le même
    réel, mais seule la première reproduit au bit l'horloge locale du moteur
    (`t - layer.start`). Une avance de 1e-15 suffirait à faire interpoler entre
    deux keyframes.
    """
    if fps <= 0:
        raise ValueError(f"fps doit être > 0 (images par seconde), reçu {fps!r}")
    if end <= start:
        raise ValueError(f"end ({end}) doit dépasser start ({start}), en secondes")
    k0 = max(0, math.floor(start * fps) - 1)
    k1 = math.floor(end * fps) + 1
    return [(k, k / fps - start) for k in range(k0, k1 + 1) if start <= k / fps < end]
