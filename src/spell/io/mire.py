"""LA MIRE AUDIO — l'équivalent sonore de « la frame k encode k ».

Une frame à 30 i/s vaut EXACTEMENT 1600 échantillons à 48 kHz (48000/30, sans
reste) : les deux grilles coïncident, donc un repère audio se pose sur une
frontière de frame sans arrondi. C'est le fondement de tout le reste — si le
reste du quotient était non nul, un repère ne tomberait plus jamais sur une
frontière de frame, et l'oracle mesurerait l'arrondi au lieu du montage.

Le repère de la frame `k` est une rafale de 256 échantillons fenêtrée en Hann,
à la fréquence `F0 + k*PAS`, posée AU DÉBUT de la frame, suivie de silence. Deux
lectures indépendantes en sortent :
  - la POSITION de l'attaque -> le décalage du flux, en échantillons ;
  - la FRÉQUENCE de la rafale -> l'indice de frame, donc toute insertion,
    suppression ou duplication.

La rafale est COURTE dans un bloc silencieux, et non une sinusoïde continue sur
tout le bloc : le silence autour rend la position de l'attaque non ambiguë. Une
tonalité continue à cheval sur deux repères lit encore la fréquence majoritaire
et donnerait une tolérance de ±500 échantillons environ — elle mesurerait tout
sauf ce qu'on veut mesurer, le décalage.

L'écart constant de 33 à 40 échantillons que la lecture rend sur cette mire est
le franchissement du seuil de détection sur la montée de la fenêtre de Hann. Il
est CONSTANT par construction, donc on le soustrait ; c'est sa constance qui est
l'information, pas sa valeur.
"""

import wave

import numpy as np

SAMPLE_RATE = 48000
# 48000 // 30 = 1600, reste NUL : le fondement, dérivé au lieu d'être recopié
# pour qu'un changement de cadence le casse bruyamment plutôt qu'en silence.
BLOC = SAMPLE_RATE // 30
RAFALE = 256
F0 = 2000.0
PAS = 25.0


def fabrique(path, nb_frames, amp=0.7) -> int:
    """Écrit la mire de `nb_frames` repères dans `path` (wav 16 bits), et rend
    le nombre d'échantillons écrits.

    Les deux canaux sont IDENTIQUES : la mire ne teste pas la stéréo, et une
    différence entre canaux ferait lire un décalage là où il n'y a qu'un mixage.
    L'amplitude 0,7 laisse la marge nécessaire pour ne pas écrêter contre la
    quantification 16 bits, tout en restant très au-dessus du seuil de détection.
    """
    ech = []
    for k in range(nb_frames):
        f = F0 + k * PAS
        # Fenêtre de Hann sur la rafale : elle monte doucement depuis zéro, donc
        # la rafale ne clique pas elle-même — sans quoi l'oracle du raccord
        # confondrait la mire avec un défaut.
        ech.extend(
            amp * np.sin(2 * np.pi * f * i / SAMPLE_RATE)
            * (0.5 - 0.5 * np.cos(2 * np.pi * i / RAFALE))
            for i in range(RAFALE)
        )
        ech.extend([0.0] * (BLOC - RAFALE))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        donnees = np.round(np.asarray(ech) * 32767).astype("<i2")
        w.writeframes(np.repeat(donnees, 2).tobytes())
    return len(ech)


def charge(path) -> np.ndarray:
    """Le canal GAUCHE de `path` en float64, échelle des entiers 16 bits.

    Le canal gauche et non le mixage des deux : un repère décalé d'un seul canal
    ferait apparaître un demi-décalage dans une somme, alors que la lecture d'un
    seul canal dit exactement ce qui s'est passé.
    """
    with wave.open(str(path), "rb") as w:
        ch, n, sr = w.getnchannels(), w.getnframes(), w.getframerate()
        assert sr == SAMPLE_RATE, sr
        return np.frombuffer(
            w.readframes(n), dtype="<i2"
        ).reshape(-1, ch)[:, 0].astype(np.float64)


def reperes(v, seuil=0.15) -> list[tuple[int, int]]:
    """Les repères lus : [(position_échantillon, indice_frame)].

    Le regroupement écarte toute détection à moins de `RAFALE` de la précédente :
    la montée de la fenêtre de Hann peut franchir le seuil plusieurs fois sur des
    échantillons voisins, et sans ce tri une seule rafale compterait pour deux.
    """
    e = np.abs(v)
    au = e > seuil * e.max()
    bruts = (np.flatnonzero(np.diff(au.astype(np.int8)) == 1) + 1).tolist()
    gpe = []
    for p in bruts:
        if gpe and p - gpe[-1] < RAFALE:
            continue
        gpe.append(p)
    fen = np.hanning(RAFALE)
    out = []
    for p in gpe:
        seg = v[p : p + RAFALE]
        if len(seg) < RAFALE:
            # Une rafale tronquée par la fin du fichier n'est pas une rafale : la
            # lire donnerait une fréquence fausse, donc un indice faux.
            break
        sp = np.abs(np.fft.rfft(seg * fen))
        j = int(np.argmax(sp))
        a, b, c = (
            sp[j - 1] if j else 0.0,
            sp[j],
            sp[j + 1] if j + 1 < len(sp) else 0.0,
        )
        # Interpolation parabolique : sans elle, la fréquence tombe sur une
        # case FFT (48 kHz / 256 ≈ 187,5 Hz), soit sept frames d'indice à la
        # fois — inutilisable pour dire « quel repère ».
        den = a - 2 * b + c
        d = 0.5 * (a - c) / den if den else 0.0
        out.append((p, int(round(((j + d) * SAMPLE_RATE / RAFALE - F0) / PAS))))
    return out


def verdict(path) -> dict:
    """Le bilan chiffré de la mire lue — un dict, pas une phrase.

    Un contrôle doit pouvoir comparer des nombres, pas extraire le deuxième mot
    d'une chaîne : le prototype rendait une phrase lisible par un humain, ce
    qu'un test ne peut pas interroger. Les bornes de décalage sont donc des
    entiers, et les listes de manquants/doublons sont triées.

    Sans aucun repère, tout est rendu à un sentinelle numérique (-1 pour les
    indices et les décalages) plutôt que `None` : le contrôle doit comparer des
    entiers d'un type unique, et un `None` y ferait lever une `TypeError` au lieu
    d'un échec d'assertion lisible.
    """
    r = reperes(charge(path))
    if not r:
        return {
            "nb": 0,
            "premier_indice": -1,
            "dernier_indice": -1,
            "decalage_min": -1,
            "decalage_max": -1,
            "manquants": [],
            "doublons": [],
        }
    dec = [p - k * BLOC for p, k in r]
    ks = [k for _, k in r]
    manquants = sorted(set(range(ks[0], ks[-1] + 1)) - set(ks))
    doublons = sorted({k for k in ks if ks.count(k) > 1})
    return {
        "nb": len(r),
        "premier_indice": ks[0],
        "dernier_indice": ks[-1],
        "decalage_min": min(dec),
        "decalage_max": max(dec),
        "manquants": manquants,
        "doublons": doublons,
    }
