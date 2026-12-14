"""Les trois autres lecteurs de l'étape 0 — position, hauteur, dérivée, attaques.

Trois questions qu'un décalage silencieux ne trahit pas à l'oreille, mais que le
comptage tranche : où le signal commence et finit (en échantillons), quelle est
sa hauteur dominante, et où se trouvent les discontinuités et les transitoires.
Rien ici ne connaît `Scene` ni ffmpeg : on lit un wav et on rend des nombres.
"""

import json
import subprocess
import wave

import numpy as np


def _canal(path):
    """Le canal gauche en float64 et ses métadonnées — la lecture commune.

    Générique sur la cadence, contrairement à `mire.charge` qui l'ANCRE à
    48 kHz : ces lecteurs servent aussi à mesurer un fichier venu d'ailleurs,
    dont la cadence n'est pas la nôtre.
    """
    with wave.open(str(path), "rb") as w:
        ch, n, sr = w.getnchannels(), w.getnframes(), w.getframerate()
        v = np.frombuffer(
            w.readframes(n), dtype="<i2"
        ).reshape(-1, ch)[:, 0].astype(np.float64)
    return v, sr, ch


def positions(path, seuil=0.05) -> dict:
    """Le premier et le dernier échantillon NOTABLE, en échantillons.

    Le pic sert de référence, et non l'échelle pleine : un montage normalisé à
    -20 dBFS n'a aucun échantillon près du maximum 16 bits, et un seuil absolu le
    lirait entièrement comme du silence. Un seuil relatif au pic suit l'échelle
    du signal.
    """
    v, sr, ch = _canal(path)
    pic = int(np.abs(v).max()) or 1
    idx = np.flatnonzero(np.abs(v) > seuil * pic)
    return {
        "sr": sr,
        "ch": ch,
        "n": len(v),
        "pic": pic,
        "premier": int(idx[0]) if idx.size else None,
        "dernier": int(idx[-1]) if idx.size else None,
    }


def frequence(path) -> float:
    """La hauteur dominante, en Hz, par FFT et interpolation parabolique.

    La fenêtre est prise au MILIEU du fichier et non au début : l'attaque d'un
    son n'est pas sa hauteur, et le premier dixième d'un fichier y met des
    transitoires. Un segment trop court pour être fenêtré rend `nan` — un zéro
    mentirait en se faisant passer pour une hauteur.
    """
    v, sr, _ = _canal(path)
    m = len(v) // 2
    demi = min(m, sr // 4)
    seg = v[m - demi : m + demi]
    if len(seg) < 512:
        return float("nan")
    seg = seg * np.hanning(len(seg))
    sp = np.abs(np.fft.rfft(seg))
    k = int(np.argmax(sp))
    d = 0.0
    if 0 < k < len(sp) - 1:
        a, b, c = sp[k - 1], sp[k], sp[k + 1]
        den = a - 2 * b + c
        if den:
            d = 0.5 * (a - c) / den
    return float((k + d) * sr / len(seg))


def derivee(path) -> dict:
    """La plus grande dérivée première, sa position, et son rapport au médian.

    C'est l'oracle du CLIC. Un raccord met bout à bout deux morceaux dont les
    phases n'ont aucune raison de coïncider ; la discontinuité qui en résulte
    est une marche, donc une dérivée aberrante à CE sample — pas une amplitude
    aberrante, ce qui rendrait un seuil de crête aveugle. Le rapport au médian
    (et non au maximum) situe le raccord : un raccord propre reste à 1,5×, un
    raccord décalé d'un quart de période monte à 11,5×.

    `1e-9` au dénominateur plutôt que zéro : un signal constant a une dérivée
    médiane nulle, et un rapport infini y ferait échouer toute comparaison
    (`nan` ne satisfait aucune inégalité).
    """
    v, _, _ = _canal(path)
    d = np.abs(np.diff(v))
    k = int(np.argmax(d))
    med = float(np.median(d))
    return {
        "max": float(d[k]),
        "mediane": med,
        "rapport": float(d[k] / max(med, 1e-9)),
        "sample": k,
    }


def attaques(path, seuil=0.3) -> list[int]:
    """Les positions des ATTAQUES, en échantillons.

    Une attaque est un franchissement ASCENDANT du seuil sur l'enveloppe
    absolue. C'est l'oracle des transitoires : un étirement temporel (WSOLA,
    `atempo`) en avale ou en double, et le comptage le dit sans écouter.
    """
    v, _, _ = _canal(path)
    e = np.abs(v)
    au = e > seuil * e.max()
    b = np.flatnonzero(np.diff(au.astype(np.int8)) == 1) + 1
    return [int(x) for x in b]


def sonde(path, flux: str = "a:0") -> dict:
    """Ce que le CONTENEUR annonce d'une piste audio — pas ce qu'un wav dirait.

    `ffprobe` n'expose PAS `nb_samples` pour l'AAC : le compte exact est
    `duration_ts × time_base`. Pour un mp4 en base 1/48000, `duration_ts` vaut
    donc EXACTEMENT le nombre d'échantillons — et c'est lui qu'un contrôle doit
    comparer, pas `duration` en secondes flottantes, qui ramènerait l'arrondi que
    tout le reste du pipeline évite.

    La lecture porte sur le CONTENEUR, jamais sur un wav intermédiaire : un wav
    ne porte pas d'horodatage de départ, donc un flux désynchronisé de 378 ms y
    passerait au vert (§3.4). C'est `start_pts` sur le conteneur final qui dit
    si l'`asetpts` a fait son travail.
    """
    lu = json.loads(subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", flux,
            "-show_entries",
            "stream=codec_name,sample_rate,channels,duration_ts,time_base,"
            "start_pts,start_time,duration",
            "-of", "json", str(path),
        ],
        capture_output=True, check=True, text=True,
    ).stdout)
    if not lu["streams"]:
        raise ValueError(f"{path} : aucune piste {flux}")
    s = lu["streams"][0]
    num, den = (int(x) for x in s["time_base"].split("/"))
    dts = int(s.get("duration_ts") or 0)
    sr = int(s.get("sample_rate") or 0)
    return {
        "codec": s["codec_name"],
        "sample_rate": sr,
        "channels": int(s.get("channels") or 0),
        "duration_ts": dts,
        "time_base": s["time_base"],
        "duree_sample": round(dts * num / den * sr) if sr else 0,
        "start_pts": int(s["start_pts"]) if s.get("start_pts") is not None else None,
        "start_time": float(s["start_time"]) if s.get("start_time") is not None else None,
    }
