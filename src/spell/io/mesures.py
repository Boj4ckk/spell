"""Audio readers: position, pitch, derivative, attacks.

Three questions a silent offset does not betray to the ear but counting settles:
where the signal starts and ends (in samples), its dominant pitch, and where the
discontinuities and transients are. Knows neither `Scene` nor ffmpeg: reads a
wav and returns numbers.
"""

import json
import subprocess
import wave

import numpy as np


def _canal(path):
    """Return the left channel as float64, the sample rate and the channel count.

    Generic in sample rate, unlike `mire.charge` which pins 48 kHz: these readers
    also measure files from elsewhere.
    """
    with wave.open(str(path), "rb") as w:
        ch, n, sr = w.getnchannels(), w.getnframes(), w.getframerate()
        v = np.frombuffer(
            w.readframes(n), dtype="<i2"
        ).reshape(-1, ch)[:, 0].astype(np.float64)
    return v, sr, ch


def positions(path, seuil=0.05) -> dict:
    """Return the first and last NOTABLE sample (in samples) plus `sr`, `ch`, `n`, `pic`.

    Args:
        seuil: fraction of the PEAK, not of full scale (a -20 dBFS edit has no
            sample near the 16-bit maximum and would read as silence).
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
    """Return the dominant pitch in Hz (FFT + parabolic interpolation).

    The window is taken at the MIDDLE of the file: attacks are not pitch. Returns
    `nan` if the segment is under 512 samples (a zero would pose as a pitch).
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
    """Return the largest first derivative, its sample, the median and their ratio.

    The oracle for CLICKS: a splice joins pieces whose phases need not match, giving
    a step, i.e. an outlier derivative at THAT sample (not an outlier amplitude,
    which a peak threshold would miss). The ratio to the MEDIAN locates the splice:
    a clean one stays at 1.5x, one offset by a quarter period reaches 11.5x. `1e-9`
    floors the denominator: a constant signal has a zero median derivative, and an
    infinite ratio would fail every comparison (`nan` satisfies no inequality).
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
    """Return attack positions in samples: RISING crossings of `seuil` (fraction of the peak) on the absolute envelope.

    The transient oracle: time stretching (WSOLA, `atempo`) swallows or doubles some.
    """
    v, _, _ = _canal(path)
    e = np.abs(v)
    au = e > seuil * e.max()
    b = np.flatnonzero(np.diff(au.astype(np.int8)) == 1) + 1
    return [int(x) for x in b]


def sonde(path, flux: str = "a:0") -> dict:
    """Return what the CONTAINER announces for an audio stream, not what a wav would say.

    ffprobe gives no `nb_samples` for AAC: the exact count is `duration_ts x
    time_base`. In an mp4 with time base 1/48000, `duration_ts` is EXACTLY the
    sample count, which is what a check must compare (not float `duration`). Reads
    the final container because a wav has no start timestamp: a stream desynced by
    378 ms would pass; `start_pts` there says whether `asetpts` worked.

    Raises:
        ValueError: no such stream `flux`.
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
