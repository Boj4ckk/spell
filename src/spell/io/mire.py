"""Audio test pattern: the sound equivalent of "frame k encodes k".

A frame at 30 fps is EXACTLY 1600 samples at 48 kHz (48000/30, no remainder), so a
marker sits on a frame boundary without rounding; otherwise the oracle would
measure rounding, not the edit.

The marker of frame `k` is a 256-sample Hann-windowed burst at `F0 + k*PAS` at the
START of the frame, followed by silence. Burst POSITION gives the stream offset in
samples; burst FREQUENCY gives the frame index (hence any insertion, deletion or
duplication). The burst is SHORT in silence, not a continuous sine: a tone
straddling two markers reads the majority frequency and gives about +-500 samples
of tolerance, measuring everything but the offset.

The constant 33 to 40 sample gap read on this pattern is the detection threshold
crossing on the Hann rise. It is CONSTANT by construction: subtract it; its
constancy is the information, not its value.
"""

import wave

import numpy as np

SAMPLE_RATE = 48000
# 48000 // 30 = 1600, remainder ZERO: derived, not copied, so a change of rate breaks it loudly.
BLOC = SAMPLE_RATE // 30
RAFALE = 256
F0 = 2000.0
PAS = 25.0


def fabrique(path, nb_frames, amp=0.7) -> int:
    """Write the pattern of `nb_frames` markers to `path` (16-bit stereo wav); return the sample count.

    Args:
        amp: peak amplitude 0..1; 0.7 leaves headroom against 16-bit clipping and
            stays far above the detection threshold.

    Both channels are IDENTICAL: the pattern does not test stereo, and differing
    channels would read as an offset where there is only a mix.
    """
    ech = []
    for k in range(nb_frames):
        f = F0 + k * PAS
        # Hann window on the burst: it rises smoothly from zero, so the burst itself does not click
        # (the splice oracle would mistake it for a defect).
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
    """Return the LEFT channel of `path` as float64, 16-bit integer scale.

    Left only, not the mix: a marker shifted on one channel would show a half-offset
    in a sum. Asserts the file is 48 kHz.
    """
    with wave.open(str(path), "rb") as w:
        ch, n, sr = w.getnchannels(), w.getnframes(), w.getframerate()
        assert sr == SAMPLE_RATE, sr
        return np.frombuffer(
            w.readframes(n), dtype="<i2"
        ).reshape(-1, ch)[:, 0].astype(np.float64)


def reperes(v, seuil=0.15) -> list[tuple[int, int]]:
    """Return `[(sample_position, frame_index)]` of the markers read.

    Args:
        seuil: fraction of the peak. Detections within `RAFALE` of the previous one
            are dropped: the Hann rise can cross the threshold several times on
            neighbouring samples and one burst would count twice.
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
            # A burst truncated by the end of the file is not a burst: reading it gives a wrong frequency.
            break
        sp = np.abs(np.fft.rfft(seg * fen))
        j = int(np.argmax(sp))
        a, b, c = (
            sp[j - 1] if j else 0.0,
            sp[j],
            sp[j + 1] if j + 1 < len(sp) else 0.0,
        )
        # Parabolic interpolation: without it the frequency snaps to an FFT bin (48 kHz / 256 = 187.5 Hz),
        # seven frame indices at once, useless for telling which marker.
        den = a - 2 * b + c
        d = 0.5 * (a - c) / den if den else 0.0
        out.append((p, int(round(((j + d) * SAMPLE_RATE / RAFALE - F0) / PAS))))
    return out


def verdict(path) -> dict:
    """Return the numeric summary of the pattern read, as a dict.

    Keys: `nb`, `premier_indice`, `dernier_indice`, `decalage_min`, `decalage_max`
    (integer samples), `manquants`, `doublons` (sorted lists). With no marker, indices
    and offsets are -1, not `None`, so a check fails with a readable assertion rather
    than a `TypeError`.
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
