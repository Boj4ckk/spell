"""Audio mix checks: gain, placement, overlap and speed, measured on the PCM samples.

    uv run pytest tests/oracles/test_audio_mix.py -s

Every check decodes the written track to s16 stereo 48 kHz and compares SAMPLES, never a
command string. The reference chain is written by hand (`_reference`) and rendered by
ffmpeg itself, so spell is compared against the filters it claims to reproduce.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from spell.io import audio as A
from spell.io import audio_pattern as AP
from spell.io.encoder import _audio_plan
from spell.scene import AudioClip, Scene

SR = A.SAMPLE_RATE
_WORK = Path(tempfile.mkdtemp(prefix="audio_mix_"))
_SOURCE = _WORK / "source.wav"
AP.make(str(_SOURCE), nb_frames=90, amp=0.7)  # 3 s


def _pcm(path: Path) -> np.ndarray:
    """Decode `path` to an (n, 2) int16 array, 48 kHz."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "2",
         "-ar", str(SR), "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype="<i2").reshape(-1, 2)


def _render(clips: list, name: str, total: int = 0) -> np.ndarray:
    plan = A.build_plan(clips)
    plan = A.Plan(plan.clips, total_samples=total)
    out = _WORK / f"{name}.wav"
    A.write_audio(plan, out)
    return _pcm(out)


def _clip(start: int = 0, end: int = SR, source: int = 0, gain: float = 1.0,
          speed: float = 1.0) -> A.Clip:
    return A.Clip(path=str(_SOURCE), start_sample=start, end_sample=end,
                  source_start_sample=source, gain=gain, speed=speed)


def _reference(filters: list[str], name: str) -> np.ndarray:
    """Render hand-written filter chains (one per input) through the reference mix."""
    out = _WORK / f"ref_{name}.wav"
    chains = [f"[{k}:a]{f}[a{k}]" for k, f in enumerate(filters)]
    n = len(filters)
    labels = "".join(f"[a{k}]" for k in range(n))
    graph = ";".join([*chains, f"{labels}amix=inputs={n}:duration=longest:normalize=0[out]"])
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error",
         *(a for _ in filters for a in ("-i", str(_SOURCE))),
         "-filter_complex", graph, "-map", "[out]", "-c:a", "pcm_s16le", str(out)],
        check=True,
    )
    return _pcm(out)


_FMT = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"  # reference order: last


def test_gain_is_proportional() -> None:
    """Half the gain gives half of every sample, to within one 16-bit rounding."""
    full = _render([_clip()], "gain_full").astype(np.float64)
    half = _render([_clip(gain=0.5)], "gain_half").astype(np.float64)
    gap = float(np.abs(full * 0.5 - half).max())
    print(f"  max |s*0.5 - s_half| = {gap} on {len(full)} samples, peak {full.max():.0f}")
    assert len(full) == len(half) == SR
    assert full.max() > 10000, "the source is silent: the check would pass for nothing"
    assert gap <= 1.0, f"the gain is not proportional: gap {gap}"


def test_zero_gain_is_dropped() -> None:
    """Zero gain removes the clip from the plan: no silence is mixed."""
    plan = A.build_plan([_clip(gain=0.0)])
    print(f"  plan.clips = {plan.clips!r}")
    assert plan.is_empty


def test_missing_file_is_skipped() -> None:
    """A clip whose file is absent is dropped; the others still render."""
    ghost = A.Clip(path=str(_WORK / "absent.wav"), start_sample=0, end_sample=SR)
    plan = A.build_plan([ghost, _clip()])
    print(f"  {len(plan.clips)} clip(s) kept out of 2")
    assert len(plan.clips) == 1 and plan.clips[0].path == str(_SOURCE)
    assert A.build_plan([ghost]).is_empty


def test_placement_is_exact_to_the_sample() -> None:
    """A 1 s clip at sample 1600 of a 2 s scene: silence, then the source, exactly."""
    src = _render([_clip()], "place_src")
    out = _render([_clip(start=1600, end=1600 + SR)], "place", total=2 * SR)
    first = int(np.flatnonzero(out.any(axis=1))[0])
    src_first = int(np.flatnonzero(src.any(axis=1))[0])
    leading_zeros = int(np.count_nonzero(~out[:1600].any(axis=1)))
    print(f"  length={len(out)} leading_zeros={leading_zeros} first_nonzero={first} "
          f"(source's own first nonzero: {src_first})")
    assert len(out) == 2 * SR
    assert leading_zeros == 1600
    assert first == 1600 + src_first
    assert np.array_equal(out[1600:1600 + SR], src)


def test_overlapping_sounds_add_without_normalization() -> None:
    """Two identical clips at half gain sum to the clip at full gain."""
    full = _render([_clip()], "sum_full").astype(np.int64)
    both = _render([_clip(gain=0.5), _clip(gain=0.5)], "sum_two").astype(np.int64)
    gap = int(np.abs(full - both).max())
    print(f"  max |full - (half + half)| = {gap}, peak full {full.max()}, peak mix {both.max()}")
    assert full.max() > 10000
    assert gap <= 1, f"amix normalized the inputs: gap {gap}"


def test_parity_gain_only() -> None:
    mine = _render([_clip(gain=0.5)], "par_gain")
    ref = _reference([f"atrim=start_sample=0:end_sample={SR},asetpts=PTS-STARTPTS,"
                      f"volume=0.5,{_FMT}"], "gain")
    print(f"  {np.count_nonzero(mine != ref)} differing values")
    assert np.array_equal(mine, ref)


def test_parity_offset_only() -> None:
    mine = _render([_clip(start=1600, end=1600 + SR, source=24000)], "par_off")
    ref = _reference([f"atrim=start_sample=24000:end_sample={24000 + SR},"
                      f"asetpts=PTS-STARTPTS,adelay=1600S:all=1,{_FMT}"], "off")
    print(f"  {np.count_nonzero(mine != ref)} differing values")
    assert np.array_equal(mine, ref)


def test_parity_overlap() -> None:
    mine = _render([_clip(gain=0.8), _clip(start=8000, end=8000 + SR, source=SR, gain=0.6)],
                   "par_ovl")
    ref = _reference(
        [f"atrim=start_sample=0:end_sample={SR},asetpts=PTS-STARTPTS,volume=0.8,{_FMT}",
         f"atrim=start_sample={SR}:end_sample={2 * SR},asetpts=PTS-STARTPTS,"
         f"adelay=8000S:all=1,volume=0.6,{_FMT}"], "ovl")
    print(f"  {np.count_nonzero(mine != ref)} differing values")
    assert np.array_equal(mine, ref)


def test_speed_matches_reference() -> None:
    """Speed 1.5: the window is `duration * 1.5` of source, recompressed to `duration`.

    `atempo` is floating point, so the gap to the hand-written chain is REPORTED, and only
    the length and a loose bound are asserted.
    """
    mine = _render([_clip(speed=1.5)], "speed").astype(np.float64)
    ref = _reference([f"atrim=start_sample=0:end_sample={round(SR * 1.5)},"
                      f"asetpts=PTS-STARTPTS,atempo=1.5,{_FMT}"], "speed").astype(np.float64)
    n = min(len(mine), len(ref))
    diff = mine[:n] - ref[:n]
    rms = float(np.sqrt((diff ** 2).mean()))
    over = int(np.count_nonzero(np.abs(diff) > 2))
    print(f"  len spell={len(mine)} ref={len(ref)}  rms={rms:.4f}  >2 LSB: {over}")
    assert len(mine) == SR, "the clip must keep its timeline length exactly"
    assert rms < 50, f"speed output does not resemble the reference: rms {rms}"


def test_speed_outside_atempo_range_is_chained() -> None:
    """Speed 4 splits into two factors; speed 0.25 too; each stays within 0.5..2.0."""
    for speed in (4.0, 0.25, 3.0, 0.3):
        factors = A._tempo_factors(speed)
        product = float(np.prod(factors))
        print(f"  speed {speed}: {factors}")
        assert all(0.5 <= f <= 2.0 for f in factors)
        assert abs(product - speed) < 1e-9
    out = _render([_clip(speed=4.0)], "speed4")
    assert len(out) == SR


def test_mono_source_at_another_rate_is_mixed() -> None:
    """A mono 44.1 kHz file mixed with the stereo master must be heard, not dropped.

    `amix` needs identical inputs; `aformat` conforms each one first. Without it some
    ffmpeg builds mix this to silence, others ignore the odd stream.
    """
    mono = _WORK / "mono.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", "sine=frequency=440:sample_rate=44100:duration=1", "-ac", "1", str(mono)],
        check=True,
    )
    plan = A.build_plan([
        _clip(gain=0.0001),
        A.Clip(path=str(mono), start_sample=0, end_sample=SR),
    ])
    out = _WORK / "mono_mix.wav"
    A.write_audio(plan, out)
    pcm = _pcm(out)
    peak = int(np.abs(pcm).max())
    print(f"  {len(pcm)} samples, peak {peak}")
    assert len(pcm) == SR
    assert peak > 1000, f"the mono sound is not audible in the mix: peak {peak}"


def test_sound_longer_than_the_scene_is_clamped() -> None:
    """The encoder cuts a sound at the scene end: the plan never outlasts the edit."""
    scene = Scene(width=64, height=64, fps=30.0, duration=1.0, layers=[])
    scene.audio = [AudioClip(path=str(_SOURCE), start_sample=0, end_sample=3 * SR)]
    plan = _audio_plan(scene)
    print(f"  end_sample={plan.clips[0].end_sample}, total_samples={plan.total_samples}")
    assert plan.clips[0].end_sample == SR
    assert plan.total_samples == SR
