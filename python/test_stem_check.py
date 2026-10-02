#!/usr/bin/env python3
"""
Unit tests for MDX stem recovery and source-relative sanity checks.

No model load. The first test reconstructs the library's `source = demix(mix) * peak`
plus `secondary = mix - primary` on a synthetic mix, then asserts our correction
recovers the two sources. The second test is the gate that would have caught
st2's mix-like background.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from separate import classify_outputs  # noqa: E402
from stem_check import (  # noqa: E402
    MAX_BG_SPEECH_VS_ADJACENT_DB,
    MAX_BG_VS_MIX_SNR_DB,
    analyze,
    corr,
    duck_center_during_speech,
    instrumental_from_mix,
    mdx_normalize_scale,
    snr_db,
    vocals_from_primary,
)

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'pass' if condition else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not condition:
        failures.append(name)


def test_mdx_peak_bug_recovery() -> None:
    print("\nmdx *peak recovery")
    rng = np.random.default_rng(0)
    n = 8000
    # Quiet mix, peak well below the 0.9 normalize threshold, like the st2 clip.
    vocals = 0.15 * rng.standard_normal((n, 2)).astype(np.float32)
    music = 0.08 * rng.standard_normal((n, 2)).astype(np.float32)
    mix = vocals + music
    peak = float(np.max(np.abs(mix)))
    # Scale to a film-like peak so *peak leaves most of the mix in secondary.
    target_peak = 0.28
    mix *= target_peak / peak
    vocals *= target_peak / peak
    music *= target_peak / peak
    peak = float(np.max(np.abs(mix)))
    check("mix peaks below 0.9", peak < 0.9, f"peak={peak:.4f}")

    # What mdx_separator.separate writes when normalize() is a no-op.
    primary = vocals * peak
    secondary = mix - primary

    bg_vs_mix = snr_db(mix, secondary)
    check(
        "library secondary is almost the mix",
        bg_vs_mix > MAX_BG_VS_MIX_SNR_DB,
        f"{bg_vs_mix:.1f} dB SNR",
    )

    got_v = vocals_from_primary(primary, peak, max_peak=1.0, min_peak=0.0)
    got_b = instrumental_from_mix(mix, got_v, compensate=1.0)
    check("recovered vocals", snr_db(vocals, got_v) > 80, f"{snr_db(vocals, got_v):.1f} dB")
    check("recovered music", snr_db(music, got_b) > 80, f"{snr_db(music, got_b):.1f} dB")
    check("reconstructs the mix", snr_db(mix, got_v + got_b) > 80,
          f"{snr_db(mix, got_v + got_b):.1f} dB")


def test_normalize_scale_loud_mix() -> None:
    print("\nnormalize scale")
    check("quiet mix is unchanged", mdx_normalize_scale(0.28, 0.9, 0.0) == 1.0)
    check("loud mix is scaled to 0.9", abs(mdx_normalize_scale(1.0, 0.9, 0.0) - 0.9) < 1e-9)
    # primary = vocals * scale * peak; invert that.
    vocals = np.ones((100, 2), dtype=np.float32) * 0.5
    peak = 1.0
    scale = mdx_normalize_scale(peak, 0.9, 0.0)
    primary = vocals * scale * peak
    got = vocals_from_primary(primary, peak, 0.9, 0.0)
    check("undo *peak after a 0.9 normalize", snr_db(vocals, got) > 80)


def test_gate_catches_mix_like_background() -> None:
    print("\nsanity gate")
    rng = np.random.default_rng(1)
    n = 44100
    sr = 44100
    vocals = np.zeros((n, 2), dtype=np.float32)
    vocals[sr // 4 : sr // 2] = 0.4 * rng.standard_normal((sr // 4, 2)).astype(np.float32)
    music = 0.04 * rng.standard_normal((n, 2)).astype(np.float32)
    mix = vocals + music
    peak = float(np.max(np.abs(mix)))
    mix *= 0.28 / peak
    vocals *= 0.28 / peak
    music *= 0.28 / peak
    peak = float(np.max(np.abs(mix)))
    broken_d = vocals * peak
    broken_b = mix - broken_d
    segments = [{"start": 0.25, "end": 0.5}]

    broken = analyze(mix, broken_d, broken_b, sr, segments)
    check("broken pair fails", not broken["ok"])
    check("flags background == mix", broken["background_equals_mix"])

    good_d = vocals
    good_b = music
    good = analyze(mix, good_d, good_b, sr, segments)
    check("correct pair passes", good["ok"])
    check(
        "background preserved vs adjacent",
        abs(good["mfx_speech_vs_adjacent_db"]) <= MAX_BG_SPEECH_VS_ADJACENT_DB,
        f"{good['mfx_speech_vs_adjacent_db']:+.1f} dB",
    )
    check("speech_ok is the preserve gate", good["speech_ok"])
    check("reconstructs (informational)", good["recon_ok"], f"{good['recon_snr_db']:.1f} dB")


def test_dialogue_heavy_preserve_not_12db() -> None:
    print("\ndialogue-heavy mix: 12 dB atten is unreachable, preserve is the gate")
    rng = np.random.default_rng(3)
    sr = 44100
    n = sr * 2
    # Most of the clip is speech, bed is continuous: like st2. Perfect removal
    # cannot produce 12 dB vs the mix; the adjacent-window check still passes.
    bed = 0.04 * rng.standard_normal((n, 2)).astype(np.float32)
    speech = np.zeros((n, 2), dtype=np.float32)
    speech[int(0.2 * sr) : int(1.8 * sr)] = 0.05 * rng.standard_normal((int(1.6 * sr), 2)).astype(
        np.float32
    )
    mix = bed + speech
    segments = [{"start": 0.2, "end": 1.8}]
    stats = analyze(mix, speech, bed, sr, segments)
    check("pair passes", stats["ok"],
          f"ok={stats['ok']} swapped={stats['likely_swapped']} mixlike={stats['background_equals_mix']}")
    check("speech atten well under 12 dB", stats["speech_atten_db"] < 12.0,
          f"{stats['speech_atten_db']:.1f} dB")
    check(
        "adjacent preserve within 3 dB",
        abs(stats["mfx_speech_vs_adjacent_db"]) <= MAX_BG_SPEECH_VS_ADJACENT_DB,
        f"{stats['mfx_speech_vs_adjacent_db']:+.1f} dB",
    )


def test_swapped_pair_is_flagged() -> None:
    print("\nswap detection")
    rng = np.random.default_rng(4)
    sr = 8000
    n = sr * 4
    vocals = np.zeros((n, 2), dtype=np.float32)
    vocals[sr : 2 * sr] = 0.08 * rng.standard_normal((sr, 2)).astype(np.float32)
    music = 0.04 * rng.standard_normal((n, 2)).astype(np.float32)
    mix = vocals + music
    segments = [{"start": 1.0, "end": 2.0}]
    stats = analyze(mix, music, vocals, sr, segments)
    check("swapped background is not mix-like", not stats["background_equals_mix"],
          f"{stats['background_vs_mix_snr_db']:.1f} dB")
    check("swapped pair flagged", stats["likely_swapped"],
          f"rise dia {stats['dialogue_rise_db']:+.1f} bg {stats['background_rise_db']:+.1f}")
    check("swapped pair fails", not stats["ok"])
    good = analyze(mix, vocals, music, sr, segments)
    check("unswapped pair not flagged", not good["likely_swapped"])


def test_long_film_not_swapped_by_whole_file_corr() -> None:
    print("\nlong film: mostly non-speech, background tracks the mix there")
    rng = np.random.default_rng(5)
    sr = 8000
    seconds = 40
    n = sr * seconds
    # 1 s of speech every 4 s (25% of runtime), dialogue stem carries some
    # bleed outside speech, background is a steady bed.
    segments = [{"start": float(t), "end": float(t + 1)} for t in range(0, seconds, 4)]
    is_speech = np.zeros(n, dtype=bool)
    for seg in segments:
        is_speech[int(seg["start"] * sr) : int(seg["end"] * sr)] = True
    level = np.where(is_speech, 0.055, 0.03).astype(np.float32)[:, None]
    dia = level * rng.standard_normal((n, 2)).astype(np.float32)
    bg = 0.06 * rng.standard_normal((n, 2)).astype(np.float32)
    mix = dia + bg
    whole_gap = corr(bg, mix) - corr(dia, mix)
    check("whole-file corr would have flagged a swap", whole_gap > 0.15, f"gap {whole_gap:+.3f}")
    stats = analyze(mix, dia, bg, sr, segments)
    check("dialogue rises in speech", stats["dialogue_tracks_speech"],
          f"{stats['dialogue_rise_db']:+.1f} dB vs bg {stats['background_rise_db']:+.1f} dB")
    check("not flagged as swapped", not stats["likely_swapped"])
    check("pair passes", stats["ok"],
          f"mixlike={stats['background_equals_mix']} speech_ok={stats['speech_ok']}")


def test_center_duck_folds_into_dialogue() -> None:
    print("\nASR centre duck")
    rng = np.random.default_rng(2)
    sr = 44100
    n = sr
    # Centre-panned speech plus uncorrelated sides and some leftover centre
    # speech in the "instrumental" residual. Adjacent non-speech is quieter,
    # so the preserve gate fails until we duck.
    speech = np.zeros((n, 1), dtype=np.float32)
    speech[sr // 4 : sr // 2, 0] = 0.25 * rng.standard_normal(sr // 4).astype(np.float32)
    vocals = np.repeat(speech, 2, axis=1)
    sides = 0.04 * rng.standard_normal((n, 2)).astype(np.float32)
    leftover = np.zeros((n, 1), dtype=np.float32)
    leftover[sr // 4 : sr // 2, 0] = 0.12 * rng.standard_normal(sr // 4).astype(np.float32)
    music = sides + np.repeat(leftover, 2, axis=1)
    mix = vocals + music
    segments = [{"start": 0.25, "end": 0.5}]

    before = analyze(mix, vocals, music, sr, segments)
    check("leftover speech misses preserve", not before["speech_ok"],
          f"{before['mfx_speech_vs_adjacent_db']:+.1f} dB")
    check("but it is not the mix", not before["background_equals_mix"])

    dia, bg, gain = duck_center_during_speech(mix, vocals, music, sr, segments)
    check("applied a mid duck", gain < 0.999, f"g={gain:.3f}")
    after = analyze(mix, dia, bg, sr, segments)
    check("preserve within 3 dB after duck", after["speech_ok"],
          f"{after['mfx_speech_vs_adjacent_db']:+.1f} dB")
    check("still reconstructs the mix", after["recon_ok"], f"{after['recon_snr_db']:.1f} dB")
    check("pair still passes the mix-like gate", after["ok"])


def test_classify_does_not_treat_no_vocals_as_vocals() -> None:
    print("\nfilename mapping")
    work = Path(".")
    vocals, bg = classify_outputs(
        ["clip_(Vocals)_UVR-MDX-NET-Voc_FT.wav", "clip_(Instrumental)_UVR-MDX-NET-Voc_FT.wav"],
        work,
    )
    check("parenthesized Vocals", vocals.name.startswith("clip_(Vocals)"))
    check("parenthesized Instrumental", bg.name.startswith("clip_(Instrumental)"))
    vocals3, bg3 = classify_outputs(
        ["mix_(vocals)_vocals_mel_band_roformer.wav", "mix_(other)_vocals_mel_band_roformer.wav"],
        work,
    )
    check("parenthesized vocals beat model-name vocals", vocals3.name.startswith("mix_(vocals)"))
    check("parenthesized other is background", bg3.name.startswith("mix_(other)"))


def main() -> int:
    print("stem check tests")
    test_mdx_peak_bug_recovery()
    test_normalize_scale_loud_mix()
    test_gate_catches_mix_like_background()
    test_dialogue_heavy_preserve_not_12db()
    test_swapped_pair_is_flagged()
    test_long_film_not_swapped_by_whole_file_corr()
    test_center_duck_folds_into_dialogue()
    test_classify_does_not_treat_no_vocals_as_vocals()
    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
