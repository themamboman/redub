#!/usr/bin/env python3
"""
Compare dialogue.wav / background.wav against the source mix.

Used as a diagnostic, as a post-separation gate, and (with synthetic signals)
as a unit test of the MDX *peak scale correction. Does not call the separator.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# Informational only: how far the background sits below the mix in speech.
# Dialogue-heavy mixes cap near 6 dB even with perfect removal, so this is
# not a pass/fail threshold.
MIN_SPEECH_ATTEN_DB = 12.0
# dialogue + background should reconstruct the mix. Informational: recover_stems
# makes this trivially perfect, so it is not part of the stage gate.
MIN_RECON_SNR_DB = 20.0
# If background matches the mix this closely, vocals were not subtracted.
MAX_BG_VS_MIX_SNR_DB = 6.0
# Background RMS in speech vs the non-speech immediately beside it. Dialogue
# gone, score/SFX kept: the two windows should match within this band.
MAX_BG_SPEECH_VS_ADJACENT_DB = 3.0
ADJACENT_SECONDS = 1.0
# Primary swap signal: a real dialogue stem is louder in speech windows than
# outside them, and rises more than the background does. Whole-file correlation
# is useless on long films, where most of the runtime is non-speech and the
# background naturally tracks the mix there.
MIN_DIALOGUE_RISE_DB = 3.0
# Fallback swap signal, scored inside speech windows only.
SWAP_CORR_MARGIN = 0.15


def rms(block: np.ndarray) -> float:
    if block.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(block.astype(np.float64) ** 2)))


def db(num: float, den: float) -> float:
    if num <= 0 and den <= 0:
        return 0.0
    if den <= 0:
        return float("inf")
    if num <= 0:
        return float("-inf")
    return 20.0 * float(np.log10(num / den))


def snr_db(reference: np.ndarray, other: np.ndarray) -> float:
    n = min(len(reference), len(other))
    a = reference[:n].astype(np.float64)
    b = other[:n].astype(np.float64)
    return db(rms(a), rms(a - b))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    x = a[:n].astype(np.float64).ravel()
    y = b[:n].astype(np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
    if denom <= 0:
        return 0.0
    return float(np.dot(x, y) / denom)


def load_aligned(path: Path, frames: int | None = None, channels: int | None = None):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if channels is not None and data.shape[1] != channels:
        if data.shape[1] == 1:
            data = np.repeat(data, channels, axis=1)
        else:
            data = data[:, :channels]
    if frames is not None:
        if len(data) < frames:
            data = np.pad(data, ((0, frames - len(data)), (0, 0)))
        else:
            data = data[:frames]
    return data, sr


def speech_mask(n: int, sr: int, segments: list[dict], pad_seconds: float = 0.05) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    for seg in segments:
        start = max(0, int((float(seg["start"]) - pad_seconds) * sr))
        end = min(n, int((float(seg["end"]) + pad_seconds) * sr))
        if end > start:
            mask[start:end] = True
    return mask


def adjacent_nonspeech_mask(
    n: int,
    sr: int,
    segments: list[dict],
    window_seconds: float = ADJACENT_SECONDS,
) -> np.ndarray:
    """Non-speech samples immediately before and after each speech span."""
    speech = speech_mask(n, sr, segments, pad_seconds=0.0)
    adj = np.zeros(n, dtype=bool)
    width = max(1, int(window_seconds * sr))
    for seg in segments:
        start = max(0, min(n, int(float(seg["start"]) * sr)))
        end = max(0, min(n, int(float(seg["end"]) * sr)))
        if end <= start:
            continue
        adj[max(0, start - width) : start] = True
        adj[end : min(n, end + width)] = True
    adj &= ~speech
    return adj


def load_segments(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path} is not a segment list")
    return [{"start": s["start"], "end": s["end"]} for s in raw]


def mdx_normalize_scale(peak: float, max_peak: float = 0.9, min_peak: float = 0.0) -> float:
    """The linear scale spec_utils.normalize applies to a mix of this peak."""
    if peak > max_peak:
        return max_peak / peak
    if min_peak > 0 and 0 < peak < min_peak:
        return min_peak / peak
    return 1.0


def vocals_from_primary(
    primary: np.ndarray,
    mix_peak: float,
    max_peak: float = 0.9,
    min_peak: float = 0.0,
) -> np.ndarray:
    """
    Undo mdx_separator.separate's `source = demix(mix) * peak`.

    demix returns the vocal stem at the (possibly normalized) mix's scale.
    Multiplying by the pre-normalize peak then writing secondary as
    `mix_normalized - primary` mixes two scales, so the instrumental still
    contains the original dialogue whenever the mix peaked below max_peak.
    """
    scale = mdx_normalize_scale(mix_peak, max_peak, min_peak)
    denom = scale * mix_peak
    if denom < 1e-12:
        return primary
    return primary / denom


def instrumental_from_mix(
    mix: np.ndarray, vocals: np.ndarray, compensate: float = 1.0
) -> np.ndarray:
    n = min(len(mix), len(vocals))
    return mix[:n] - vocals[:n] * compensate


def _smooth_gain(gain: np.ndarray, sr: int, fade_seconds: float = 0.04) -> np.ndarray:
    """Blur a piecewise gain so mid-ducks do not click at segment edges.

    A moving average (cumsum) rather than np.convolve: a 40 ms window on a
    feature-length file is millions of samples times thousands of taps.
    """
    fade = max(1, int(fade_seconds * sr))
    g = gain.astype(np.float64, copy=False)
    if fade <= 1 or len(g) == 0:
        return np.asarray(g, dtype=np.float64)
    w = 2 * fade + 1
    padded = np.pad(g, fade, mode="edge")
    cs = np.cumsum(padded, dtype=np.float64)
    window_sum = cs[w - 1 :] - np.concatenate(([0.0], cs[:-w]))
    return window_sum / w


def duck_center_during_speech(
    mix: np.ndarray,
    vocals: np.ndarray,
    background: np.ndarray,
    sr: int,
    segments: list[dict],
    min_atten_db: float = MIN_SPEECH_ATTEN_DB,
    fade_seconds: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    If leftover centre speech remains in the background, duck its mid channel
    during ASR speech windows so background RMS matches the adjacent
    non-speech, and fold the removed energy into the dialogue stem.

    Opt-in. Off by default because a centre duck also takes centre music/SFX,
    and a mono source has no sides left. The sanity gate always scores the
    un-ducked stems.
    """
    n = min(len(mix), len(vocals), len(background))
    mix = mix[:n]
    vocals = vocals[:n].copy()
    background = background[:n].copy()
    if background.shape[1] < 2 or not segments:
        return vocals, background, 1.0

    stats = analyze(mix, vocals, background, sr, segments)
    if stats["speech_ok"]:
        return vocals, background, 1.0

    speech = speech_mask(n, sr, segments)
    adjacent = adjacent_nonspeech_mask(n, sr, segments)
    if not speech.any() or not adjacent.any():
        return vocals, background, 1.0

    mid = (background[:, 0] + background[:, 1]) * 0.5
    side = (background[:, 0] - background[:, 1]) * 0.5
    # Match background RMS under speech to the adjacent non-speech, not a
    # 12 dB-vs-mix target (that ceiling is mix-dependent and not a gate).
    target = max(rms(background[adjacent]), 1e-8)

    def ducked_at(g: float) -> tuple[float, np.ndarray]:
        env = np.ones(n, dtype=np.float64)
        env[speech] = g
        env = _smooth_gain(env, sr, fade_seconds)
        dmid = mid * env
        ducked = np.stack([dmid + side, dmid - side], axis=1).astype(np.float32)
        return rms(ducked[speech]), ducked

    if ducked_at(1.0)[0] <= target:
        return vocals, background, 1.0

    lo, hi, best_g, best = 0.0, 1.0, 0.0, ducked_at(0.0)[1]
    for _ in range(24):
        g = (lo + hi) / 2.0
        value, ducked = ducked_at(g)
        if value <= target:
            best_g, best = g, ducked
            lo = g
        else:
            hi = g
    removed = background - best
    return vocals + removed, best, float(best_g)


def analyze(
    original: np.ndarray,
    dialogue: np.ndarray,
    background: np.ndarray,
    sr: int,
    segments: list[dict] | None,
    require_speech_atten: bool | None = None,
) -> dict:
    n = min(len(original), len(dialogue), len(background))
    mix = original[:n]
    dia = dialogue[:n]
    bg = background[:n]
    recon = dia + bg

    if segments:
        speech = speech_mask(n, sr, segments)
    else:
        # 50 ms frames above the 75th percentile of RMS: a stand-in when ASR
        # has not run yet. Biased toward any loud event, not only speech.
        hop = max(1, int(0.05 * sr))
        speech = np.zeros(n, dtype=bool)
        frame_rms = []
        for i in range(0, n - hop, hop):
            frame_rms.append(rms(mix[i : i + hop]))
        if frame_rms:
            thresh = float(np.percentile(frame_rms, 75))
            for i, value in enumerate(frame_rms):
                if value >= thresh:
                    speech[i * hop : (i + 1) * hop] = True
    rest = ~speech
    adjacent = adjacent_nonspeech_mask(n, sr, segments) if segments else np.zeros(n, dtype=bool)

    def region(name: str, mask: np.ndarray) -> dict:
        return {
            "name": name,
            "seconds": float(mask.sum() / sr) if sr else 0.0,
            "mix_rms": rms(mix[mask]),
            "dialogue_rms": rms(dia[mask]),
            "background_rms": rms(bg[mask]),
            "bg_vs_mix_db": db(rms(bg[mask]), rms(mix[mask])),
            "dia_vs_mix_db": db(rms(dia[mask]), rms(mix[mask])),
        }

    speech_stats = region("speech", speech) if speech.any() else region("speech", np.zeros(n, dtype=bool))
    rest_stats = region("non-speech", rest) if rest.any() else region("non-speech", np.zeros(n, dtype=bool))
    adj_stats = (
        region("adjacent-nonspeech", adjacent)
        if adjacent.any()
        else region("adjacent-nonspeech", np.zeros(n, dtype=bool))
    )

    recon_snr = snr_db(mix, recon)
    bg_vs_mix = snr_db(mix, bg)
    dia_vs_mix = snr_db(mix, dia)
    speech_atten = -speech_stats["bg_vs_mix_db"] if np.isfinite(speech_stats["bg_vs_mix_db"]) else float("-inf")
    mfx_speech_vs_nonspeech = db(speech_stats["background_rms"], rest_stats["background_rms"])
    if adjacent.any() and adj_stats["background_rms"] > 0:
        mfx_speech_vs_adjacent = db(speech_stats["background_rms"], adj_stats["background_rms"])
    else:
        mfx_speech_vs_adjacent = 0.0
    mix_speech_vs_nonspeech = db(speech_stats["mix_rms"], rest_stats["mix_rms"])
    # Extra quieting of the background under speech, beyond how the mix itself
    # changes. Positive means MFX under dialogue was attenuated (ducking, or a
    # model that ate the score).
    mfx_loss_db = -(mfx_speech_vs_nonspeech - mix_speech_vs_nonspeech)
    bg_is_mix = bg_vs_mix >= MAX_BG_VS_MIX_SNR_DB
    recon_ok = recon_snr >= MIN_RECON_SNR_DB
    if require_speech_atten is None:
        require_speech_atten = segments is not None
    if (not require_speech_atten) or (not speech.any()) or (not adjacent.any()):
        preserve_ok = True
    else:
        preserve_ok = abs(mfx_speech_vs_adjacent) <= MAX_BG_SPEECH_VS_ADJACENT_DB
    speech_ok = preserve_ok

    dialogue_rise_db = db(speech_stats["dialogue_rms"], rest_stats["dialogue_rms"])
    background_rise_db = db(speech_stats["background_rms"], rest_stats["background_rms"])
    speech_dia_corr = corr(dia[speech], mix[speech]) if speech.any() else 0.0
    speech_bg_corr = corr(bg[speech], mix[speech]) if speech.any() else 0.0
    dialogue_tracks_speech = (
        dialogue_rise_db >= MIN_DIALOGUE_RISE_DB and dialogue_rise_db > background_rise_db
    )
    if bg_is_mix or not speech.any() or not rest.any() or dialogue_tracks_speech:
        swapped = False
    else:
        swapped = (
            speech_dia_corr < speech_bg_corr - SWAP_CORR_MARGIN
            and background_rise_db > dialogue_rise_db
        )

    return {
        "frames": n,
        "sample_rate": sr,
        "mix_peak": float(np.max(np.abs(mix))),
        "dialogue_peak": float(np.max(np.abs(dia))),
        "background_peak": float(np.max(np.abs(bg))),
        "recon_snr_db": recon_snr,
        "background_vs_mix_snr_db": bg_vs_mix,
        "dialogue_vs_mix_snr_db": dia_vs_mix,
        "dialogue_corr": corr(dia, mix),
        "background_corr": corr(bg, mix),
        "speech_dialogue_corr": speech_dia_corr,
        "speech_background_corr": speech_bg_corr,
        "dialogue_rise_db": dialogue_rise_db,
        "background_rise_db": background_rise_db,
        "dialogue_tracks_speech": bool(dialogue_tracks_speech),
        "speech": speech_stats,
        "non_speech": rest_stats,
        "speech_atten_db": speech_atten,
        "mfx_speech_vs_nonspeech_db": mfx_speech_vs_nonspeech,
        "mfx_speech_vs_adjacent_db": mfx_speech_vs_adjacent,
        "mfx_loss_db": mfx_loss_db,
        "likely_swapped": bool(swapped),
        "background_equals_mix": bool(bg_is_mix),
        # Stage-fail: mix-like (vocals never subtracted), swap, or background
        # under speech more than ~3 dB off the adjacent non-speech. Speech
        # atten vs mix and recon SNR are informational.
        "ok": bool(not swapped and not bg_is_mix and speech_ok),
        "recon_ok": bool(recon_ok),
        "speech_ok": bool(speech_ok),
        "adjacent": adj_stats,
    }


def format_report(stats: dict) -> str:
    def fmt_rms(v: float) -> str:
        if v <= 0:
            return "silence"
        return f"{v:.6f} ({db(v, 1.0):+.1f} dBFS)"

    lines = [
        f"mix peak            {stats['mix_peak']:.4f}",
        f"dialogue peak       {stats['dialogue_peak']:.4f}",
        f"background peak     {stats['background_peak']:.4f}",
        f"recon SNR           {stats['recon_snr_db']:.1f} dB  (informational; recover_stems is exact)",
        f"background vs mix   {stats['background_vs_mix_snr_db']:.1f} dB SNR  "
        f"(high means the background IS the mix; fail >= {MAX_BG_VS_MIX_SNR_DB})",
        f"dialogue vs mix     {stats['dialogue_vs_mix_snr_db']:.1f} dB SNR",
        f"corr(dialogue, mix) {stats['dialogue_corr']:+.3f}  (whole file; informational)",
        f"corr(background, mix) {stats['background_corr']:+.3f}  (whole file; informational)",
        f"speech corr         dialogue {stats['speech_dialogue_corr']:+.3f}  "
        f"background {stats['speech_background_corr']:+.3f}  (swap fallback)",
        f"dialogue rise       {stats['dialogue_rise_db']:+.1f} dB speech vs non-speech  "
        f"(background {stats['background_rise_db']:+.1f} dB; "
        f"not swapped if >= {MIN_DIALOGUE_RISE_DB:.0f} dB and above background)",
        f"likely swapped      {stats['likely_swapped']}",
    ]
    for key in ("speech", "non_speech"):
        r = stats[key]
        lines.append(
            f"{r['name']:12} {r['seconds']:.1f}s  "
            f"mix {fmt_rms(r['mix_rms'])}  "
            f"dialogue {fmt_rms(r['dialogue_rms'])}  "
            f"background {fmt_rms(r['background_rms'])}  "
            f"bg {r['bg_vs_mix_db']:+.1f} dB vs mix"
        )
    lines.append(
        f"speech atten        {stats['speech_atten_db']:.1f} dB  (informational vs mix; "
        f"dialogue-heavy mixes cap well below {MIN_SPEECH_ATTEN_DB:.0f} dB)"
    )
    lines.append(
        f"MFX vs adjacent     {stats['mfx_speech_vs_adjacent_db']:+.1f} dB  "
        f"(need |diff| <= {MAX_BG_SPEECH_VS_ADJACENT_DB:.0f} dB; "
        f"{'met' if stats['speech_ok'] else 'missed'})"
    )
    lines.append(
        f"MFX under speech    {stats['mfx_speech_vs_nonspeech_db']:+.1f} dB vs all non-speech bg  "
        f"(loss {stats['mfx_loss_db']:+.1f} dB vs mix ratio; 0 is preserve score)"
    )
    lines.append("PASS" if stats["ok"] else "FAIL")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix", required=True)
    parser.add_argument("--dialogue", required=True)
    parser.add_argument("--background", required=True)
    parser.add_argument("--segments", default="")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    mix, sr = load_aligned(Path(args.mix))
    dia, _ = load_aligned(Path(args.dialogue), frames=len(mix), channels=mix.shape[1])
    bg, _ = load_aligned(Path(args.background), frames=len(mix), channels=mix.shape[1])
    segments = load_segments(Path(args.segments)) if args.segments else None
    stats = analyze(mix, dia, bg, sr, segments)
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print(format_report(stats))
    return 0 if stats["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
