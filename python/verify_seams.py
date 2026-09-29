#!/usr/bin/env python3
"""
Verify that chunked separation is seamless.

Separates the same input twice, once in a single pass and once with deliberately
small chunks, then compares. The overall SNR shows whether chunking changes the
result at all; the per-seam SNR, measured in a window around each chunk boundary,
shows whether any error is concentrated at the joins. A click or a level bump
from a bad crossfade would show up as a much worse seam figure than the overall
one, even while the overall number stayed respectable.

Usage:
  verify_seams.py --input clip3min.wav --chunk-seconds 30 --crossfade 1.0
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def run_separate(input_path: Path, out_dir: Path, chunk_seconds: int,
                 crossfade: float, model: str, model_dir: Path,
                 device: str) -> tuple[Path, Path]:
    """Invoke separate.py and return the (dialogue, background) stem paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dialogue = out_dir / "dialogue.wav"
    background = out_dir / "background.wav"

    cmd = [
        sys.executable, "-u", str(HERE / "separate.py"),
        "--input", str(input_path),
        "--out-dialogue", str(dialogue),
        "--out-background", str(background),
        "--backend", "audio-separator",
        "--model", model,
        "--model-dir", str(model_dir),
        "--device", device,
        "--crossfade-seconds", str(crossfade),
        "--chunk-dir", str(out_dir / ".chunks"),
    ]
    if chunk_seconds > 0:
        cmd += ["--chunk-seconds", str(chunk_seconds)]
    else:
        # A chunk longer than the clip forces the single-pass path.
        cmd += ["--chunk-seconds", "100000"]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dialogue.exists():
        tail = (proc.stdout or "")[-1500:] + (proc.stderr or "")[-1500:]
        raise RuntimeError(f"separate.py failed:\n{tail}")
    return dialogue, background


def snr_db(reference: np.ndarray, other: np.ndarray) -> float:
    """SNR of the difference below the reference signal, in dB."""
    n = min(len(reference), len(other))
    a = reference[:n].astype(np.float64).ravel()
    b = other[:n].astype(np.float64).ravel()
    rms_ref = float(np.sqrt(np.mean(a**2)))
    rms_diff = float(np.sqrt(np.mean((a - b) ** 2)))
    if rms_diff == 0:
        return float("inf")
    if rms_ref == 0:
        return float("-inf")
    return 20.0 * float(np.log10(rms_ref / rms_diff))


def si_sdr_db(reference: np.ndarray, other: np.ndarray) -> tuple[float, float]:
    """
    Scale-invariant SDR, plus the optimal scale factor it solved for.

    SI-SDR projects the estimate onto the reference and measures the residual
    after the best single gain has been removed. Comparing it against plain SNR
    separates two very different problems: if SI-SDR is much higher than SNR, the
    waveforms agree in shape and the discrepancy is a level error, which is a bug
    worth fixing. If the two figures are close, the difference is genuinely in the
    signal content.
    """
    n = min(len(reference), len(other))
    a = reference[:n].astype(np.float64).ravel()
    b = other[:n].astype(np.float64).ravel()

    energy = float(np.dot(a, a))
    if energy == 0:
        return float("-inf"), 0.0

    alpha = float(np.dot(b, a)) / energy
    target = alpha * a
    noise = b - target
    noise_energy = float(np.dot(noise, noise))
    target_energy = float(np.dot(target, target))
    if noise_energy == 0:
        return float("inf"), alpha
    if target_energy == 0:
        return float("-inf"), alpha
    return 10.0 * float(np.log10(target_energy / noise_energy)), alpha


def rms(block: np.ndarray) -> float:
    if len(block) == 0:
        return 0.0
    return float(np.sqrt(np.mean(block.astype(np.float64) ** 2)))


def fmt(value: float) -> str:
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    return f"{value:.1f} dB"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--chunk-seconds", type=int, default=30)
    parser.add_argument("--crossfade", type=float, default=1.0)
    parser.add_argument("--window", type=float, default=1.0,
                        help="seam window half-width in seconds")
    parser.add_argument("--model", default="UVR-MDX-NET-Voc_FT.onnx")
    parser.add_argument("--model-dir", default=".cache/separator-models")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default=".tmp/seam-verify")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    import soundfile as sf

    input_path = Path(args.input).resolve()
    model_dir = Path(args.model_dir).resolve()
    root = Path(args.out_dir).resolve()
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)

    info = sf.info(str(input_path))
    duration = info.frames / info.samplerate
    print(f"input           {input_path.name}  {duration:.1f}s @ {info.samplerate} Hz")
    print(f"chunk / xfade   {args.chunk_seconds}s / {args.crossfade}s\n")

    print("pass 1: single-pass (reference) ...", flush=True)
    ref_d, ref_b = run_separate(input_path, root / "unchunked", 0, args.crossfade,
                                args.model, model_dir, args.device)
    print("pass 2: chunked ...", flush=True)
    got_d, got_b = run_separate(input_path, root / "chunked", args.chunk_seconds,
                                args.crossfade, args.model, model_dir, args.device)

    # Chunk boundaries: with hop = chunk_seconds, seams land at each multiple of
    # the hop, which is where the crossfade centre sits.
    seam_times = []
    t = float(args.chunk_seconds)
    while t < duration - 0.05:
        seam_times.append(t)
        t += args.chunk_seconds

    print("\n" + "=" * 70)
    print(f"chunked vs single-pass, {len(seam_times)} seam(s) at "
          + ", ".join(f"{s:.0f}s" for s in seam_times))
    print("=" * 70)

    all_ok = True
    gain_suspects: list[str] = []

    for label, ref_path, got_path in (("dialogue", ref_d, got_d),
                                      ("background", ref_b, got_b)):
        ref, sr = sf.read(str(ref_path), dtype="float32", always_2d=True)
        got, _ = sf.read(str(got_path), dtype="float32", always_2d=True)

        overall = snr_db(ref, got)
        sisdr, alpha = si_sdr_db(ref, got)
        print(f"\n{label}")
        print(f"  frames             ref {len(ref)} / chunked {len(got)}")
        print(f"  overall SNR        {fmt(overall)}")
        print(f"  overall SI-SDR     {fmt(sisdr)}   (best-fit gain "
              f"{20 * np.log10(abs(alpha)):+.2f} dB)" if alpha else "")

        # A large SI-SDR advantage means the shapes agree and only the level is
        # off, which points at gain handling rather than the model seeing
        # different audio.
        advantage = sisdr - overall if np.isfinite(sisdr) and np.isfinite(overall) else 0.0
        print(f"  SI-SDR advantage   {advantage:+.1f} dB "
              f"({'LEVEL error, not framing' if advantage > 6 else 'consistent with framing'})")
        if advantage > 6:
            gain_suspects.append(label)

        worst = float("inf")
        for seam in seam_times:
            lo = max(0, int((seam - args.window) * sr))
            hi = min(len(ref), int((seam + args.window) * sr))
            seam_snr = snr_db(ref[lo:hi], got[lo:hi])
            worst = min(worst, seam_snr)
            print(f"  seam {seam:6.1f}s       {fmt(seam_snr)}")

        if seam_times:
            # A real seam artifact shows up as the boundary windows being much
            # worse than the file as a whole, so compare the two rather than
            # holding the seam to an absolute number.
            gap = overall - worst if worst != float("inf") else 0.0
            print(f"  worst seam         {fmt(worst)}")
            print(f"  gap vs overall     {gap:.1f} dB")
            ok = gap < 12.0
            all_ok = all_ok and ok
            print(f"  verdict            {'seamless' if ok else 'SEAM ARTIFACT'}")

        # Per-chunk level comparison. If the separator applies a gain derived from
        # each chunk's own peak, these ratios vary from chunk to chunk; a single
        # consistent offset instead means one global scaling difference.
        if seam_times:
            hop = int(args.chunk_seconds * sr)
            print(f"  per-chunk RMS ratio (chunked / unchunked):")
            ratios: list[float] = []
            for index in range(len(seam_times) + 1):
                lo = index * hop
                hi = min(len(ref), lo + hop)
                if lo >= len(ref):
                    break
                r_ref = rms(ref[lo:hi])
                r_got = rms(got[lo:hi])
                if r_ref <= 0:
                    continue
                ratio_db = 20 * float(np.log10(r_got / r_ref)) if r_got > 0 else float("-inf")
                ratios.append(ratio_db)
                print(f"    chunk {index:2d}  {lo / sr:6.1f}-{hi / sr:6.1f}s   "
                      f"{ratio_db:+7.3f} dB")
            if ratios:
                spread = max(ratios) - min(ratios)
                print(f"    spread across chunks  {spread:.3f} dB "
                      f"({'PER-CHUNK GAIN' if spread > 0.1 else 'uniform'})")
                if spread > 0.1 and label not in gain_suspects:
                    gain_suspects.append(label)

    print("\n" + "=" * 70)
    if gain_suspects:
        print("LEVEL    gain mismatch detected on: " + ", ".join(gain_suspects))
    else:
        print("LEVEL    no gain mismatch; levels are consistent chunk to chunk")
    if all_ok:
        print("VERDICT  crossfade is seamless; seam windows match the overall figure.")
    else:
        print("VERDICT  seam windows are materially worse than overall; "
              "the crossfade is leaving an artifact.")
    if args.keep:
        print(f"\nOutputs kept in {root}")
    else:
        shutil.rmtree(root, ignore_errors=True)
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
