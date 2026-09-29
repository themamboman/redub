#!/usr/bin/env python3
"""
Compare DirectML separation output against a CPU reference.

DirectML on older GCN hardware can silently produce degraded results rather than
failing outright, so a speedup is only trustworthy if the audio matches. Reports
SNR in dB for both the vocal and the background stem, and keeps both sets of
stems on disk so they can be listened to.

SNR here is reference RMS over difference RMS: how far the CPU-vs-DirectML
difference sits below the signal itself. Above 40 dB the difference is inaudible.

Usage:
  verify_dml.py --input clip.wav --out-dir .tmp/dml-verify
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

MATCH_THRESHOLD_DB = 40.0


def separate(input_path: Path, out_dir: Path, model: str, model_dir: Path,
             providers: list[str], segment_size: int) -> dict[str, Path]:
    """Run one separation and return {stem_name: path}."""
    from audio_separator.separator import Separator

    out_dir.mkdir(parents=True, exist_ok=True)
    sep = Separator(
        output_dir=str(out_dir),
        output_format="WAV",
        model_file_dir=str(model_dir),
        mdx_params={
            "hop_length": 1024,
            "segment_size": segment_size,
            "overlap": 0.25,
            "batch_size": 1,
            "enable_denoise": False,
        },
    )
    # MDX-Net is pure ONNX, so overriding the provider list is enough; this
    # avoids audio-separator's torch_directml requirement. Must precede
    # load_model, which builds the InferenceSession.
    sep.onnx_execution_provider = providers
    sep.load_model(model_filename=model)
    outputs = sep.separate(str(input_path))

    stems: dict[str, Path] = {}
    for name in outputs:
        path = out_dir / name
        lowered = name.lower()
        if "vocal" in lowered:
            stems["vocals"] = path
        elif "instrumental" in lowered or "no_vocal" in lowered:
            stems["background"] = path
    return stems


def snr_db(reference: np.ndarray, other: np.ndarray) -> tuple[float, dict[str, float]]:
    """SNR of `other` against `reference`, plus supporting numbers."""
    n = min(len(reference), len(other))
    a = reference[:n].astype(np.float64).ravel()
    b = other[:n].astype(np.float64).ravel()

    rms_ref = float(np.sqrt(np.mean(a**2)))
    rms_other = float(np.sqrt(np.mean(b**2)))
    diff = a - b
    rms_diff = float(np.sqrt(np.mean(diff**2)))

    if rms_diff == 0:
        snr = float("inf")
    elif rms_ref == 0:
        snr = float("-inf")
    else:
        snr = 20.0 * float(np.log10(rms_ref / rms_diff))

    corr = 0.0
    if a.std() > 0 and b.std() > 0:
        corr = float(np.corrcoef(a, b)[0, 1])

    return snr, {
        "rms_reference": rms_ref,
        "rms_directml": rms_other,
        "rms_difference": rms_diff,
        "peak_difference": float(np.max(np.abs(diff))) if n else 0.0,
        "correlation": corr,
        "samples_compared": n,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default="UVR-MDX-NET-Voc_FT.onnx")
    parser.add_argument("--model-dir", default=".cache/separator-models")
    parser.add_argument("--out-dir", default=".tmp/dml-verify",
                        help="stems are kept here for listening")
    parser.add_argument("--segment-size", type=int, default=256)
    args = parser.parse_args()

    import soundfile as sf

    input_path = Path(args.input).resolve()
    model_dir = Path(args.model_dir).resolve()
    out_root = Path(args.out_dir).resolve()
    cpu_dir = out_root / "cpu"
    dml_dir = out_root / "directml"

    print(f"input      {input_path}")
    print(f"stems kept {out_root}\n")

    print("separating on CPU (reference) ...", flush=True)
    cpu_stems = separate(input_path, cpu_dir, args.model, model_dir,
                         ["CPUExecutionProvider"], args.segment_size)
    print("separating on DirectML ...", flush=True)
    dml_stems = separate(input_path, dml_dir, args.model, model_dir,
                         ["DmlExecutionProvider", "CPUExecutionProvider"],
                         args.segment_size)

    print("\n" + "=" * 66)
    print("CPU vs DirectML, SNR of the difference below the signal")
    print("=" * 66)

    verdicts: list[tuple[str, float, bool]] = []
    for stem in ("vocals", "background"):
        cpu_path, dml_path = cpu_stems.get(stem), dml_stems.get(stem)
        if not cpu_path or not dml_path:
            print(f"\n{stem}: MISSING (cpu={bool(cpu_path)} dml={bool(dml_path)})")
            verdicts.append((stem, float("-inf"), False))
            continue

        ref, sr_ref = sf.read(str(cpu_path), dtype="float32", always_2d=True)
        got, sr_got = sf.read(str(dml_path), dtype="float32", always_2d=True)
        snr, detail = snr_db(ref, got)
        ok = snr > MATCH_THRESHOLD_DB
        verdicts.append((stem, snr, ok))

        snr_text = "inf (bit-identical)" if snr == float("inf") else f"{snr:.1f} dB"
        print(f"\n{stem}")
        print(f"  SNR                {snr_text}   {'MATCH' if ok else 'MISMATCH'}"
              f"  (threshold {MATCH_THRESHOLD_DB:.0f} dB)")
        print(f"  sample rate        cpu {sr_ref} Hz / dml {sr_got} Hz")
        print(f"  RMS                cpu {detail['rms_reference']:.6f}"
              f" / dml {detail['rms_directml']:.6f}")
        print(f"  difference RMS     {detail['rms_difference']:.8f}")
        print(f"  difference peak    {detail['peak_difference']:.8f}")
        print(f"  correlation        {detail['correlation']:.6f}")
        print(f"  cpu file           {cpu_path.name}")
        print(f"  dml file           {dml_path.name}")

    print("\n" + "=" * 66)
    all_ok = all(ok for _, _, ok in verdicts) and len(verdicts) == 2
    for stem, snr, ok in verdicts:
        snr_text = "inf" if snr == float("inf") else f"{snr:.1f} dB"
        print(f"  {stem:<12} {snr_text:>18}  {'match' if ok else 'MISMATCH'}")
    if all_ok:
        print("\nVERDICT  DirectML matches CPU on both stems; safe to use as default.")
    else:
        print("\nVERDICT  At least one stem differs audibly. Do not trust DirectML output.")
    print(f"\nListen and compare:\n  {cpu_dir}\n  {dml_dir}")
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
