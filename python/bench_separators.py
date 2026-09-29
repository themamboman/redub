#!/usr/bin/env python3
"""Benchmark vocal separators on a mix with the fixed stem math.

Writes 30s background stems for A/B and a JSON results file.
Does not duck. background = mix - vocals (*compensate for classic MDX).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import hw  # noqa: E402

hw.apply_thread_limits(hw.physical_cores())

from separate import (  # noqa: E402
    SeparatorPool,
    classify_outputs,
    mdx_thresholds,
    recover_stems,
    uses_mdx_peak,
    DML_PROVIDERS,
    CPU_PROVIDERS,
)
from stem_check import analyze, format_report, load_segments  # noqa: E402

MODELS = [
    {"id": "UVR-MDX-NET-Voc_FT", "file": "UVR-MDX-NET-Voc_FT.onnx", "backend": "onnx"},
    {"id": "Kim_Vocal_2", "file": "Kim_Vocal_2.onnx", "backend": "onnx"},
    {"id": "MDX23C-InstVoc_HQ", "file": "MDX23C-8KFFT-InstVoc_HQ.ckpt", "backend": "torch"},
    {"id": "MelBand-RoFormer-vocals", "file": "vocals_mel_band_roformer.ckpt", "backend": "torch"},
    {"id": "BS-RoFormer-vocals", "file": "model_bs_roformer_ep_317_sdr_12.9755.ckpt", "backend": "torch"},
]


def slice_wav(src: Path, dest: Path, seconds: float) -> None:
    data, sr = sf.read(str(src), dtype="float32", always_2d=True)
    n = min(len(data), int(seconds * sr))
    sf.write(str(dest), data[:n], sr, subtype="FLOAT")


def run_one(model: dict, mix_path: Path, out_dir: Path, model_dir: Path, providers: list[str],
            mix, sr, segments, ab_seconds: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        pool = SeparatorPool(
            model["file"],
            model_dir,
            {"hop_length": 1024, "segment_size": 256, "overlap": 0.25, "batch_size": 1, "enable_denoise": False},
        )
        sep = pool.get(providers if model["backend"] == "onnx" else CPU_PROVIDERS, out_dir)
        produced = sep.separate(str(mix_path))
        vocals_path, _bg = classify_outputs(list(produced), out_dir)
        peak = float(np.max(np.abs(mix)))
        max_peak, min_peak, compensate = mdx_thresholds(sep)
        vocals, background = recover_stems(
            mix, vocals_path, peak, max_peak, min_peak, compensate, uses_mdx_peak(model["file"])
        )
        elapsed = time.monotonic() - started
        stats = analyze(mix, vocals, background, sr, segments)
        n_ab = min(len(background), int(ab_seconds * sr))
        sf.write(str(out_dir / "background_30s.wav"), background[:n_ab], sr, subtype="FLOAT")
        sf.write(str(out_dir / "dialogue_30s.wav"), vocals[:n_ab], sr, subtype="FLOAT")
        active = providers[0] if model["backend"] == "onnx" else "CPUExecutionProvider"
        return {
            "id": model["id"],
            "file": model["file"],
            "backend": model["backend"],
            "directml": model["backend"] == "onnx" and "DmlExecutionProvider" in providers,
            "provider": active,
            "ok": True,
            "elapsed_seconds": round(elapsed, 2),
            "realtime_ratio": round(elapsed / (len(mix) / sr), 3) if len(mix) else None,
            "speech_atten_db": round(float(stats["speech_atten_db"]), 2),
            "speech_ok": stats["speech_ok"],
            "recon_snr_db": round(float(stats["recon_snr_db"]), 2),
            "mfx_loss_db": round(float(stats["mfx_loss_db"]), 2),
            "mfx_speech_vs_nonspeech_db": round(float(stats["mfx_speech_vs_nonspeech_db"]), 2),
            "background_equals_mix": stats["background_equals_mix"],
            "report": format_report(stats),
        }
    except Exception as exc:
        elapsed = time.monotonic() - started
        return {
            "id": model["id"],
            "file": model["file"],
            "backend": model["backend"],
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": round(elapsed, 2),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix", required=True)
    parser.add_argument("--segments", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--ab-seconds", type=float, default=30)
    parser.add_argument("--only", default="", help="comma-separated model ids")
    parser.add_argument("--timeout-seconds", type=float, default=0,
                        help="per-model wall-clock cap; 0 means no cap")
    parser.add_argument("--isolated", action="store_true",
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    wanted = {s.strip() for s in args.only.split(",") if s.strip()}
    models = [m for m in MODELS if not wanted or m["id"] in wanted]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.timeout_seconds > 0 and not args.isolated:
        import subprocess
        results = []
        for model in models:
            print(f"\n=== {model['id']} (timeout {int(args.timeout_seconds)}s) ===", flush=True)
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--mix", args.mix, "--out", args.out,
                "--ab-seconds", str(args.ab_seconds),
                "--only", model["id"], "--isolated",
            ]
            if args.segments:
                cmd.extend(["--segments", args.segments])
            if args.model_dir:
                cmd.extend(["--model-dir", args.model_dir])
            try:
                completed = subprocess.run(cmd, timeout=args.timeout_seconds)
                bench_path = out / model["id"] / "bench.json"
                if bench_path.exists():
                    results.append(json.loads(bench_path.read_text(encoding="utf8")))
                else:
                    results.append({
                        "id": model["id"], "file": model["file"], "backend": model["backend"],
                        "ok": False, "error": f"child exited {completed.returncode} with no bench.json",
                    })
            except subprocess.TimeoutExpired:
                print(f"TIMEOUT {model['id']} after {args.timeout_seconds:.0f}s", flush=True)
                results.append({
                    "id": model["id"], "file": model["file"], "backend": model["backend"],
                    "ok": False, "error": f"timeout after {int(args.timeout_seconds)}s",
                    "elapsed_seconds": args.timeout_seconds,
                })
        payload = {"mix": args.mix, "timeout_seconds": args.timeout_seconds, "results": results}
        (out / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf8")
        print(json.dumps({r["id"]: {k: r.get(k) for k in ("ok", "elapsed_seconds", "realtime_ratio", "speech_atten_db", "recon_snr_db", "error")} for r in results}, indent=2))
        return 0

    mix, sr = sf.read(args.mix, dtype="float32", always_2d=True)
    segments = load_segments(Path(args.segments)) if args.segments else None
    model_dir = Path(args.model_dir) if args.model_dir else ROOT.parent / ".cache" / "separator-models"
    info = hw.summary()
    providers = DML_PROVIDERS if info["onnx"].get("directml") else CPU_PROVIDERS

    results = []
    for model in models:
        print(f"\n=== {model['id']} ===", flush=True)
        row = run_one(model, Path(args.mix), out / model["id"], model_dir, providers, mix, sr, segments, args.ab_seconds)
        print(row.get("report") or row.get("error"), flush=True)
        (out / model["id"] / "bench.json").write_text(json.dumps(row, indent=2), encoding="utf8")
        results.append(row)
    payload = {
        "mix": args.mix,
        "seconds": round(len(mix) / sr, 3),
        "providers": providers,
        "results": results,
    }
    (out / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf8")
    print(json.dumps({r["id"]: {k: r.get(k) for k in ("ok", "elapsed_seconds", "realtime_ratio", "speech_atten_db", "recon_snr_db", "mfx_loss_db", "error")} for r in results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
