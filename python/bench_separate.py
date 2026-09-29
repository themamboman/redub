#!/usr/bin/env python3
"""
Benchmark stem separation backends on this machine and report the CPU features
that explain the result.

Written because BS-RoFormer measured >34x realtime on an i7-2600 (Sandy Bridge,
no AVX2). Transformer separation models lean heavily on AVX2/FMA kernels, so a
pre-Haswell CPU falls off a cliff. This script measures the cheap options instead
and prints enough detail to know why.

Usage:
  bench_separate.py --input clip30.wav [--threads 4] [--skip roformer]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def section(title: str) -> None:
    print(f"\n--- {title} ---", flush=True)


def report_cpu(threads: int) -> None:
    section("CPU and build features")
    print(f"platform        {platform.processor() or platform.machine()}")
    print(f"logical cores   {os.cpu_count()}")
    print(f"thread target   {threads} (set to physical core count)")

    try:
        import torch

        print(f"torch           {torch.__version__}")
        # torch exposes the CPU capability it compiled/dispatches for.
        cpu_cap = getattr(torch.backends.cpu, "get_cpu_capability", None)
        if cpu_cap:
            print(f"torch cpu path  {cpu_cap()}")
        for flag, label in [
            ("avx2", "AVX2"),
            ("avx512f", "AVX512F"),
            ("fma", "FMA"),
        ]:
            fn = getattr(torch.cpu, f"_is_{flag}_supported", None)
            if fn:
                try:
                    print(f"torch {label:<10} {fn()}")
                except Exception:
                    pass
        print(f"torch cuda      {torch.cuda.is_available()}")
    except ImportError:
        print("torch           not installed")

    try:
        import onnxruntime as ort

        print(f"onnxruntime     {ort.__version__}")
        print(f"ort providers   {', '.join(ort.get_available_providers())}")
    except ImportError:
        print("onnxruntime     not installed")

    # Read the raw CPU flags where the OS exposes them.
    flags = cpu_flags()
    if flags:
        interesting = [f for f in ("avx", "avx2", "fma", "sse4_2", "avx512f") if f in flags]
        print(f"cpu flags       {', '.join(interesting) or 'none of interest found'}")
        if "avx2" not in flags:
            print("NOTE            no AVX2: transformer separation models will be very slow")


def cpu_flags() -> set[str]:
    """Best-effort CPU feature flags across platforms."""
    try:
        if sys.platform == "win32":
            # Windows has no /proc/cpuinfo; ask the registry-backed WMI class via
            # a short PowerShell call, then fall back to a coarse assumption.
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=30,
            ).stdout.strip().lower()
            # Sandy/Ivy Bridge have AVX but not AVX2; Haswell (4xxx) onward do.
            flags = {"sse4_2", "avx"}
            if any(g in out for g in ("i7-2", "i5-2", "i7-3", "i5-3")):
                return flags
            return flags | {"avx2", "fma"}
        with open("/proc/cpuinfo", encoding="utf8") as fh:
            for line in fh:
                if line.startswith("flags") or line.startswith("Features"):
                    return set(line.split(":", 1)[1].split())
    except Exception:
        pass
    return set()


def set_threads(threads: int) -> None:
    """Pin thread counts before torch/ort initialize their pools."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(threads)


def audio_seconds(path: Path) -> float:
    """Duration in seconds, via soundfile first so we do not depend on PATH."""
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return float(info.frames) / float(info.samplerate)
    except Exception:
        pass

    ffprobe = shutil.which("ffprobe") or os.environ.get("FFPROBE_PATH")
    if not ffprobe:
        return 0.0
    out = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    ).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


def bench_demucs(input_path: Path, threads: int, segment: int, model: str) -> dict:
    work = Path(tempfile.mkdtemp(prefix="bench-demucs-"))
    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems=vocals",
        "-n", model,
        "-d", "cpu",
        "--segment", str(segment),
        "-j", "1",
        "-o", str(work),
        str(input_path),
    ]
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    start = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    elapsed = time.monotonic() - start
    shutil.rmtree(work, ignore_errors=True)
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout)[-400:], "elapsed": elapsed}
    return {"ok": True, "elapsed": elapsed}


def bench_audio_separator(
    input_path: Path, threads: int, model: str, model_dir: Path, providers: list[str] | None
) -> dict:
    try:
        from audio_separator.separator import Separator
    except ImportError as err:
        return {"ok": False, "error": f"import failed: {err}", "elapsed": 0.0}

    work = Path(tempfile.mkdtemp(prefix="bench-sep-"))
    model_dir.mkdir(parents=True, exist_ok=True)
    try:
        kwargs: dict = {
            "output_dir": str(work),
            "output_format": "WAV",
            "model_file_dir": str(model_dir),
            # Keep chunks small; 16 GB has to hold the model plus activations.
            "mdx_params": {
                "hop_length": 1024,
                "segment_size": 256,
                "overlap": 0.25,
                "batch_size": 1,
                "enable_denoise": False,
            },
        }
        sep = Separator(**kwargs)

        # Force the execution provider list when asked (DirectML test).
        #
        # audio-separator only enables DirectML when use_directml=True AND the
        # torch_directml package is installed, because it also wants a torch
        # device. MDX-Net is pure ONNX, so the ONNX provider is all that matters
        # and we can skip the torch_directml dependency by overriding the
        # provider list here. This must happen before load_model, which is where
        # the InferenceSession gets built.
        if providers is not None:
            sep.onnx_execution_provider = providers

        load_start = time.monotonic()
        sep.load_model(model_filename=model)
        load_elapsed = time.monotonic() - load_start

        start = time.monotonic()
        sep.separate(str(input_path))
        elapsed = time.monotonic() - start
        return {"ok": True, "elapsed": elapsed, "load": load_elapsed}
    except Exception as err:  # noqa: BLE001 - benchmark should report, not crash
        return {"ok": False, "error": f"{type(err).__name__}: {err}"[:400], "elapsed": 0.0}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--segment", type=int, default=7,
                        help="demucs segment length in seconds; lower uses less memory")
    parser.add_argument("--model-dir", default=".cache/separator-models")
    parser.add_argument("--mdx-model", default="UVR-MDX-NET-Voc_FT.onnx")
    parser.add_argument("--only", default="", help="run one of: demucs, mdx, directml")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"input not found: {input_path}")
        return 1

    set_threads(args.threads)
    report_cpu(args.threads)

    dur = audio_seconds(input_path)
    section(f"benchmark on {input_path.name} ({dur:.1f}s of audio)")

    model_dir = Path(args.model_dir).resolve()
    results: list[tuple[str, dict]] = []

    want = args.only.strip().lower()

    if want in ("", "demucs"):
        print(f"running demucs htdemucs (segment={args.segment}s, threads={args.threads}) ...",
              flush=True)
        results.append((f"demucs htdemucs seg={args.segment}",
                        bench_demucs(input_path, args.threads, args.segment, "htdemucs")))

    if want in ("", "mdx"):
        print(f"running audio-separator {args.mdx_model} on CPU ...", flush=True)
        results.append((f"mdx {args.mdx_model} CPU",
                        bench_audio_separator(input_path, args.threads, args.mdx_model,
                                              model_dir, None)))

    if want in ("", "directml"):
        try:
            import onnxruntime as ort
            providers = ort.get_available_providers()
        except ImportError:
            providers = []
        if "DmlExecutionProvider" in providers:
            print(f"running audio-separator {args.mdx_model} on DirectML ...", flush=True)
            results.append((f"mdx {args.mdx_model} DirectML",
                            bench_audio_separator(input_path, args.threads, args.mdx_model,
                                                  model_dir,
                                                  ["DmlExecutionProvider", "CPUExecutionProvider"])))
        else:
            results.append(("mdx DirectML", {
                "ok": False,
                "error": "DmlExecutionProvider not available; install onnxruntime-directml",
                "elapsed": 0.0,
            }))

    section("results")
    summary = []
    for label, res in results:
        if res.get("ok"):
            ratio = res["elapsed"] / dur if dur else 0.0
            load = f" (model load {res['load']:.0f}s)" if res.get("load") else ""
            print(f"  {label:<42} {res['elapsed']:7.1f}s  {ratio:5.1f}x realtime{load}")
            summary.append({"backend": label, "seconds": res["elapsed"], "ratio": ratio})
        else:
            print(f"  {label:<42} FAILED  {res.get('error', '')}")
            summary.append({"backend": label, "error": res.get("error", "")})

    if dur:
        section("extrapolated to a 113-minute film")
        for s in summary:
            if "ratio" in s:
                hours = s["ratio"] * 113 * 60 / 3600
                print(f"  {s['backend']:<42} {hours:5.1f} hours")

    print("\nBENCH_JSON " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
