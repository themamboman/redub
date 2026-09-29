#!/usr/bin/env python3
"""
Test that the chunk cache resumes safely from a damaged state.

The resume cache is only trustworthy if a half-written file can never be mistaken
for a finished one. Three cases matter, and all three must produce output
bit-identical to an uninterrupted run:

  missing    a chunk's stems are absent, the ordinary resume case
  truncated  a chunk file exists but was cut short, as a crash mid-write would do
  stray      a leftover .partial.wav from a write that never completed

Runs separate.py directly with --keep-chunks so no config file is touched.

Usage:
  python\\.venv\\Scripts\\python python\\test_resume.py --input .tmp\\clip90.wav
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'pass' if condition else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not condition:
        failures.append(name)


def run(input_path: Path, out_dir: Path, chunk_seconds: int, model: str,
        model_dir: Path, device: str) -> dict:
    """Run separate.py, returning the parsed REDUB events."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", str(HERE / "separate.py"),
        "--input", str(input_path),
        "--out-dialogue", str(out_dir / "dialogue.wav"),
        "--out-background", str(out_dir / "background.wav"),
        "--backend", "audio-separator",
        "--model", model,
        "--model-dir", str(model_dir),
        "--device", device,
        "--chunk-seconds", str(chunk_seconds),
        "--chunk-dir", str(out_dir / ".chunks"),
        "--keep-chunks",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"separate.py failed:\n{proc.stdout[-1200:]}\n{proc.stderr[-1200:]}")

    import json
    events = []
    for line in proc.stdout.splitlines():
        if line.startswith("REDUB "):
            events.append(json.loads(line[6:]))
    return {"events": events, "stdout": proc.stdout}


def reused_count(result: dict) -> int:
    for ev in result["events"]:
        if ev.get("event") == "done":
            return int(ev.get("reused_chunks", 0))
    return -1


def identical(a: Path, b: Path) -> tuple[bool, str]:
    x, _ = sf.read(str(a), dtype="float32", always_2d=True)
    y, _ = sf.read(str(b), dtype="float32", always_2d=True)
    if len(x) != len(y):
        return False, f"length {len(x)} vs {len(y)}"
    diff = float(np.max(np.abs(x - y)))
    return diff == 0.0, "bit-identical" if diff == 0 else f"max diff {diff:.2e}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--chunk-seconds", type=int, default=30)
    parser.add_argument("--model", default="UVR-MDX-NET-Voc_FT.onnx")
    parser.add_argument("--model-dir", default=".cache/separator-models")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default=".tmp/resume-tests")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    model_dir = Path(args.model_dir).resolve()
    root = Path(args.out_dir).resolve()
    shutil.rmtree(root, ignore_errors=True)

    print(f"input  {input_path.name}")
    print(f"chunks {args.chunk_seconds}s\n")

    print("baseline: uninterrupted run")
    base = root / "base"
    base_result = run(input_path, base, args.chunk_seconds, args.model, model_dir, args.device)
    chunk_files = sorted((base / ".chunks").glob("chunk_*.wav"))
    check("baseline separated no chunks from cache", reused_count(base_result) == 0)
    check("baseline kept its chunk stems", len(chunk_files) >= 4, f"{len(chunk_files)} files")
    total_chunks = len({p.name.split("_")[1] for p in chunk_files})

    scenarios: list[tuple[str, callable]] = []

    def make_missing(work: Path) -> int:
        """Delete one chunk's stems outright."""
        for stem in ("dialogue", "background"):
            (work / ".chunks" / f"chunk_0001_{stem}.wav").unlink()
        return total_chunks - 1

    def make_truncated(work: Path) -> int:
        """Cut a chunk file short, as a crash mid-write would."""
        target = work / ".chunks" / "chunk_0001_dialogue.wav"
        original = target.stat().st_size
        with open(target, "r+b") as fh:
            fh.truncate(original // 2)
        return total_chunks - 1

    def make_stray(work: Path) -> int:
        """Leave a stray temp file from a write that never completed."""
        stray = work / ".chunks" / "chunk_0002_dialogue.wav.partial.wav"
        stray.write_bytes(b"RIFF\x00\x00\x00\x00WAVEjunk-not-a-real-wav")
        return total_chunks  # nothing real is missing, so all chunks reuse

    scenarios = [
        ("missing chunk", make_missing),
        ("truncated chunk", make_truncated),
        ("stray temp file", make_stray),
    ]

    for label, damage in scenarios:
        print(f"\n{label}")
        work = root / label.replace(" ", "-")
        shutil.copytree(base, work)
        # Remove the assembled stems so the rerun has to rebuild them.
        (work / "dialogue.wav").unlink()
        (work / "background.wav").unlink()
        expected_reuse = damage(work)

        result = run(input_path, work, args.chunk_seconds, args.model, model_dir, args.device)

        got_reuse = reused_count(result)
        check("reused only the intact chunks", got_reuse == expected_reuse,
              f"reused {got_reuse}, expected {expected_reuse} of {total_chunks}")

        for stem in ("dialogue", "background"):
            ok, detail = identical(base / f"{stem}.wav", work / f"{stem}.wav")
            check(f"{stem} matches the uninterrupted run", ok, detail)

        leftover = list((work / ".chunks").glob("*.partial.wav"))
        check("no temp files left behind", not leftover,
              ", ".join(p.name for p in leftover) if leftover else "clean")

    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
