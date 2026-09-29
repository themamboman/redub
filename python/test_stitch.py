#!/usr/bin/env python3
"""
Test the chunk planning and crossfade stitch in isolation.

Uses an identity "separation": each chunk's stem is just the corresponding slice
of the input. Under that substitution the stitch must reconstruct the input
exactly, which isolates the overlap-add arithmetic from anything the separator
does. A crossfade that summed to anything other than unity, an off-by-one in the
chunk boundaries, or a dropped or duplicated region would all break this even
though the audio might still sound plausible.

Run:
  python\\.venv\\Scripts\\python python\\test_stitch.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from separate import _stitch_chunks, chunk_stem_paths, plan_chunks  # noqa: E402

SR = 44100
CHANNELS = 2

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "pass" if condition else "FAIL"
    print(f"  [{status}] {name}" + (f"  {detail}" if detail else ""))
    if not condition:
        failures.append(name)


def snr_db(reference: np.ndarray, other: np.ndarray) -> float:
    n = min(len(reference), len(other))
    a = reference[:n].astype(np.float64).ravel()
    b = other[:n].astype(np.float64).ravel()
    diff = np.sqrt(np.mean((a - b) ** 2))
    ref = np.sqrt(np.mean(a**2))
    if diff == 0:
        return float("inf")
    return 20.0 * float(np.log10(ref / diff))


def test_plan_covers_input() -> None:
    print("\nplan_chunks")

    chunks = plan_chunks(1000, hop=100, crossfade=10)
    check("starts at zero", chunks[0][0] == 0, str(chunks[0]))
    check("ends at total", chunks[-1][1] == 1000, str(chunks[-1]))

    # Interior chunks must overlap by exactly the crossfade, or the stitch would
    # be blending regions that do not correspond to the same samples.
    overlaps = {chunks[i][1] - chunks[i + 1][0] for i in range(len(chunks) - 2)}
    check("interior overlap equals crossfade", overlaps in ({10}, set()), str(overlaps))

    # No gaps: each chunk must start no later than the previous one ended.
    gaps = [chunks[i + 1][0] - chunks[i][1] for i in range(len(chunks) - 1)]
    check("no gaps between chunks", all(g <= 0 for g in gaps), f"max gap {max(gaps)}")

    # A trailing sliver shorter than the crossfade cannot be stitched, so it must
    # be folded into the previous chunk instead of left as its own.
    tail = plan_chunks(205, hop=100, crossfade=10)
    check("short final chunk folded in",
          all((e - s) >= 2 * 10 for s, e in tail),
          str(tail))
    check("folded plan still ends at total", tail[-1][1] == 205, str(tail[-1]))

    single = plan_chunks(50, hop=100, crossfade=10)
    check("input shorter than one chunk gives one chunk",
          single == [(0, 50)], str(single))


def test_identity_reconstruction(total_seconds: float, chunk_seconds: float,
                                 crossfade_seconds: float, label: str) -> None:
    """Stitching identity chunks must return the original signal."""
    total = int(total_seconds * SR)
    hop = int(chunk_seconds * SR)
    crossfade = int(crossfade_seconds * SR)

    rng = np.random.default_rng(1234)
    # Noise plus a sweep: noise catches misalignment, and a continuous tone makes
    # any discontinuity at a seam obvious.
    t = np.arange(total) / SR
    sweep = np.sin(2 * np.pi * (200 + 400 * t) * t).astype(np.float32)
    signal = (0.4 * rng.standard_normal((total, CHANNELS)).astype(np.float32)
              + 0.5 * sweep[:, None])

    chunks = plan_chunks(total, hop, crossfade)
    work = Path(tempfile.mkdtemp(prefix="redub-stitch-test-"))
    try:
        for index, (start, end) in enumerate(chunks):
            for path in chunk_stem_paths(work, index).values():
                sf.write(str(path), signal[start:end], SR, subtype="FLOAT")

        out_d = work / "d.wav"
        out_b = work / "b.wav"
        _stitch_chunks(work, chunks, crossfade, SR, CHANNELS, out_d, out_b)

        got, _ = sf.read(str(out_d), dtype="float32", always_2d=True)

        print(f"\n{label}: {total_seconds}s, {len(chunks)} chunk(s), "
              f"hop {chunk_seconds}s, crossfade {crossfade_seconds}s")
        check("length preserved", len(got) == total, f"{len(got)} vs {total}")

        snr = snr_db(signal, got)
        # float32 round-tripping through the ramp arithmetic loses a little
        # precision, so this is "exact" rather than bit-identical.
        check("reconstructs the input", snr > 100,
              "bit-identical" if snr == float("inf") else f"{snr:.1f} dB SNR")

        # A bad crossfade shows up locally even when the overall figure looks
        # acceptable, so check each seam window on its own.
        worst = float("inf")
        for i in range(len(chunks) - 1):
            seam = chunks[i + 1][0] + crossfade // 2
            lo, hi = max(0, seam - SR), min(total, seam + SR)
            worst = min(worst, snr_db(signal[lo:hi], got[lo:hi]))
        if len(chunks) > 1:
            check("every seam window reconstructs", worst > 100,
                  "bit-identical" if worst == float("inf") else f"worst {worst:.1f} dB")

        # Peak error is the clearest signal of a level bump at a seam.
        peak = float(np.max(np.abs(signal[:len(got)] - got)))
        check("no level bump at seams", peak < 1e-4, f"peak error {peak:.2e}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    print("chunk stitch tests")
    test_plan_covers_input()

    # Several shapes, including one where the final chunk gets folded in and one
    # short enough to need no chunking at all.
    test_identity_reconstruction(10.0, 3.0, 0.5, "even split")
    test_identity_reconstruction(10.0, 2.5, 1.0, "long crossfade")
    test_identity_reconstruction(7.3, 2.0, 0.25, "ragged tail")
    test_identity_reconstruction(1.0, 5.0, 0.5, "single chunk")

    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
