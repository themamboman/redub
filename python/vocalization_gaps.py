#!/usr/bin/env python3
"""Find energy in the dialogue stem that ASR did not segment.

Used at mix time to pass shouts/kiai the recognizer skipped through to the
dub track. Prints a JSON list of {start, end} spans.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stem_check import load_segments, rms, speech_mask  # noqa: E402


def find_gaps(
    dialogue: np.ndarray,
    sr: int,
    segments: list[dict],
    min_seconds: float = 0.15,
    threshold_ratio: float = 0.35,
    hop_seconds: float = 0.02,
) -> list[dict]:
    n = len(dialogue)
    covered = speech_mask(n, sr, segments, pad_seconds=0.04)
    hop = max(1, int(hop_seconds * sr))
    min_frames = max(1, int(min_seconds / hop_seconds))

    speech_rms = rms(dialogue[covered]) if covered.any() else rms(dialogue)
    thresh = speech_rms * threshold_ratio
    if thresh <= 1e-6:
        return []

    active: list[bool] = []
    for i in range(0, n, hop):
        block = dialogue[i : i + hop]
        active.append(rms(block) >= thresh)

    spans: list[dict] = []
    start = None
    for i, on in enumerate(active):
        t = i * hop_seconds
        in_asr = bool(covered[min(i * hop, n - 1)])
        if on and not in_asr:
            if start is None:
                start = t
        else:
            if start is not None:
                end = t
                if end - start >= min_seconds:
                    spans.append({"start": round(start, 3), "end": round(end, 3)})
                start = None
    if start is not None:
        end = n / sr
        if end - start >= min_seconds:
            spans.append({"start": round(start, 3), "end": round(end, 3)})

    # Merge neighbours closer than one hop window.
    merged: list[dict] = []
    for span in spans:
        if merged and span["start"] <= merged[-1]["end"] + hop_seconds * 2:
            merged[-1]["end"] = span["end"]
        else:
            merged.append(dict(span))
    return [s for s in merged if s["end"] - s["start"] >= min_seconds]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dialogue", required=True)
    parser.add_argument("--segments", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--min-ms", type=float, default=150)
    parser.add_argument("--threshold-ratio", type=float, default=0.35)
    args = parser.parse_args()

    data, sr = sf.read(args.dialogue, dtype="float32", always_2d=True)
    segments = load_segments(Path(args.segments))
    spans = find_gaps(
        data,
        sr,
        segments,
        min_seconds=args.min_ms / 1000.0,
        threshold_ratio=args.threshold_ratio,
    )
    payload = {"spans": spans, "count": len(spans)}
    text = json.dumps(payload)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
