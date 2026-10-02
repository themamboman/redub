#!/usr/bin/env python3
"""Per-segment voice gender from the dialogue stem with a pretrained classifier.

Runs JaesungHuh/voice-gender-classifier (ECAPA-TDNN, VoxCeleb2) on CPU in the
speaker-embedding venv. Segments shorter than --min-seconds or below
--min-confidence get label null; the caller decides what they inherit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

MODEL_ID = "JaesungHuh/voice-gender-classifier"
SAMPLE_RATE = 16000
WINDOW_SECONDS = 4.0
WINDOW_MIN_SEGMENT_SECONDS = 8.0


def emit(event: str, **fields) -> None:
    print("REDUB " + json.dumps({"event": event, **fields}), flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dialogue", required=True)
    p.add_argument("--segments", required=True, help="JSON list of {id, start, end}")
    p.add_argument("--out", required=True)
    p.add_argument("--min-seconds", type=float, default=1.0)
    p.add_argument("--min-confidence", type=float, default=0.7)
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    import torch
    import torchaudio.functional as AF

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ecapa_gender import ECAPA_gender, PRED_TO_GENDER

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    emit("info", msg="loading gender classifier", model=MODEL_ID)
    model = ECAPA_gender.from_pretrained(MODEL_ID)
    model.eval()

    segments = json.loads(Path(args.segments).read_text(encoding="utf-8"))
    info = sf.info(args.dialogue)
    sr = info.samplerate

    def p_female(wave: np.ndarray) -> float:
        with torch.no_grad():
            logits = model(torch.from_numpy(wave).unsqueeze(0))
            return float(torch.softmax(logits, dim=1)[0, 1])

    results = []
    for i, seg in enumerate(segments):
        start, end = float(seg["start"]), float(seg["end"])
        dur = end - start
        row = {"id": seg["id"], "start": start, "end": end, "seconds": round(dur, 3),
               "label": None, "pFemale": None, "reason": ""}
        if dur < args.min_seconds:
            row["reason"] = "too-short"
            results.append(row)
            continue
        data, _ = sf.read(args.dialogue, start=int(start * sr), stop=int(end * sr),
                          dtype="float32", always_2d=True)
        mono = torch.from_numpy(data.mean(axis=1))
        wave = AF.resample(mono, sr, SAMPLE_RATE).numpy().astype(np.float32)
        if wave.size < SAMPLE_RATE * 0.5 or float(np.sqrt(np.mean(wave**2))) < 1e-4:
            row["reason"] = "silent"
            results.append(row)
            continue
        pf = p_female(wave)
        row["pFemale"] = round(pf, 4)
        conf = max(pf, 1.0 - pf)
        if conf >= args.min_confidence:
            row["label"] = PRED_TO_GENDER[int(pf >= 0.5)]
        else:
            row["reason"] = "low-confidence"
        if dur >= WINDOW_MIN_SEGMENT_SECONDS:
            hop = int(WINDOW_SECONDS * SAMPLE_RATE)
            votes = [p_female(wave[s : s + hop]) >= 0.5
                     for s in range(0, len(wave) - hop + 1, hop)]
            if votes:
                row["windowFemaleShare"] = round(sum(votes) / len(votes), 3)
        results.append(row)
        if (i + 1) % 25 == 0 or i + 1 == len(segments):
            emit("progress", done=i + 1, total=len(segments))

    out = {
        "model": MODEL_ID,
        "minSeconds": args.min_seconds,
        "minConfidence": args.min_confidence,
        "segments": results,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    emit("done", path=args.out, classified=sum(1 for r in results if r["label"]), total=len(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
