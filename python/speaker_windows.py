#!/usr/bin/env python3
"""Intra-line ECAPA windows for diarize-diagnose.

For each segment longer than 2s, embed 1.5s slices (0.75s hop) and record
cosine distance between adjacent windows. Prints REDUB progress events.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from speaker_embed import SAMPLE_RATE, encode_wav, ffmpeg_slice, load_encoder

MIN_SECONDS = 2.0
WINDOW = 1.5
HOP = 0.75
MIN_WINDOW = 1.0
DISTANCE = 0.4


def emit(event: str, **fields) -> None:
    print("REDUB " + json.dumps({"event": event, **fields}), flush=True)


def windows(duration: float, size: float, hop: float, min_size: float) -> list[tuple[float, float]]:
    if duration < min_size or size <= 0 or hop <= 0:
        return []
    out: list[tuple[float, float]] = []
    t = 0.0
    while t < duration - 1e-9:
        end = min(duration, t + size)
        if end - t + 1e-9 < min_size:
            break
        out.append((t, end))
        if end >= duration - 1e-9:
            break
        t += hop
    return out


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - np.dot(a, b))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dialogue", required=True)
    p.add_argument("--segments", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    args = p.parse_args()

    segments = json.loads(Path(args.segments).read_text(encoding="utf-8"))
    long_segs = [s for s in segments if float(s.get("end", 0)) - float(s.get("start", 0)) > MIN_SECONDS]
    classifier = load_encoder()
    tmp = tempfile.mkdtemp(prefix="redub-win-")
    scanned = []
    flagged = []
    insufficient = []

    try:
        for i, seg in enumerate(long_segs):
            dur = float(seg["end"]) - float(seg["start"])
            wins = windows(dur, WINDOW, HOP, MIN_WINDOW)
            if len(wins) < 2:
                insufficient.append({"id": seg["id"], "seconds": round(dur, 3), "windows": len(wins)})
                continue
            vecs = []
            win_rows = []
            ok = True
            for wi, (rel_s, rel_e) in enumerate(wins):
                wav_path = os.path.join(tmp, f"{seg['id']}-{wi}.wav")
                try:
                    ffmpeg_slice(
                        args.ffmpeg,
                        args.dialogue,
                        float(seg["start"]) + rel_s,
                        rel_e - rel_s,
                        wav_path,
                    )
                    vec = encode_wav(classifier, wav_path)
                except Exception as err:
                    insufficient.append({"id": seg["id"], "reason": str(err)[:200]})
                    ok = False
                    break
                vecs.append(vec)
                win_rows.append({"start": round(rel_s, 3), "end": round(rel_e, 3)})
            if not ok:
                continue
            dists = [round(cosine_distance(vecs[j], vecs[j + 1]), 4) for j in range(len(vecs) - 1)]
            max_d = max(dists) if dists else 0.0
            at = int(np.argmax(dists)) if dists else 0
            row = {
                "id": seg["id"],
                "speaker": seg.get("speaker") or "",
                "diarized_speaker": seg.get("diarized_speaker") or "",
                "start": seg["start"],
                "end": seg["end"],
                "seconds": round(dur, 3),
                "windows": win_rows,
                "adjacentDistances": dists,
                "maxAdjacent": max_d,
                "maxAt": at,
            }
            scanned.append(row)
            if max_d > DISTANCE:
                flagged.append(row)
            if ((i + 1) % 5) == 0:
                emit("progress", done=i + 1, total=len(long_segs), flagged=len(flagged))
    finally:
        for name in os.listdir(tmp):
            try:
                os.remove(os.path.join(tmp, name))
            except OSError:
                pass
        try:
            os.rmdir(tmp)
        except OSError:
            pass

    result = {
        "model": "speechbrain/spkrec-ecapa-voxceleb",
        "minSeconds": MIN_SECONDS,
        "windowSeconds": WINDOW,
        "hopSeconds": HOP,
        "distanceThreshold": DISTANCE,
        "scanned": scanned,
        "flagged": flagged,
        "insufficientWindows": insufficient,
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    emit(
        "done",
        path=args.out,
        scanned=len(scanned),
        flagged=len(flagged),
        insufficient=len(insufficient),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
