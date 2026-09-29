#!/usr/bin/env python3
"""Voice embeddings + agglomerative clustering for diarize-check.

Reads segments.json, encodes eligible lines from the dialogue stem with
SpeechBrain ECAPA-TDNN on CPU, then clusters with cosine-distance
agglomerative clustering. Cluster count is chosen by silhouette over a
threshold grid. Prints a JSON document (and REDUB progress events).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
MIN_SECONDS = 1.0
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def emit(event: str, **fields) -> None:
    print("REDUB " + json.dumps({"event": event, **fields}), flush=True)


def load_encoder():
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        from speechbrain.pretrained import EncoderClassifier  # type: ignore
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    emit("info", msg="loading speechbrain/spkrec-ecapa-voxceleb")
    kwargs = {
        "source": "speechbrain/spkrec-ecapa-voxceleb",
        "run_opts": {"device": "cpu"},
        "savedir": str(Path(os.environ.get("REDUB_EMBED_CACHE", Path.home() / ".cache" / "redub-ecapa"))),
    }
    try:
        from speechbrain.utils.fetching import LocalStrategy

        kwargs["local_strategy"] = LocalStrategy.COPY
    except Exception:
        pass
    return EncoderClassifier.from_hparams(**kwargs)


def ffmpeg_slice(ffmpeg: str, src: str, start: float, duration: float, dest: str) -> None:
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{max(0.08, duration):.3f}",
        "-i",
        src,
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        dest,
    ]
    subprocess.run(cmd, check=True)


def encode_wav(classifier, path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    import torch

    tensor = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"expected {SAMPLE_RATE} Hz, got {sr}")
    with torch.no_grad():
        emb = classifier.encode_batch(tensor)
    vec = emb.squeeze().cpu().numpy().astype(np.float64)
    n = np.linalg.norm(vec)
    if n > 0:
        vec = vec / n
    return vec


def pick_threshold(X: np.ndarray) -> tuple[float, float, np.ndarray]:
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    best_t = 0.40
    best_s = -1.0
    best_labels = np.zeros(len(X), dtype=int)
    if len(X) < 3:
        return best_t, best_s, best_labels

    for t in THRESHOLDS:
        model = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=t,
            metric="cosine",
            linkage="average",
        )
        labels = model.fit_predict(X)
        n = len(set(labels.tolist()))
        if n < 2 or n >= len(X):
            continue
        score = float(silhouette_score(X, labels, metric="cosine"))
        if score > best_s:
            best_t, best_s, best_labels = t, score, labels
    if best_s < 0:
        model = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=0.40,
            metric="cosine",
            linkage="average",
        )
        best_labels = model.fit_predict(X)
        best_t = 0.40
    return best_t, best_s, best_labels


def eligible(seg: dict, all_kinds: bool) -> tuple[bool, str]:
    kind = (seg.get("kind") or "speech").strip()
    if not all_kinds and kind in ("nonverbal", "group"):
        return False, kind
    dur = float(seg.get("end", 0)) - float(seg.get("start", 0))
    if dur < MIN_SECONDS:
        return False, "short"
    if not (seg.get("text_original") or "").strip():
        return False, "empty"
    return True, ""


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dialogue", required=True)
    p.add_argument("--segments", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--all-kinds", action="store_true")
    args = p.parse_args()

    segments = json.loads(Path(args.segments).read_text(encoding="utf-8"))
    classifier = load_encoder()
    tmp = tempfile.mkdtemp(prefix="redub-embed-")
    rows = []
    skipped = []
    vectors = []

    try:
        for i, seg in enumerate(segments):
            ok, reason = eligible(seg, args.all_kinds)
            if not ok:
                skipped.append({"id": seg["id"], "reason": reason})
                continue
            wav_path = os.path.join(tmp, f"{seg['id']}.wav")
            try:
                ffmpeg_slice(
                    args.ffmpeg,
                    args.dialogue,
                    float(seg["start"]),
                    float(seg["end"]) - float(seg["start"]),
                    wav_path,
                )
                vec = encode_wav(classifier, wav_path)
            except Exception as err:
                skipped.append({"id": seg["id"], "reason": str(err)[:200]})
                continue
            rows.append(
                {
                    "id": seg["id"],
                    "alibaba": seg.get("diarized_speaker") or seg.get("speaker") or "UNKNOWN",
                    "start": seg["start"],
                    "end": seg["end"],
                    "seconds": round(float(seg["end"]) - float(seg["start"]), 3),
                }
            )
            vectors.append(vec)
            if (len(rows) % 10) == 0:
                emit("progress", done=len(rows), total=len(segments), skipped=len(skipped))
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
        "threshold": None,
        "silhouette": None,
        "clusterCount": 0,
        "assignments": [],
        "skipped": skipped,
    }

    if vectors:
        X = np.stack(vectors)
        threshold, silhouette, labels = pick_threshold(X)
        result["threshold"] = threshold
        result["silhouette"] = None if silhouette < 0 else round(silhouette, 4)
        result["clusterCount"] = int(len(set(labels.tolist())))
        for row, lab in zip(rows, labels):
            row["cluster"] = f"cluster_{int(lab)}"
            result["assignments"].append(row)
        emit(
            "info",
            msg="clustered",
            clusters=result["clusterCount"],
            threshold=threshold,
            silhouette=result["silhouette"],
            embedded=len(rows),
        )

    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    emit("done", path=args.out, clusters=result["clusterCount"], embedded=len(rows), skipped=len(skipped))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
