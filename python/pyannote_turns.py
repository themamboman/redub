#!/usr/bin/env python3
"""Run pyannote speaker diarization and write exclusive turns as JSON."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def emit(event: str, **fields) -> None:
    print("REDUB " + json.dumps({"event": event, **fields}), flush=True)


def token() -> str | None:
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(key, "").strip()
        if v:
            return v
    return None


def iter_turns(output):
    exclusive = getattr(output, "exclusive_speaker_diarization", None)
    if exclusive is not None:
        try:
            for turn, speaker in exclusive:
                yield float(turn.start), float(turn.end), str(speaker)
            return
        except TypeError:
            pass
        if hasattr(exclusive, "itertracks"):
            for turn, _, speaker in exclusive.itertracks(yield_label=True):
                yield float(turn.start), float(turn.end), str(speaker)
            return
    annotation = getattr(output, "speaker_diarization", output)
    if hasattr(annotation, "itertracks"):
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            yield float(turn.start), float(turn.end), str(speaker)
        return
    raise RuntimeError("unrecognised pyannote output")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--audio", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="pyannote-community/speaker-diarization-community-1")
    args = p.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    emit("info", msg="loading pyannote", model=args.model)
    try:
        from pyannote.audio import Pipeline
    except ImportError as err:
        emit("error", message="pyannote.audio is not installed.", hint="pip install pyannote.audio in python/.venv-embed or a dedicated venv")
        print(str(err), file=sys.stderr)
        return 1

    kwargs = {"token": token()} if token() else {}
    try:
        pipeline = Pipeline.from_pretrained(args.model, **kwargs)
    except TypeError:
        pipeline = Pipeline.from_pretrained(args.model, use_auth_token=token())

    import torch

    if hasattr(pipeline, "to"):
        pipeline.to(torch.device("cpu"))

    emit("info", msg="running pyannote (CPU)")
    output = pipeline(args.audio)
    turns = []
    speakers = set()
    for start, end, speaker in iter_turns(output):
        if end <= start:
            continue
        turns.append({"start": round(start, 3), "end": round(end, 3), "speaker": speaker})
        speakers.add(speaker)
    turns.sort(key=lambda t: (t["start"], t["end"]))
    result = {
        "model": args.model,
        "audio": args.audio,
        "speakers": sorted(speakers),
        "turns": turns,
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    emit("done", path=args.out, turns=len(turns), speakers=len(speakers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
