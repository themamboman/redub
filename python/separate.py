#!/usr/bin/env python3
"""
Stage 3 helper: split an audio file into a dialogue (vocal) stem and a
background (music + effects) stem.

Backends:
  audio-separator  MDX-Net or BS-RoFormer via ONNX Runtime. Default.
  demucs           htdemucs --two-stems=vocals. CPU fallback.

Acceleration
------------
On Windows, ONNX models run through the DirectML execution provider when it is
available. Measured on this project's reference machine (i7-2600, no AVX2,
Radeon R9 270X 4 GB):

  MDX-Net UVR-MDX-NET-Voc_FT   CPU       2.58x realtime
  MDX-Net UVR-MDX-NET-Voc_FT   DirectML  0.43x realtime

DirectML output was verified against the CPU reference at 79.9 dB SNR on the
vocal stem and 93.9 dB on the background stem, so the speedup is not paid for in
quality. See verify_dml.py.

Long inputs are processed in chunks sized from the GPU's VRAM, with an
overlap-and-crossfade stitch so no clicks or seams appear at boundaries. If a
chunk fails on DirectML, that chunk is retried on CPU and the fallback is
reported rather than failing the whole stage.

Node parses stdout lines beginning with "REDUB " as JSON progress events.

Usage:
  separate.py --input audio.wav --out-dialogue dialogue.wav \
              --out-background background.wav \
              [--backend audio-separator|demucs] [--model NAME] \
              [--device auto|directml|cpu] [--chunk-seconds N] [--crossfade N]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hw  # noqa: E402

CPU_PROVIDERS = ["CPUExecutionProvider"]
DML_PROVIDERS = ["DmlExecutionProvider", "CPUExecutionProvider"]

# Suffix for in-progress chunk writes. Deliberately ends in .wav so a stray temp
# file is still matched by the chunk_*.wav cleanup glob.
PARTIAL_SUFFIX = ".partial.wav"


def event(kind: str, **fields: object) -> None:
    """Emit a progress event for the Node side."""
    sys.stdout.write("REDUB " + json.dumps({"event": kind, **fields}) + "\n")
    sys.stdout.flush()


def fail(message: str, hint: str | None = None) -> None:
    event("error", message=message, hint=hint)
    sys.exit(1)


def to_wav(src: Path, dest: Path, sample_rate: int) -> None:
    """
    Normalize a stem to 16-bit PCM WAV at the target rate.

    ffmpeg is used rather than soundfile because the Node side prepends the
    correct ffmpeg to PATH, so this picks up the same build Node uses.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        fail(
            "ffmpeg was not found on PATH inside the Python process.",
            "Node should prepend it. Run `redub doctor` to diagnose.",
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(src),
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        fail(f"ffmpeg failed converting {src.name}: {proc.stderr.strip()[-500:]}")


def pick(paths: list[Path], *keywords: str) -> Path | None:
    """Find the first output file whose name contains any of the keywords."""
    for kw in keywords:
        for p in paths:
            if kw.lower() in p.name.lower():
                return p
    return None


def pick_stem(paths: list[Path], positives: tuple[str, ...], negatives: tuple[str, ...]) -> Path | None:
    """Match a stem name without letting 'no_vocals' count as 'vocals'."""
    for p in paths:
        name = p.name.lower()
        if any(n in name for n in negatives):
            continue
        if any(pos in name for pos in positives):
            return p
    return None


def classify_outputs(produced: list[str], work: Path) -> tuple[Path, Path]:
    """Map audio-separator output names to (vocals, background) paths."""
    outputs: list[Path] = []
    for name in produced:
        p = Path(name)
        outputs.append(p if p.is_absolute() else work / p)
    if not outputs:
        outputs = sorted(work.glob("*.wav"))

    # Parenthesized UVR names first: `foo_(Vocals)_model.wav`.
    vocals = pick_stem(outputs, ("(vocals)",), ("(instrumental)", "(other)", "no_vocals"))
    background = pick_stem(outputs, ("(instrumental)", "(other)"), ("(vocals)",))
    if vocals is None:
        vocals = pick_stem(outputs, ("vocals",), ("instrumental", "no_vocals", "accompaniment", "(other)"))
    if background is None:
        background = pick_stem(
            outputs, ("instrumental", "no_vocals", "accompaniment", "(other)"), ("(vocals)",)
        )
    if vocals is None or background is None or vocals.resolve() == background.resolve():
        fail("Could not identify the vocal and background stems among: "
             + ", ".join(p.name for p in outputs))
    return vocals, background  # type: ignore[return-value]


def mdx_thresholds(sep: object) -> tuple[float, float, float]:
    """normalization_threshold, amplification_threshold, compensate."""
    max_peak = float(getattr(sep, "normalization_threshold", 1.0))
    min_peak = float(getattr(sep, "amplification_threshold", 0.0))
    instance = getattr(sep, "model_instance", None)
    compensate = float(getattr(instance, "compensate", 1.0) or 1.0)
    return max_peak, min_peak, compensate


def uses_mdx_peak(model: str) -> bool:
    """True when audio-separator will `demix(mix) * peak` (classic MDX ONNX)."""
    name = model.lower()
    if name.endswith((".ckpt", ".pth")):
        return False
    if "roformer" in name or "mdx23c" in name:
        return False
    return True


def recover_stems(
    mix,
    primary_path: Path,
    mix_peak: float,
    max_peak: float,
    min_peak: float,
    compensate: float,
    mdx_peak: bool,
):
    """
    Rebuild both stems from the vocal file and the original mix.

    Always `background = mix - vocals * compensate`. For classic MDX ONNX
    models, also undo `source = demix * peak` on the vocal file. MDXC /
    RoFormer already write vocals at mix scale, so those are used as-is
    with compensate=1.
    """
    import soundfile as sf
    from stem_check import instrumental_from_mix, vocals_from_primary

    primary, _ = sf.read(str(primary_path), dtype="float32", always_2d=True)
    primary = fit_length(primary, len(mix), mix.shape[1])
    if mdx_peak:
        vocals = vocals_from_primary(primary, mix_peak, max_peak, min_peak)
        bg_compensate = compensate
    else:
        vocals = primary
        bg_compensate = 1.0
    background = instrumental_from_mix(mix, vocals, bg_compensate)
    return vocals, background


def recover_mdx_stems(
    mix,
    primary_path: Path,
    mix_peak: float,
    max_peak: float,
    min_peak: float,
    compensate: float,
):
    """
    Rebuild both stems from the library's vocal file and the original mix.

    mdx_separator.separate does `source = demix(mix) * peak` and then
    `secondary = mix.T - primary * compensate`. `peak` is captured *before*
    normalize(), and `mix` afterwards. When the file peaks below the normalize
    threshold (typical for film: st2 is 0.28), normalize is a no-op, so the
    vocals are written too quiet by factor `peak` and the instrumental is
    almost the original mix. Dividing the vocal file by (normalize_scale * peak)
    restores demix() output; the instrumental is mix - vocals * compensate.
    """
    import soundfile as sf
    from stem_check import instrumental_from_mix, vocals_from_primary

    primary, _ = sf.read(str(primary_path), dtype="float32", always_2d=True)
    primary = fit_length(primary, len(mix), mix.shape[1])
    vocals = vocals_from_primary(primary, mix_peak, max_peak, min_peak)
    background = instrumental_from_mix(mix, vocals, compensate)
    return vocals, background


# --------------------------------------------------------------------------
# audio-separator
# --------------------------------------------------------------------------

class SeparatorPool:
    """
    Lazily built Separator instances, one per execution provider.

    Model load is not free (about 5 s on DirectML, 24 s on CPU), so instances are
    created once and reused across every chunk. The CPU instance is only built if
    a chunk actually needs to fall back, to avoid paying for a model load that is
    usually not used.
    """

    def __init__(self, model: str, model_dir: Path, mdx_params: dict):
        self.model = model
        self.model_dir = model_dir
        self.mdx_params = mdx_params
        self._instances: dict[str, object] = {}

    def get(self, providers: list[str], out_dir: Path):
        key = providers[0]
        existing = self._instances.get(key)
        if existing is not None:
            existing.output_dir = str(out_dir)  # type: ignore[attr-defined]
            return existing

        from audio_separator.separator import Separator

        self.model_dir.mkdir(parents=True, exist_ok=True)
        sep = Separator(
            output_dir=str(out_dir),
            output_format="WAV",
            model_file_dir=str(self.model_dir),
            mdx_params=dict(self.mdx_params),
            # Leave audio-separator's peak normalize as a no-op for files that
            # already sit at or below full scale (threshold 1.0, amplification
            # 0.0). The library still multiplies the vocal stem by the pre-
            # normalize peak and subtracts that from the post-normalize mix,
            # which we undo in recover_mdx_stems. Disabling normalize here
            # keeps that correction a single division by peak, the same for
            # every chunk.
            normalization_threshold=1.0,
            amplification_threshold=0.0,
        )
        # audio-separator only enables DirectML when use_directml=True and the
        # torch_directml package is present, because it also wants a torch
        # device. MDX-Net is pure ONNX, so overriding the ONNX provider list is
        # sufficient and avoids that extra dependency. Must precede load_model,
        # which is where the InferenceSession is built.
        sep.onnx_execution_provider = list(providers)
        sep.load_model(model_filename=self.model)
        verify_active_provider(sep, providers)
        self._instances[key] = sep
        return sep


def verify_active_provider(sep: object, requested: list[str]) -> None:
    """
    Confirm the loaded model really is running on the provider we asked for.

    Two ways this silently degrades, both worth catching loudly because each costs
    roughly 6-8x and neither raises:

    1. audio-separator logs "No hardware acceleration could be configured,
       running in CPU mode" during construction, because its own GPU detection
       wants torch_directml. That message is expected here and is not the whole
       story, since the ONNX provider is overridden afterwards. Reading the real
       session's providers is the only way to tell the difference between that
       harmless log line and an actual fall back to CPU.
    2. MDX only builds an ONNX session when segment_size equals the model's dim_t.
       Otherwise it sets uses_pytorch_inference and runs the graph through
       onnx2torch on the CPU instead, bypassing DirectML entirely.
    """
    wanted = requested[0]
    instance = getattr(sep, "model_instance", None)

    uses_torch = getattr(instance, "uses_pytorch_inference", None)
    if uses_torch:
        event("log", level="warn",
              message="this model is running through PyTorch rather than an ONNX "
                      "session, so the GPU execution provider does not apply. "
                      "This happens when segmentSize does not match the model's "
                      "dim_t. Lower or reset separation.segmentSize to restore "
                      "GPU acceleration.")
        return

    # The session is captured in a closure rather than stored on the instance, so
    # recover it from there. Best-effort: a miss is reported, not fatal.
    session_providers: list[str] | None = None
    run = getattr(instance, "model_run", None)
    for cell in getattr(run, "__closure__", None) or ():
        try:
            candidate = cell.cell_contents
        except ValueError:
            continue
        if hasattr(candidate, "get_providers"):
            session_providers = list(candidate.get_providers())
            break

    if session_providers is None:
        event("log", message=f"could not inspect the ONNX session; requested {wanted}")
        return

    event("provider", requested=wanted, active=session_providers)

    if wanted not in session_providers:
        event("log", level="warn",
              message=f"requested {wanted} but the ONNX session is using "
                      f"{session_providers}; separation will be much slower than expected.")


def import_separator() -> None:
    try:
        import audio_separator.separator  # noqa: F401
    except ImportError as err:
        # Report the module that actually failed. audio-separator has shipped
        # undeclared transitive imports, so "not installed" is often wrong and
        # naming the real missing module saves a lot of guessing.
        fail(
            f"Could not import audio-separator: {err}",
            "pip install -r python/requirements.txt, or set "
            'separation.backend to "demucs" in config/config.json.',
        )


def separate_whole(
    input_path: Path, work: Path, pool: SeparatorPool, providers: list[str]
) -> tuple[Path, Path]:
    """
    Single-pass separation, for inputs short enough not to need chunking.

    The library's instrumental file is discarded. We keep only its vocal stem,
    undo `* peak`, and rebuild the background from the mix. See recover_mdx_stems.
    """
    import numpy as np
    import soundfile as sf

    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    sep = pool.get(providers, out_dir)
    produced = sep.separate(str(input_path))  # type: ignore[attr-defined]
    vocals_path, _discarded_bg = classify_outputs(list(produced), out_dir)

    mix, sr = sf.read(str(input_path), dtype="float32", always_2d=True)
    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    max_peak, min_peak, compensate = mdx_thresholds(sep)
    mdx_peak = uses_mdx_peak(pool.model)
    vocals, background = recover_stems(
        mix, vocals_path, peak, max_peak, min_peak, compensate, mdx_peak
    )
    out_v = work / "corrected_dialogue.wav"
    out_b = work / "corrected_background.wav"
    sf.write(str(out_v), vocals, sr, subtype="FLOAT")
    sf.write(str(out_b), background, sr, subtype="FLOAT")
    if mdx_peak:
        event("log", message=f"rebuilt instrumental as mix - vocals*{compensate:.3f} "
                             f"(undid MDX *peak={peak:.4f})")
    else:
        event("log", message="rebuilt instrumental as mix - vocals (model already at mix scale)")
    return out_v, out_b


def plan_chunks(total_frames: int, hop: int, crossfade: int) -> list[tuple[int, int]]:
    """
    Chunk boundaries as [start, end) frame pairs.

    Each chunk is hop + crossfade frames long, so consecutive chunks overlap by
    exactly `crossfade` frames. Complementary linear ramps across that overlap sum
    to unity, which reconstructs the signal without a seam.
    """
    window = hop + crossfade
    chunks: list[tuple[int, int]] = []
    start = 0
    while start < total_frames:
        end = min(total_frames, start + window)
        chunks.append((start, end))
        if end >= total_frames:
            break
        start += hop

    # A final sliver shorter than the crossfade cannot be stitched, so fold it
    # into the previous chunk instead.
    if len(chunks) >= 2 and (chunks[-1][1] - chunks[-1][0]) < 2 * crossfade:
        prev_start, _ = chunks[-2]
        chunks[-2] = (prev_start, chunks[-1][1])
        chunks.pop()
    return chunks


def measure_peak(path: Path) -> float:
    """
    Absolute peak of an audio file, read in blocks so a feature-length file never
    has to fit in memory.
    """
    import numpy as np
    import soundfile as sf

    peak = 0.0
    with sf.SoundFile(str(path)) as handle:
        while True:
            block = handle.read(1 << 20, dtype="float32", always_2d=True)
            if len(block) == 0:
                break
            peak = max(peak, float(np.max(np.abs(block))))
    return peak


def chunk_input_gain(file_peak: float, chunk_peak: float) -> float:
    """
    Unused. Kept so older notes that name this function still grep.

    Amplifying each chunk to the whole-file peak, then dividing both library
    stems by that gain, does not fix mdx_separator's `* peak` vs `mix.T`
    mismatch: the two stems are still at different scales. recover_mdx_stems
    is the correction; do not reintroduce this.
    """
    if chunk_peak <= 0.0:
        return 1.0
    return file_peak / chunk_peak


def chunk_stem_paths(chunk_dir: Path, index: int) -> dict[str, Path]:
    return {
        "dialogue": chunk_dir / f"chunk_{index:04d}_dialogue.wav",
        "background": chunk_dir / f"chunk_{index:04d}_background.wav",
    }


def build_manifest(
    input_path: Path, model: str, hop: int, crossfade: int, segment_size: int,
    chunks: list[tuple[int, int]], sr: int, channels: int,
) -> dict:
    """
    Identity of a chunk plan, used to decide whether saved chunks are reusable.

    The execution provider is deliberately excluded: DirectML and CPU output match
    at ~80 dB SNR, so chunks separated on one are valid for the other. That is
    what lets a run interrupted on the GPU resume on CPU.
    """
    stat = input_path.stat()
    return {
        "input_name": input_path.name,
        "input_size": stat.st_size,
        "input_mtime": int(stat.st_mtime),
        "model": model,
        "hop": hop,
        "crossfade": crossfade,
        "segment_size": segment_size,
        "sample_rate": sr,
        "channels": channels,
        "stem_recover": "mdx-peak-v1",
        "chunks": [[s, e] for s, e in chunks],
    }


def load_reusable_manifest(chunk_dir: Path, expected: dict) -> bool:
    """True when a saved chunk directory matches the plan we are about to run."""
    path = chunk_dir / "manifest.json"
    if not path.exists():
        return False
    try:
        saved = json.loads(path.read_text(encoding="utf8"))
    except Exception:
        return False
    return saved == expected


def separate_chunked(
    input_path: Path,
    work: Path,
    chunk_dir: Path,
    pool: SeparatorPool,
    providers: list[str],
    model: str,
    chunk_seconds: int,
    crossfade_seconds: float,
    sample_rate: int,
    segment_size: int,
    keep_chunks: bool,
) -> tuple[Path, Path, dict]:
    """
    Separate a long file in chunks, then stitch with an overlap crossfade.

    Deliberately two passes over the chunk list rather than one:

    Pass 1 separates every chunk and writes its stems to disk. Pass 2 stitches
    those files into the final stems. Doing it this way means a crash, a GPU
    driver reset, or a Ctrl-C part way through a feature film resumes from the
    last completed chunk instead of starting over, which matters when the whole
    run is measured in tens of minutes.

    Memory stays bounded in both passes: stitching streams chunk files one at a
    time and holds only one crossfade of samples between them, where a full-length
    float32 buffer for a feature film would be several GB per stem.
    """
    import soundfile as sf

    info = sf.info(str(input_path))
    sr = info.samplerate
    total = info.frames
    channels = info.channels

    hop = int(chunk_seconds * sr)
    crossfade = int(crossfade_seconds * sr)
    if hop <= crossfade:
        # The stitch writes stem[crossfade:hop] for interior chunks, so hop has
        # to exceed the crossfade.
        hop = crossfade * 4

    chunks = plan_chunks(total, hop, crossfade)
    duration = total / sr

    manifest = build_manifest(input_path, model, hop, crossfade, segment_size,
                              chunks, sr, channels)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    if load_reusable_manifest(chunk_dir, manifest):
        event("log", message=f"reusing chunk cache in {chunk_dir}")
    else:
        # Plan changed, so previously saved chunks describe different boundaries
        # and cannot be mixed with new ones.
        for stale in chunk_dir.glob("chunk_*.wav"):
            stale.unlink(missing_ok=True)
        (chunk_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=1), encoding="utf8"
        )

    event(
        "chunk_plan",
        chunks=len(chunks),
        chunk_seconds=round(hop / sr, 1),
        crossfade_seconds=round(crossfade / sr, 2),
        duration_seconds=round(duration, 1),
        provider=providers[0],
        chunk_dir=str(chunk_dir),
    )

    stats: dict = {"chunks": len(chunks), "cpu_fallbacks": 0, "failed_chunks": 0,
                   "reused_chunks": 0, "fallback_details": []}

    _separate_all_chunks(input_path, chunk_dir, pool, providers, chunks,
                         channels, sr, duration, stats)

    out_dialogue = work / "stitched_dialogue.wav"
    out_background = work / "stitched_background.wav"
    _stitch_chunks(chunk_dir, chunks, crossfade, sr, channels,
                   out_dialogue, out_background)

    if not keep_chunks:
        shutil.rmtree(chunk_dir, ignore_errors=True)
    else:
        event("log", message=f"keeping chunk stems in {chunk_dir}")

    return out_dialogue, out_background, stats


def _write_chunk_stem(path: Path, data, sr: int) -> None:
    """
    Write a chunk stem atomically.

    A partially written stem is the one failure that would survive a crash and
    then be trusted: the resume check would find the file present and, if the
    truncation happened to land on the right frame count, reuse it. Writing to a
    temp name and renaming means a chunk file only ever exists complete, since
    rename is atomic on both Windows and POSIX.
    """
    import soundfile as sf

    tmp = path.with_name(path.name + PARTIAL_SUFFIX)
    try:
        sf.write(str(tmp), data, sr, subtype="FLOAT")
        tmp.replace(path)
    finally:
        # A failed write leaves the temp file behind; do not let it accumulate.
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _separate_all_chunks(
    input_path: Path,
    chunk_dir: Path,
    pool: SeparatorPool,
    providers: list[str],
    chunks: list[tuple[int, int]],
    channels: int,
    sr: int,
    duration: float,
    stats: dict,
) -> None:
    """Pass 1: ensure every chunk has stems on disk."""
    import numpy as np
    import soundfile as sf

    started = time.monotonic()
    separated_seconds = 0.0

    # Temp files from an interrupted run are meaningless now and would otherwise
    # sit in the cache directory forever.
    for stray in chunk_dir.glob(f"*{PARTIAL_SUFFIX}"):
        event("log", message=f"discarding incomplete chunk file {stray.name}")
        stray.unlink(missing_ok=True)

    for index, (start, end) in enumerate(chunks):
        length = end - start
        targets = chunk_stem_paths(chunk_dir, index)

        if all(_chunk_stem_valid(p, length) for p in targets.values()):
            stats["reused_chunks"] += 1
            event("progress", pct=10 + 75.0 * (index + 1) / len(chunks),
                  message=f"chunk {index + 1}/{len(chunks)} already done, skipping")
            continue

        scratch = chunk_dir / "scratch"
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True, exist_ok=True)

        chunk_in = scratch / f"chunk_{index:04d}.wav"
        block = sf.read(str(input_path), start=start, frames=length,
                        dtype="float32", always_2d=True)[0]
        sf.write(str(chunk_in), block, sr, subtype="PCM_16")
        chunk_peak = float(np.max(np.abs(block))) if len(block) else 0.0

        stems, used = separate_chunk_with_fallback(
            chunk_in, scratch, pool, providers, index, len(chunks), stats
        )

        if stems is None:
            # Every provider failed. Write silence so the timeline stays aligned;
            # a silent hole is far less damaging than a shifted mix.
            stats["failed_chunks"] += 1
            silent = np.zeros((length, channels), dtype=np.float32)
            for path in targets.values():
                _write_chunk_stem(path, silent, sr)
        else:
            sep = next(iter(pool._instances.values()))
            max_peak, min_peak, compensate = mdx_thresholds(sep)
            mdx_peak = uses_mdx_peak(pool.model)
            vocals, background = recover_stems(
                block, stems["dialogue"], chunk_peak, max_peak, min_peak, compensate, mdx_peak
            )
            _write_chunk_stem(targets["dialogue"], fit_length(vocals, length, channels), sr)
            _write_chunk_stem(targets["background"], fit_length(background, length, channels), sr)

        del block
        shutil.rmtree(scratch, ignore_errors=True)

        separated_seconds += length / sr
        elapsed = time.monotonic() - started
        ratio = elapsed / separated_seconds if separated_seconds else 0.0
        remaining = max(0.0, (duration - end / sr) * ratio)
        event(
            "progress",
            pct=10 + 75.0 * (index + 1) / len(chunks),
            message=(f"chunk {index + 1}/{len(chunks)} on {used} "
                     f"({ratio:.2f}x realtime, ~{remaining / 60:.1f} min left)"),
        )


def _chunk_stem_valid(path: Path, expected_frames: int) -> bool:
    """A saved chunk stem counts as done only at the exact expected length."""
    if not path.exists():
        return False
    try:
        import soundfile as sf

        return sf.info(str(path)).frames == expected_frames
    except Exception:
        return False


def _stitch_chunks(
    chunk_dir: Path,
    chunks: list[tuple[int, int]],
    crossfade: int,
    sr: int,
    channels: int,
    out_dialogue: Path,
    out_background: Path,
) -> None:
    """
    Pass 2: join chunk stems with a linear crossfade over each overlap.

    The ramps are complementary linear (a*(1-r) + b*r), not equal-power. Both
    chunks are estimates of the same signal rather than independent sources, so
    an equal-power (sqrt) pair would sum to about +3 dB mid-crossfade and put an
    audible bump at every seam. Linear ramps sum to unity and reconstruct the
    signal.
    """
    import numpy as np
    import soundfile as sf

    ramp = np.linspace(0.0, 1.0, crossfade, dtype=np.float32).reshape(-1, 1)

    with sf.SoundFile(str(out_dialogue), "w", samplerate=sr, channels=channels,
                      subtype="FLOAT") as w_dialogue, \
         sf.SoundFile(str(out_background), "w", samplerate=sr, channels=channels,
                      subtype="FLOAT") as w_background:

        writers = {"dialogue": w_dialogue, "background": w_background}
        tails: dict[str, "np.ndarray | None"] = {"dialogue": None, "background": None}

        for index in range(len(chunks)):
            is_last = index == len(chunks) - 1
            paths = chunk_stem_paths(chunk_dir, index)

            for name, writer in writers.items():
                stem, _ = sf.read(str(paths[name]), dtype="float32", always_2d=True)
                tail = tails[name]
                pos = 0
                if tail is not None:
                    overlap = len(tail)
                    mixed = tail * (1.0 - ramp[:overlap]) + stem[:overlap] * ramp[:overlap]
                    writer.write(mixed)
                    pos = overlap
                if is_last:
                    writer.write(stem[pos:])
                    tails[name] = None
                else:
                    writer.write(stem[pos:len(stem) - crossfade])
                    tails[name] = stem[len(stem) - crossfade:].copy()
                del stem


def fit_length(data, length: int, channels: int):
    """Pad or trim a stem so it matches the requested frame count exactly."""
    import numpy as np

    if data.shape[1] != channels:
        if data.shape[1] == 1:
            data = np.repeat(data, channels, axis=1)
        else:
            data = data[:, :channels]
    if len(data) < length:
        pad = np.zeros((length - len(data), channels), dtype=np.float32)
        return np.concatenate([data, pad], axis=0)
    return data[:length]


def refine_stems(mix_path: Path, dia_path: Path, bg_path: Path, segments_path: Path) -> None:
    """
    After MDX recovery, duck leftover centre speech during ASR windows.

    Writes FLOAT wavs back to dia_path / bg_path so to_wav and gate_stems see
    the refined pair. No-op when the recovered background already meets the
    speech-attenuation gate.
    """
    import soundfile as sf
    from stem_check import duck_center_during_speech, load_aligned, load_segments

    mix, sr = load_aligned(mix_path)
    dia, _ = load_aligned(dia_path, frames=len(mix), channels=mix.shape[1])
    bg, _ = load_aligned(bg_path, frames=len(mix), channels=mix.shape[1])
    segments = load_segments(segments_path)
    new_dia, new_bg, mid_gain = duck_center_during_speech(mix, dia, bg, sr, segments)
    if mid_gain >= 0.999:
        event("log", message="MDX residual already meets the speech-attenuation gate; no centre duck")
        return
    sf.write(str(dia_path), new_dia, sr, subtype="FLOAT")
    sf.write(str(bg_path), new_bg, sr, subtype="FLOAT")
    event(
        "log",
        message=(
            f"ducked background mid to {mid_gain:.3f} during ASR speech windows "
            "and folded the removed centre into the dialogue stem"
        ),
    )


def gate_stems(mix_path: Path, dia_path: Path, bg_path: Path) -> None:
    """Fail the stage if the stems do not isolate dialogue from the mix."""
    from stem_check import analyze, format_report, load_aligned, load_segments

    mix, sr = load_aligned(mix_path)
    dia, _ = load_aligned(dia_path, frames=len(mix), channels=mix.shape[1])
    bg, _ = load_aligned(bg_path, frames=len(mix), channels=mix.shape[1])
    segments_path = dia_path.parent / "segments.json"
    segments = load_segments(segments_path) if segments_path.exists() else None
    stats = analyze(mix, dia, bg, sr, segments)
    report = format_report(stats)
    event(
        "stem_check",
        ok=stats["ok"],
        recon_snr_db=round(float(stats["recon_snr_db"]), 2),
        speech_atten_db=round(float(stats["speech_atten_db"]), 2),
        speech_ok=stats["speech_ok"],
        mfx_loss_db=round(float(stats["mfx_loss_db"]), 2),
        mfx_speech_vs_adjacent_db=round(float(stats["mfx_speech_vs_adjacent_db"]), 2),
        background_vs_mix_snr_db=round(float(stats["background_vs_mix_snr_db"]), 2),
        background_equals_mix=stats["background_equals_mix"],
        likely_swapped=stats["likely_swapped"],
        dialogue_rise_db=round(float(stats["dialogue_rise_db"]), 2),
        background_rise_db=round(float(stats["background_rise_db"]), 2),
        used_asr_segments=segments is not None,
        report=report,
    )
    if not stats["ok"]:
        fail(
            "Separation sanity check failed: the stems do not isolate dialogue from the mix.",
            report,
        )


def separate_chunk_with_fallback(
    chunk_in: Path,
    chunk_dir: Path,
    pool: SeparatorPool,
    providers: list[str],
    index: int,
    total: int,
    stats: dict,
) -> tuple[dict[str, Path] | None, str]:
    """
    Separate one chunk, retrying on CPU if the GPU provider fails.

    A DirectML failure part way through a long film should cost one chunk of
    speed, not the whole run, so the error is logged and the chunk is retried on
    CPU. Only if CPU also fails does the chunk give up.
    """
    attempts: list[list[str]] = [list(providers)]
    if providers[0] != "CPUExecutionProvider":
        attempts.append(CPU_PROVIDERS)

    for attempt_index, attempt in enumerate(attempts):
        out_dir = chunk_dir / f"out_{attempt_index}"
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            sep = pool.get(attempt, out_dir)
            produced = sep.separate(str(chunk_in))  # type: ignore[attr-defined]
            vocals, background = classify_outputs(list(produced), out_dir)
            return {"dialogue": vocals, "background": background}, attempt[0]
        except Exception as err:  # noqa: BLE001 - degrade rather than abort
            detail = f"{type(err).__name__}: {err}"[:300]
            is_last_attempt = attempt_index == len(attempts) - 1
            if is_last_attempt:
                event("log", level="error",
                      message=f"chunk {index + 1}/{total} failed on {attempt[0]} "
                              f"and has no fallback left: {detail}")
                stats["fallback_details"].append(
                    {"chunk": index + 1, "provider": attempt[0], "error": detail,
                     "recovered": False}
                )
                return None, attempt[0]

            event("log", level="warn",
                  message=f"chunk {index + 1}/{total} failed on {attempt[0]}, "
                          f"retrying on CPU: {detail}")
            stats["cpu_fallbacks"] += 1
            stats["fallback_details"].append(
                {"chunk": index + 1, "provider": attempt[0], "error": detail,
                 "recovered": True}
            )
    return None, "cpu"


# --------------------------------------------------------------------------
# demucs
# --------------------------------------------------------------------------

def run_demucs(
    input_path: Path, work: Path, model: str, device: str, segment: int, threads: int
) -> tuple[Path, Path]:
    try:
        import demucs  # noqa: F401
    except ImportError as err:
        fail(
            f"Could not import demucs: {err}",
            "pip install -r python/requirements.txt, or set "
            'separation.backend to "audio-separator".',
        )

    event("progress", pct=5, message=f"running demucs {model} on {device}")

    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems=vocals",
        "-n", model,
        "-d", device,
        "--segment", str(segment),
        "-j", "1",
        "-o", str(work),
        str(input_path),
    ]
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        bufsize=1, env=env,
    )
    assert proc.stdout is not None

    # demucs renders a tqdm bar that updates with \r rather than \n, so reading
    # by line would block until the bar finished. Read in chunks and split on
    # both terminators, then pull the percentage out of the tqdm prefix.
    last_pct = -1.0
    buf = ""
    while True:
        chunk = proc.stdout.read(256)
        if not chunk:
            break
        buf += chunk
        parts = re.split(r"[\r\n]", buf)
        buf = parts.pop()
        for line in parts:
            line = line.strip()
            if not line:
                continue
            m = re.match(r"^(\d+)%\|", line)
            if m:
                frac = float(m.group(1))
                if frac != last_pct:
                    last_pct = frac
                    event("progress", pct=20 + frac * 0.7, message="separating")
                continue
            event("log", message=line[:200])

    if proc.wait() != 0:
        fail("demucs exited with a non-zero status; see the log lines above.")

    stem_dir = work / model / input_path.stem
    vocals = stem_dir / "vocals.wav"
    background = stem_dir / "no_vocals.wav"
    if not vocals.exists() or not background.exists():
        found = [p.name for p in stem_dir.glob("*")] if stem_dir.exists() else []
        fail(f"demucs output not found in {stem_dir}. Contents: {found}")
    return vocals, background


# --------------------------------------------------------------------------

def resolve_providers(requested: str, onnx: dict) -> tuple[list[str], str | None]:
    """
    Pick the ONNX execution providers, returning (providers, warning).

    Falling back from GPU to CPU costs roughly 6x here, so a silent fallback is
    the sort of thing that turns a 50-minute job into a 5-hour one unnoticed.
    Any fallback returns a warning for the caller to surface loudly.
    """
    if requested in ("cpu",):
        return CPU_PROVIDERS, None

    if requested in ("directml", "dml"):
        if onnx.get("directml"):
            return DML_PROVIDERS, None
        return CPU_PROVIDERS, (
            "DirectML was requested but DmlExecutionProvider is not available; "
            "falling back to CPU, which measured about 6x slower. "
            "Fix with: pip install --force-reinstall --no-deps onnxruntime-directml"
        )

    if requested in ("cuda",):
        if onnx.get("cuda"):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"], None
        return CPU_PROVIDERS, (
            "CUDA was requested but CUDAExecutionProvider is not available; "
            "falling back to CPU."
        )

    # auto
    if onnx.get("cuda"):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], None
    if onnx.get("directml"):
        return DML_PROVIDERS, None
    return CPU_PROVIDERS, (
        "No GPU execution provider is available, so separation will run on CPU. "
        "On this class of CPU that is roughly 6x slower than DirectML. "
        "Install onnxruntime-directml (Windows) or onnxruntime-gpu (CUDA)."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Split audio into dialogue and background stems.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dialogue", required=True)
    parser.add_argument("--out-background", required=True)
    parser.add_argument("--backend", default="audio-separator",
                        choices=["audio-separator", "demucs"])
    parser.add_argument("--model", default="")
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "directml", "dml", "cuda", "cpu"])
    parser.add_argument("--sample-rate", type=int, default=44100)
    parser.add_argument("--threads", type=int, default=0,
                        help="0 selects the physical core count")
    parser.add_argument("--chunk-seconds", type=int, default=0,
                        help="0 derives the chunk length from detected VRAM")
    parser.add_argument("--crossfade-seconds", type=float, default=1.0)
    parser.add_argument("--segment-size", type=int, default=256,
                        help="MDX spectrogram segment size; lower uses less memory")
    parser.add_argument("--demucs-segment", type=int, default=7)
    parser.add_argument("--chunk-dir", default="",
                        help="where per-chunk stems are cached for resume; "
                             "defaults to <output dir>/.chunks")
    parser.add_argument("--keep-chunks", action="store_true",
                        help="keep per-chunk stems after assembling the final stems")
    parser.add_argument("--duck-center", action="store_true",
                        help="after the un-ducked gate, duck background mid during ASR speech")
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        fail(f"Input file not found: {input_path}")

    out_dialogue = Path(args.out_dialogue).resolve()
    out_background = Path(args.out_background).resolve()

    threads = args.threads or hw.physical_cores()
    # Must happen before torch / onnxruntime are imported.
    hw.apply_thread_limits(threads)

    info = hw.summary()
    gpu = info["gpus"][0] if info["gpus"] else None
    event(
        "hardware",
        cpu=info["cpu_model"],
        physical_cores=info["physical_cores"],
        logical_cores=info["logical_cores"],
        avx2=info["avx2"],
        threads=threads,
        onnx_version=info["onnx"]["version"],
        providers=info["onnx"]["providers"],
        gpu=gpu["name"] if gpu else None,
        vram_gb=round(gpu["vram_bytes"] / (1024 ** 3), 1) if gpu else None,
    )

    if not info["avx2"]:
        event("log", level="warn",
              message="CPU has no AVX2, so CPU separation is far slower than "
                      "usual; GPU acceleration matters a lot on this machine.")

    work = Path(tempfile.mkdtemp(prefix="redub-sep-"))
    try:
        if args.backend == "demucs":
            model = args.model or "htdemucs"
            vocals, background = run_demucs(
                input_path, work, model,
                "cpu" if args.device in ("auto", "cpu") else args.device,
                args.demucs_segment, threads,
            )
            stats: dict = {"chunks": 1, "cpu_fallbacks": 0, "failed_chunks": 0}
            provider = "cpu"
        else:
            import_separator()
            providers, warning = resolve_providers(args.device, info["onnx"])
            provider = providers[0]
            if warning:
                event("log", level="warn", message=warning)

            model = args.model or "UVR-MDX-NET-Voc_FT.onnx"
            model_dir = (Path(args.model_dir).resolve() if args.model_dir
                         else work / "models")
            pool = SeparatorPool(model, model_dir, {
                "hop_length": 1024,
                "segment_size": args.segment_size,
                "overlap": 0.25,
                "batch_size": 1,
                "enable_denoise": False,
            })

            chunk_seconds = args.chunk_seconds
            if chunk_seconds <= 0:
                vram = gpu["vram_bytes"] if gpu else 0
                # CPU separation is bounded by system RAM instead, where a fixed
                # 300 s chunk keeps peak usage predictable.
                chunk_seconds = (hw.vram_chunk_seconds(vram)
                                 if provider != "CPUExecutionProvider" else 300)

            import soundfile as sf
            duration = sf.info(str(input_path)).frames / sf.info(str(input_path)).samplerate

            event("progress", pct=5,
                  message=f"loading {model} on {provider} "
                          "(first run downloads weights)")

            if duration <= chunk_seconds:
                event("progress", pct=10,
                      message=f"separating in one pass on {provider}")
                vocals, background = separate_whole(input_path, work, pool, providers)
                stats = {"chunks": 1, "cpu_fallbacks": 0, "failed_chunks": 0,
                         "reused_chunks": 0}
            else:
                # The chunk cache must outlive the temp dir for resume to work,
                # so it sits next to the output stems by default.
                chunk_dir = (Path(args.chunk_dir).resolve() if args.chunk_dir
                             else out_dialogue.parent / ".chunks")
                vocals, background, stats = separate_chunked(
                    input_path, work, chunk_dir, pool, providers, model,
                    chunk_seconds, args.crossfade_seconds, args.sample_rate,
                    args.segment_size, args.keep_chunks,
                )

        event("progress", pct=92, message="normalizing stems")
        to_wav(vocals, out_dialogue, args.sample_rate)
        to_wav(background, out_background, args.sample_rate)
        gate_stems(input_path, out_dialogue, out_background)

        if args.duck_center:
            segments_path = out_dialogue.parent / "segments.json"
            if segments_path.exists():
                event("progress", pct=96, message="ducking leftover centre speech (opt-in)")
                refine_stems(input_path, vocals, background, segments_path)
                to_wav(vocals, out_dialogue, args.sample_rate)
                to_wav(background, out_background, args.sample_rate)
            else:
                event("log", message="--duck-center set but no segments.json; skipped")

        if stats.get("reused_chunks"):
            event("log",
                  message=f"resumed: {stats['reused_chunks']} of {stats['chunks']} "
                          "chunk(s) were already separated and were reused.")
        if stats.get("cpu_fallbacks"):
            event("log", level="warn",
                  message=f"{stats['cpu_fallbacks']} chunk(s) fell back to CPU "
                          "after a GPU error; output is complete but the run was slower.")
        if stats.get("failed_chunks"):
            event("log", level="error",
                  message=f"{stats['failed_chunks']} chunk(s) failed on every provider "
                          "and were written as silence. Re-run those regions.")

        event(
            "done",
            dialogue=str(out_dialogue),
            background=str(out_background),
            dialogue_bytes=out_dialogue.stat().st_size,
            background_bytes=out_background.stat().st_size,
            provider=provider,
            backend=args.backend,
            model=model,
            **{k: v for k, v in stats.items() if k != "fallback_details"},
        )
        return 0
    finally:
        if not args.keep_temp:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
