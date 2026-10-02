# redub

Replace the spoken dialogue in a video with English speech while keeping the
original music and sound effects.

Built for personal, offline, batch use. Nothing here is real-time. The primary
target is a 1983 Cantonese-language Hong Kong film, but nothing in the pipeline
is specific to that.

## How it works

The audio is split into a dialogue stem and a music-and-effects stem. Only the
dialogue stem is transcribed, translated, and re-voiced; the background stem is
never touched and is mixed back underneath the new English dialogue at the end.

```
video -> audio -> [dialogue stem] -> transcribe -> review -> plan-voices -> translate -> synthesize -> fit -.
                  [background stem] ------------------------------------------------------------------> mix -> .mkv
```

Each stage is a subcommand that reads the previous stage's files from
`projects/<name>/` and writes its own. Stages are resumable: a completed stage
is skipped unless you pass `--force`, or unless one of its output files has gone
missing.

## Requirements

- Node 20 or newer (developed on 22).
- ffmpeg and ffprobe, from a **current** build, both from the same build.
- Python 3.10 or newer, used only for stem separation and optional local ASR.
- An Alibaba Cloud Model Studio API key for the Singapore region.

### ffmpeg, and why it is configured explicitly

redub does not trust `PATH` for ffmpeg. It is common to have several ffmpeg
builds on one machine, and if the first one on `PATH` is old you get a confusing
failure many stages later, or no `ffprobe` at all.

Point redub at the binaries you want in `.env`:

```
FFMPEG_PATH=J:\ffmpeg.exe
FFPROBE_PATH=J:\ffprobe.exe
```

Resolution order is `.env`, then `config/config.json` (`ffmpeg.ffmpegPath` /
`ffprobePath`), then `PATH` as a last resort.

The build needs `adelay`, `amix`, `apad`, `atempo`, `loudnorm`,
`sidechaincompress` and `silencedetect`, all of which are standard. It should
also have `rubberband` (`--enable-librubberband`), which is used to fit a line
into its slot without shifting pitch; without it redub falls back to `atempo`,
which works but sounds worse.

If your ffmpeg is a *shared* build, its `av*.dll` files must stay in the same
directory as the executable. Don't copy the `.exe` somewhere else on its own.

Run `redub doctor` to see exactly which binaries were chosen and what they support.

### Setup

```powershell
npm install

# Python side, from the repo root. Use the script, not a bare pip install.
.\python\setup_venv.ps1

# Optional, only for local ASR instead of cloud ASR. Separate environment.
.\python\setup_venv.ps1 -Whisper

Copy-Item .env.example .env    # then edit .env
npx tsx src/cli.ts doctor
```

From a terminal, run commands as `npm run redub -- <command>` (the `--` is required so npm forwards the rest to the CLI), for example `npm run redub -- doctor` or `npm run redub -- status zu`. To get a `redub` command on your PATH, `npm run build` then `npm link` from the repo root; after that `redub doctor` works the same way.

#### Why there are two Python environments

ONNX Runtime ships as three mutually exclusive packages — `onnxruntime`,
`onnxruntime-directml` and `onnxruntime-gpu` — that all provide the same
`onnxruntime` module, and whichever pip writes last wins. `faster-whisper`
depends on plain `onnxruntime` unconditionally, so if it shares an environment
with separation, DirectML loses and separation quietly runs on CPU at roughly 6x
the wall time with no error at all. No pin or comment prevents this, because
pip's resolver is doing exactly what it was asked to.

So the two are kept apart:

| Environment | Requirements | ONNX Runtime | Used by |
| --- | --- | --- | --- |
| `python/.venv` | `python/requirements.txt` | `onnxruntime-directml` | stage 3 separation |
| `python/.venv-whisper` | `python/requirements-whisper.txt` | plain `onnxruntime` | stage 4 local ASR only |

Plain `onnxruntime` in `.venv-whisper` is correct and expected; the same package
in `.venv` is a failure. `doctor` checks each environment on its own terms and
fails if `faster-whisper` ever appears in the separation venv.

The whisper environment is optional. Leave it unbuilt unless you set
`asr.provider` to `whisperLocal`; cloud ASR needs no Python at all. Point
`WHISPER_PYTHON_PATH` at an interpreter to override the location.

Use `setup_venv.ps1` rather than installing requirements by hand: it creates the
environment, removes the conflicting ONNX package, reinstalls the DirectML build,
and refuses to finish unless `DmlExecutionProvider` is actually available. For a
CPU-only machine, or to compare against CPU, pass `-SkipDirectML`. Add `-Force`
to rebuild an environment from scratch.

On macOS or Linux there is no DirectML; create the venv normally with
`python3 -m venv python/.venv` and `python/.venv/bin/pip install -r
python/requirements.txt`, which installs plain `onnxruntime` (or swap in
`onnxruntime-gpu` for CUDA). The two-environment split still applies. See
[Separating on a remote GPU box](#separating-on-a-remote-gpu-box).

`doctor` also verifies that the Python side resolves the *same* ffmpeg that Node
does, which matters because `audio-separator` and `faster-whisper` invoke ffmpeg
themselves. redub prepends the resolved ffmpeg directory to `PATH` for every
Python child process to make that true.

### Credentials

Put these in `.env`. redub never logs their values; `doctor` only reports
whether each is set.

- `DASHSCOPE_API_KEY` — required from stage 4 onward. Singapore-region keys and
  Beijing-region keys are different; use a Singapore one.
- `DASHSCOPE_HOST` — optional. A bare hostname; every URL is built as
  `https://<host>/api/v1/...`, and `https://<host>/compatible-mode/v1` for the
  OpenAI-compatible LLM client. Defaults to `dashscope-intl.aliyuncs.com`. Set it
  to a workspace-scoped host if you have one, such as
  `llm-xxxxxxxx.ap-southeast-1.maas.aliyuncs.com`; Alibaba is migrating toward
  those, but documents the shared host as remaining fully functional. `doctor`
  reports which host is in use.
- `STORAGE_PROVIDER` — `oss` (default) or `r2`. Selects which object store hosts
  the audio URL for filetrans. Leave the selected backend's keys empty to use
  the synchronous chunked ASR path (no speaker labels).
- `OSS_ACCESS_KEY_ID`, `OSS_ACCESS_KEY_SECRET`, `OSS_BUCKET`, `OSS_REGION` —
  Alibaba Cloud OSS. Needed when `STORAGE_PROVIDER=oss`. The bucket can stay
  private: redub uploads with a pre-signed URL and deletes the object afterwards.
  A filled `OSS_BUCKET` with empty keys is a placeholder, not a bucket.
- `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET` —
  Cloudflare R2, via the S3 API. Endpoint is
  `https://<account_id>.r2.cloudflarestorage.com`, region `auto`. Same private
  bucket + presigned GET pattern as OSS. Set `STORAGE_PROVIDER=r2` to use it.
  `doctor` probes whichever backend is selected: upload a tiny object, fetch it
  via the presigned URL with no extra credentials, confirm the unsigned URL is
  rejected, then delete.

## Recommended workflow: two minutes first

Stem separation on CPU is slow, and translation and synthesis cost money. Always
shake the pipeline out on a short excerpt before running a whole film.

```powershell
# A 2-minute clip starting at 44:20
npx tsx src/cli.ts init myfilm "J:\path\to\film.mkv" --start 00:44:20 --duration 120
npx tsx src/cli.ts extract myfilm
npx tsx src/cli.ts separate myfilm
```

Then **listen to `projects/myfilm/dialogue.wav` and `background.wav` before going
further.** Separation quality sets the ceiling for everything downstream. If
music has bled into the dialogue stem, the transcript will be worse and voice
cloning from that audio will be poor. If dialogue has bled into the background
stem, you will hear the original actor faintly under the English dub.

Pick an excerpt with dialogue over music, not a quiet scene, or you will not
learn anything about how separation handles your film.

If the source has several audio tracks, `init` lists each stream (index, codec,
language tag, title) and requires `--audio-track <index>`. That index is stored
in `state.json` and extract maps `0:<index>`.

`detect-language` runs a 60s ASR sample with no language hint and stores
Mandarin vs Cantonese on the project. `estimate` prints expected segment count,
TTS characters, API cost and wall-clock from the zu/zu2/zu3 measured rates.
`run --unattended` skips review stops, labels each line male/female with a
local speech gender classifier (JaesungHuh/voice-gender-classifier in
`python/.venv-embed`), splits any voice group whose lines are more than 15%
the other gender into `<speaker>_m` / `<speaker>_f`, gives each a distinct
preset (no cloning), and writes `<name>.redub-rough.mkv`. Voice groups are the
pyannote labels when `redub resegment` has written `asr/pyannote.json`,
otherwise the ASR diarization. Per-line results are in `asr/voice-gender.json`. Failed TTS
or translate lines are skipped into `failures.json`; `retry-failed` reruns them.
Each invocation writes `projects/<name>/logs/*.jsonl`; `status` summarises the
latest.

Pick an excerpt with dialogue over music, not a quiet scene, or you will not
learn anything about how separation handles your film.

## Commands

| Command | What it does |
| --- | --- |
| `doctor` | Check ffmpeg, ffprobe, Python, credentials, and the selected storage backend |
| `init <name> <video>` | Create the project, record metadata, optionally cut a clip |
| `extract <name>` | Pull the chosen audio track to 44.1 kHz stereo WAV |
| `extract-reference <name>` | Decode one stream to WAV with no processing |
| `detect-language <name>` | 60s ASR probe; store Mandarin vs Cantonese |
| `estimate <name>` | Expected segments, TTS characters, API cost, wall-clock |
| `separate <name>` | Split into `dialogue.wav` and `background.wav` |
| `separate-only <input.wav>` | Separation with no project, for offloading to a GPU box |
| `transcribe <name>` | Transcribe the dialogue stem into timed, speaker-labelled segments |
| `review <name>` | Write `segments.review.csv` for editing speakers and text |
| `import-review <name>` | Apply the CSV (and `speakers.map.csv`) back onto `segments.json` |
| `split-suggest <name> <id>` | Propose child CSV rows that split a merged line at pauses and repeats |
| `detect-group <name>` | Flag likely group/chant lines (never sets kind); `--min-score` overrides cutoff |
| `diarize-check <name>` | Filetrans speaker_count probes plus local ECAPA clustering; cluster-keyed speaker map |
| `diarize-diagnose <name>` | Per-line samples plus intra-line ECAPA/F0 flags; does not import-review |
| `resegment <name>` | Split ASR lines at pyannote turns into asr/resegmented.json; does not import-review |
| `review-ui <name>` | Localhost HTML review of asr/resegmented.json; save writes the CSV; does not import-review |
| `translate <name>` | Translate lines into spoken English plus delivery notes |
| `voices <name>` | Assign a TTS voice to each speaker label |
| `synthesize <name>` | Speak each English line with Qwen-TTS |
| `fit <name>` | Time-compress each take into its original slot |
| `mix <name>` | Mix fitted dialogue onto the background stem and mux with video |
| `run <name>` | Walk remaining stages; `--unattended` skips review stops and cloning |
| `status <name>` | Show stages plus the latest run log |
| `retry-failed <name>` | Rerun lines recorded in failures.json |
| `redo-line <name> <id>` | Resynthesize, refit, and remix a single line |

Global flags: `--verbose` for full ffmpeg and Python output, `--force` on any
stage to redo it. `run` also accepts `--from` / `--until` to bound the range.

## Transcription, speakers, and not paying twice

`transcribe` turns the dialogue stem into `segments.json`. There are two
providers, and which one runs depends on whether the selected object store is
configured (`STORAGE_PROVIDER`, default `oss`):

| Provider | Model | Needs | Speakers |
| --- | --- | --- | --- |
| `chunked` | `qwen-audio-3.0-asr-flash` | nothing beyond an API key | all `UNKNOWN` |
| `filetrans` | `qwen-audio-3.0-asr-flash-filetrans` | OSS or R2 credentials | diarized |

`auto` picks `filetrans` when the selected backend is fully configured, because
speaker labels are worth more than avoiding an upload. Override with
`--provider`. The default segmenter on both paths is `qwen-audio-3.0-asr-flash`
(and its filetrans sibling). `qwen3-asr-flash` is available on the chunked path
via `--model qwen3-asr-flash --language yue` for A/B, but it has no word timings
and is not the default.

```powershell
npx tsx src/cli.ts transcribe myfilm
npx tsx src/cli.ts transcribe myfilm --provider chunked
npx tsx src/cli.ts transcribe myfilm --speakers 6   # filetrans only; a hint
```

**Status:** the `chunked` path is tested and working end to end. The `filetrans`
path is written and gated on the selected storage backend, but OSS activation
was blocked by risk control on the development account. While that is pending,
Cloudflare R2 is the alternative host: set `STORAGE_PROVIDER=r2` and the `R2_*`
variables. `doctor` reports diarization as unavailable rather than as a failure
when the selected backend is not configured, since stage 4 works without it.

If Cantonese accuracy is poor after review, a hybrid is an option later: keep
`qwen-audio-3.0-asr-flash` for timing (it returns word timestamps) and
re-recognise each segment with `qwen3-asr-flash` `language=yue` for the text.
That is not built yet.

### The upload path (filetrans)

The audio sent is a **mono 16 kHz FLAC** downmix of `dialogue.wav`. Mono because
speaker diarization is documented as unsupported for multi-channel audio; 16 kHz
because no ASR model gains anything above it; FLAC because it is lossless, so the
codec cannot cost recognition accuracy, and a dialogue stem is mostly silence,
which is what FLAC compresses best. Measured on a real stem that is 34 MB per
hour — about 19x smaller than the source — so a 113-minute film uploads as
roughly 65 MB rather than 1.2 GB, well clear of the API's 2 GB cap.

The upload goes to `redub/<project>/` in your bucket, is fetched by the service
through a pre-signed URL valid for six hours, and is deleted once the job
finishes. Pass `--keep-upload` or set `oss.keepUploads` to keep it. The host is
whichever `STORAGE_PROVIDER` selected (Alibaba OSS or Cloudflare R2).

**Raw responses are archived and reused.** They are written *before* anything
parses them, so a schema surprise can be inspected instead of guessed at, and
later runs read them instead of calling the API. So the `segments` block in
`config/config.json` is free to experiment with:

```powershell
# Edit config, then re-derive segments at no cost
npx tsx src/cli.ts transcribe myfilm --reshape-only
```

Only `--force` transcribes again and bills again. Pricing in Singapore is
$0.000035 per second of *detected speech*, so a two-hour film with 70 minutes of
dialogue costs around $0.15, and the first 36,000 seconds are free.

### Why segment boundaries get moved

ASR sentence boundaries are tuned for reading, not speaking, so stage 4 reshapes
them. Fragments shorter than `minSegmentSeconds` are merged into their neighbour
— alone they become clipped one-word deliveries and waste an API call each — and
sentences longer than `maxSegmentSeconds` are split, because a line that long
cannot be time-fitted in stage 9.

Splits are placed at real pauses found in the word timings, not at a character
count, so the break lands where the actor breathed. A sentence with no usable
internal pause is left intact and counted as `overlong` in the stage summary;
expect those to be the hardest lines to fit later. Merging never crosses a
speaker change, since two voices in one slot cannot be dubbed.

### Naming the speakers

Diarization is anonymous: it reports "speaker 0", not "Inspector Wong". Stage 4
writes two things to fix that:

- `speakers.map.csv` — one row per voice, ordered by **total speaking time**, so
  the leads are at the top and the one-line crowd is at the bottom.
- `review/samples/SPK_n.wav` — that speaker's three longest lines back to back,
  cut from the dialogue stem so you hear the voice without the music.

Listen, fill in the `name` column, and run `redub import-review` (stage 5). Blank
names keep the `SPK_n` label. Do not expect diarization to be perfect on a film
mix: crowd scenes and overlapping dialogue confuse it, and a voice that changes
register can split across two ids. It is a starting point for the review pass,
not a finished cast list.

Without diarization every row is `UNKNOWN`. Put character names in the `speaker`
column of `segments.review.csv` instead (or as well). `redub run` writes that
CSV and imports it unchanged so later stages can proceed; edit it and
`import-review` before translate if you want names on the English lines.

If ASR merged a call-and-response into one row, replace that row with children
labelled `8a`, `8b`, `8c` whose start/end stay inside the parent and do not
overlap. `redub split-suggest <name> <id>` prints pasteable rows from
`asr/words.json` pauses and repeated suffixes. `import-review` replaces the
parent, keeps `diarized_speaker`, and assigns integer ids (the first child
reuses the parent id). A group row that repeats the previous leader can set
`repeat_of` to that leader's CSV id so translate copies the English instead of
calling the LLM again.

`redub detect-group` flags likely chants without changing `kind`. The default
score cutoff is 45 (`groupDetect.minScore` in `config/config.json`, or
`--min-score`). That value was calibrated on the zu3 cult chant only and needs a
held-out chant before it is treated as validated. Flags include `role=crowd`
when pitch-track multiplicity fires (or a chant refrain in an exchange) and
`role=leader` when only structure/LLM signals fire inside a call-and-response.
Set `kind=group` only for `role=crowd`; keep leaders as `kind=speech`. Suggested
child rows in `segments.splits.csv` follow the same rule.

Diarization is documented as unreliable beyond **two hours** of audio, so redub
refuses rather than submitting a job likely to fail after twenty minutes of
queueing. Split the film at a scene break and run each part as its own project,
or pass `--no-diarization` to transcribe in one pass and assign speakers by hand.

`--speakers` is only a hint; the service may return a different count. Leaving it
off lets it auto-detect, which is usually the better choice.

### Glossary terms become ASR hotwords

`config/glossary.json` is used twice. Stage 4 turns its **source-language** side
into inline hotwords, biasing recognition toward names the model would otherwise
mangle — and a mistranscribed character name propagates through translation into
every line that mentions them, so this is the cheapest quality win available.

Only entries whose source spelling is knowable can be used:

```json
"characters": {
  "丁引": "Ting Yan",
  "Ting Yan": { "zh": "丁引", "weight": 50 },
  "Kirk": "Kirk"
}
```

The first two both work; the third is English-only and is ignored, because the
English side is translation *output* and says nothing about what was spoken.
Weights default to 4 for characters, 3 for places and techniques, 2 for terms;
override with `weight` (1–5, or 50 for a super hotword). `--no-hotwords` disables
the whole thing.

### The inline path (chunked), and what it taught us

Without OSS or R2, stage 4 uses `qwen-audio-3.0-asr-flash`, which takes audio inline as
base64 and so needs no hosting — but caps each request at five minutes and ten
megabytes, and **does not diarize at all**.

Long audio is cut into chunks placed inside detected silence rather than at exact
five-minute marks, because a cut through a word loses it: neither chunk has
enough of the word to recognise, leaving a hole at every boundary. redub reports
how many boundaries it had to force. Chunks are Opus, which is a restriction and
not a preference — the model's required `format` parameter accepts only wav, mp3
or opus, so the FLAC used on the upload path is unavailable. The ten megabyte cap
applies to the *base64* payload, 4/3 the size of the file, and that is checked
before spending a request rather than after a rejection. At 32 kbps there is
enormous headroom: a full 4.5-minute chunk is about 1 MB encoded.

Three things about this model's responses are worth knowing, because none are in
the documentation and all were found by running it:

**`output.sentence` is one object spanning the whole request, not one per
utterance.** A two-minute chunk returns a single "sentence" from 0.12 s to
120.9 s. Taken at face value that is one unusable segment per chunk. Real
per-word timings sit underneath it, so redub rebuilds utterance boundaries from
those, breaking at sentence punctuation, at pauses long enough to be a real beat,
and at clause boundaries where a shorter pause agrees. The pause rule matters as
much as the punctuation one, because ASR punctuation is a prediction and is often
missing in fast dialogue. On the test clip that turned one segment into 38, median
2.1 seconds, none too long to time-fit.

**Word tokens carry their own spacing, and are sometimes subword pieces.** The
API emits `"Instead"`, `" of"`, `" "`, `"a"`, `" dead"` — and splits words as
`"F"`, `"asc"`, `"inating"`. They have to be concatenated verbatim: inserting
separators produces "F asc inating" and "they ' ve", and dropping the standalone
`" "` tokens produces "ofa".

**`speaker_id` is present but `null`,** rather than omitted, on every sentence and
word. Coercing that to a number yields 0 and invents a `speaker_0` for the entire
film, so null has to map explicitly to "no speaker".

Because this provider derives its own boundaries, it has real parsing to get
wrong — so every API response is archived verbatim to `asr/responses.json`, and
`--reshape-only` re-parses *those* rather than replaying the assembled document.
A parser fix therefore applies to audio you have already paid for.

## Separation speed, and why it is GPU-first

Stage 3 is the slowest local stage by a wide margin, and its cost varies by more
than two orders of magnitude depending on the backend and hardware. Measured on
the development machine (i7-2600, 4 cores, **no AVX2**, Radeon R9 270X 4 GB)
against a 30-second excerpt, with the last column extrapolated to a 113-minute
film:

| Backend | Device | Realtime ratio | 113-minute film |
| --- | --- | --- | --- |
| MDX-Net `UVR-MDX-NET-Voc_FT` | DirectML | **0.43x** | **~49 min** |
| MDX-Net `UVR-MDX-NET-Voc_FT` | CPU | 2.58x | ~4.9 h |
| demucs `htdemucs` | CPU | 2.87x | ~5.4 h |
| demucs `htdemucs_ft` | CPU | ~11x | ~21 h |
| BS-RoFormer | CPU | >34x | ~65 h |

A 10-minute excerpt end to end confirmed the extrapolation: 3 min 59 s, 0.4x
realtime, no errors and no CPU fallbacks.

Two things drive this. First, the CPU predates AVX2, and these models lean
heavily on AVX2/FMA kernels, so CPU inference is roughly an order of magnitude
off a modern part. Second, DirectML reaches the GPU even though this card is old
GCN 1.0: a compute-bound convolution benchmark measured 848 GFLOPS on the GPU
against 90 GFLOPS on the CPU.

DirectML output is not a quality compromise. Comparing both stems against a CPU
reference gave 79.9 dB SNR on the vocal stem and 93.9 dB on the background stem,
far above the 40 dB threshold where a difference could become audible. Re-check
this at any time:

```powershell
python\.venv\Scripts\python python\verify_dml.py --input .tmp\clip.wav
```

Only the `.onnx` MDX-Net models benefit from DirectML. BS-RoFormer is a torch
checkpoint, so it needs CUDA and ignores DirectML entirely — hence the remote
option below.

Useful diagnostics:

```powershell
python\.venv\Scripts\python python\hw.py              # cores, AVX2, VRAM, providers
python\.venv\Scripts\python python\bench_separate.py --input .tmp\clip30.wav
python\.venv\Scripts\python python\verify_seams.py --input .tmp\clip3min.wav
```

### Chunking on long inputs

Anything longer than one chunk is separated in pieces and stitched back together.
Chunk length comes from detected VRAM (396 s on a 4 GB card) and can be pinned
with `separation.chunkSeconds` or `--chunk-seconds`.

Consecutive chunks overlap by `crossfadeSeconds` and are joined with a
complementary **linear** crossfade. Linear rather than equal-power, because both
chunks are estimates of the same signal rather than independent sources: an
equal-power pair would sum to about +3 dB mid-crossfade and leave an audible bump
at every seam, while linear ramps sum to unity.

Each chunk's stems are written to `projects/<name>/.chunks/` as they complete, so
an interrupted run resumes from the last finished chunk rather than starting over.
A rerun that reuses cached chunks produces bit-identical output. The cache is
deleted once the final stems are assembled; set `separation.keepChunks` to `true`
to keep it for inspection.

Chunking is not completely free. MDX-Net's internal framing depends on where the
audio starts, so chunked output differs slightly from a single pass: against an
unchunked reference, 30-second chunks measured 11.8 dB SNR on the dialogue stem
and 60-second chunks 14.9 dB, improving as chunks grow. Seam windows tracked the
overall figure to within 3 dB in both cases, confirming the difference is spread
through the signal rather than concentrated at the joins. Prefer large chunks;
the VRAM-derived default is already far larger than either test.

### Separating on a remote GPU box

BS-RoFormer separates noticeably better than MDX-Net but is impractical without a
CUDA GPU. `separate-only` exists for that: run stage 3 on a rented Linux box,
copy two files back, and continue locally. Later stages read `dialogue.wav` and
`background.wav` from disk and never check how they were produced, so copied-in
stems are indistinguishable from locally separated ones.

On the local machine, extract the audio and copy it up:

```powershell
npx tsx src/cli.ts init myfilm "J:\path\to\film.mkv"
npx tsx src/cli.ts extract myfilm
scp projects\myfilm\audio.wav user@gpubox:~/redub/
```

On the remote box (Ubuntu with recent NVIDIA drivers):

```bash
sudo apt-get update && sudo apt-get install -y python3-venv ffmpeg git
git clone <this repo> redub && cd redub

python3 -m venv python/.venv
python/.venv/bin/pip install --upgrade pip
python/.venv/bin/pip install -r python/requirements.txt

# Swap the CPU ONNX Runtime for the CUDA build, and get a CUDA torch.
python/.venv/bin/pip uninstall -y onnxruntime
python/.venv/bin/pip install onnxruntime-gpu
python/.venv/bin/pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu124

# Sanity check: expect CUDAExecutionProvider and a GPU with VRAM.
python/.venv/bin/python python/hw.py

npm install
npx tsx src/cli.ts separate-only ~/redub/audio.wav \
  --out-dir ~/redub/out \
  --backend audio-separator \
  --model model_bs_roformer_ep_317_sdr_12.9755.ckpt \
  --device cuda
```

Copy exactly these two files back into `projects/<name>/`:

```
out/dialogue.wav    ->  projects/myfilm/dialogue.wav
out/background.wav  ->  projects/myfilm/background.wav
```

Nothing else needs copying; `.chunks/` is a resume cache and can be discarded.
Then continue locally from stage 4. `separate` will skip itself because both
outputs exist, and `--force` is the only thing that would re-run it.

`separate-only` also accepts `--project <name>` to write the stems straight into
`projects/<name>/`, which is convenient when running it on the same machine
against an arbitrary WAV.

## Known limitations

- **Overlapping dialogue.** Two characters talking at once become one
  transcript segment with one speaker label. The English dub will flatten it to
  a single line.
- **Separation artifacts.** Loud scenes, dense score, and sound effects that
  overlap speech all degrade the dialogue stem. Sung dialogue, crowd noise, and
  heavy reverb are worst. Expect audible artifacts in the background stem where
  dialogue was removed.
- **No lip sync.** Lines are fitted to their original time slot by duration
  only. Nothing matches mouth movement, and a line that has to be compressed to
  fit will sound faster than the actor's delivery.
- **Timing is slot-based.** If the translation genuinely needs more time than the
  original line had, something has to give: redub shortens the line, compresses
  it, or lets it run up to 0.3 s past the slot when the next line has not
  started. Anything it could not fit cleanly is listed in `fit-report.json`.
- **HTTP clone/design voices lose per-line direction.** `clone-instruct` keeps it.
- **Cantonese ASR is the weakest link.** Accuracy on 1980s Cantonese film audio,
  with period slang and a separated stem rather than a clean recording, is well
  below what the same models achieve on clean Mandarin. Budget time for fixing
  the transcript by hand in the review step. If that is still not enough, a
  hybrid (qwen-audio timing + per-segment `qwen3-asr-flash` yue text) is an
  option; it is not built yet.

### Voice modes and a real API constraint

HTTP TTS still cannot combine a custom voice with per-line delivery notes:

- `qwen3-tts-instruct-flash` accepts `instructions` but only works with the
  built-in system voices.
- `qwen3-tts-vc-2026-01-22` clones a voice but ignores instructions.
- `qwen3-tts-vd-2026-01-26` uses a designed voice but ignores instructions.
  Designed voices can only ever be bound to `qwen3-tts-vd-*` models.

`clone-instruct` uses `qwen-audio-3.0-tts-flash` over WebSocket
(`wss://{host}/api-ws/v1/inference`, run-task / continue-task / finish-task).
Cloned voices on that model accept the `instruction` parameter. Voice design is
not supported there. Build a sample with `redub clone-sample`, set
`mode: "clone-instruct"` and `samplePath` in speakers.json, then `redub voices`.

### Possible future fallback: ffmpeg's whisper filter

Recent ffmpeg builds can be configured with `--enable-whisper`, which provides a
native `whisper` audio filter. That could serve as a local ASR fallback with no
Python at all. redub does not use it: it needs a separately downloaded ggml model
file, and its timestamp granularity has not been verified against what the
pipeline needs. Noted only as an option worth revisiting.

## Layout

```
config/       models.json (every model ID), config.json (tunables), glossary.json
python/       separate.py, requirements.txt (+ requirements-whisper.txt, separate venv)
src/core/     binaries, ffmpeg, state, cache, concurrency, storage (OSS/R2), CSV, segment shaping
src/asr/      transcription providers and their wire schemas
src/stages/   one file per pipeline stage
src/schema/   zod schemas for every file redub reads or writes
projects/<n>/ all artifacts for one film, plus state.json
```

Artifacts inside a project directory, in the order they appear:

```
state.json           stage completion and source metadata
clip.mkv             trimmed working clip, only with init --start/--duration
audio.wav            extracted audio, 44.1 kHz stereo
dialogue.wav         separated speech stem
background.wav       separated music and effects stem
asr/input.flac       mono 16 kHz downmix, the file uploaded for ASR
asr/raw.json         the assembled transcript, so reshaping never re-bills
asr/responses.json   every API response verbatim (inline path only)
asr/words.json       word-level timings, used by the fit stage
segments.json        timed, speaker-labelled dialogue slots
segments.review.csv  editable transcript (speakers, text, notes)
speakers.map.csv     one row per detected voice, for naming them
review/samples/      per-speaker audition clips
translated.json      English lines plus delivery notes
speakers.json        TTS voice assignments
lines/{id}.wav       raw TTS takes (sidecar .json is the cache)
fitted/{id}.wav      time-fitted takes
fit-report.json      per-line tempo / overflow
dub_en.wav           mixed English dialogue over the background stem
<name>.redub.mkv     working video with English dub + original audio tracks
```

Every Alibaba model ID lives in `config/models.json`, never in code, with a note
recording what was verified and when.
