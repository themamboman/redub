/**
 * Stage 4: transcribe - turn the separated dialogue stem into timed, speaker
 * labelled segments.
 *
 * Runs against the dialogue stem rather than the original mix, so the ASR model
 * hears speech without music fighting it. The primary path is the asynchronous
 * file transcription API, which is the only one that returns speaker labels;
 * that requires the audio to be reachable by URL, hence an object-storage upload.
 *
 * The provider's response is archived to `asr/raw.json` before anything parses
 * it, and reused on every later run. Retuning the `segments` config, which is
 * the knob most worth experimenting with, therefore costs nothing: only
 * `--force` pays for ASR again.
 */

import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { loadConfig } from '../core/config.js';
import { resolveEndpoints } from '../core/endpoints.js';
import { duration } from '../core/ffmpeg.js';
import { withProjectLock } from '../core/lock.js';
import { log, RedubError } from '../core/log.js';
import { asrObjectKey, missingStorageVars, openStorage, storageConfigured } from '../core/storage.js';
import { Project, shouldSkip } from '../core/project.js';
import { applyGroupDetection } from './detect-group.js';
import { detectLanguageCommand } from './detect-language.js';
import { shapeSentences, toSegments } from '../core/segments.js';
import {
  ArchivedResponsesSchema,
  assembleFromResponses,
  isQwen3SyncModel,
  transcribeChunked,
} from '../asr/chunked.js';
import { encodeForAsr } from '../asr/encode.js';
import { docToSentences, transcribeFile, type ExtractedSentence } from '../asr/filetrans.js';
import { exportSpeakerSamples, summariseSpeakers, writeSpeakerMap } from '../asr/speakers.js';
import { TranscriptionDocSchema, type TranscriptionDoc } from '../asr/types.js';
import { buildVocabulary, countMissingSourceSpellings } from '../asr/vocabulary.js';
import type { Config, Glossary, Models } from '../schema/config.js';
import { SegmentsFileSchema } from '../schema/segments.js';
import { fmtDuration } from './init.js';

/**
 * Diarization is documented as unreliable beyond two hours, not merely slower,
 * so this is a hard stop rather than a warning: submitting a three-hour film and
 * discovering the failure twenty minutes later wastes far more time than it saves.
 */
const DIARIZATION_MAX_SECONDS = 2 * 3600;

/**
 * How long the upload's signed URL stays valid. The service fetches the file
 * asynchronously, possibly minutes after submission, so this has to outlast the
 * queue; six hours covers a feature-length job with room to spare while keeping
 * the exposure window short.
 */
const SIGNED_URL_SECONDS = 6 * 3600;

export interface TranscribeOptions {
  force?: boolean;
  speakers?: number;
  provider?: string;
  language?: string;
  /** Chunked-path model override, for A/B against the config default. */
  model?: string;
  reshapeOnly?: boolean;
  noDiarization?: boolean;
  noHotwords?: boolean;
  keepUpload?: boolean;
}

type Provider = 'filetrans' | 'chunked' | 'whisperLocal';

/**
 * Pick a provider. "auto" means filetrans when the selected storage backend is
 * configured, because speaker labels are worth far more than avoiding an upload.
 */
export function resolveProvider(configured: string, ossConfigured: boolean): Provider {
  if (configured !== 'auto') return configured as Provider;
  return ossConfigured ? 'filetrans' : 'chunked';
}

/**
 * Language hints, in precedence order: the --language flag, then whatever was
 * recorded for this project on a previous run, then the config default.
 *
 * Recording the choice in state.json is what makes it per-project: a rerun of a
 * Mandarin film does not silently revert to the Cantonese default.
 */
export function resolveLanguageHints(
  flag: string | undefined,
  fromState: string[] | undefined,
  fromConfig: string[],
): string[] {
  if (flag) {
    return flag
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
  }
  return fromState ?? fromConfig;
}

export async function transcribeCommand(
  name: string,
  opts: TranscribeOptions,
): Promise<void> {
  const project = new Project(name);
  await project.readState();

  const outputs = [project.segmentsPath, project.speakerMapPath];
  if (
    !opts.reshapeOnly &&
    (await shouldSkip(project, 'transcribe', outputs, opts.force ?? false))
  ) {
    log.info('transcribe already done, skipping', { hint: 'pass --force to redo' });
    return;
  }

  await withProjectLock(project.lockPath, 'transcribe', async () => {
    await runTranscribe(project, opts);
  });
}

async function runTranscribe(project: Project, opts: TranscribeOptions): Promise<void> {
  const { config, models, glossary } = await loadConfig();

  if (!existsSync(project.dialoguePath)) {
    throw new RedubError(
      `No dialogue stem at ${project.dialoguePath}.`,
      `Run: redub separate ${project.name}  (or copy stems in from a GPU box)`,
    );
  }

  await mkdir(project.asrDir, { recursive: true });
  log.stage('transcribe', `${project.dialoguePath} -> ${project.segmentsPath}`);

  // Reuse the archived transcript whenever we have one, so reshaping is free.
  // Archived raw responses are preferred over the assembled document: re-parsing
  // them picks up parser fixes, where replaying the assembled document would
  // just reproduce whatever the parser did at the time.
  let doc = opts.force ? undefined : await reassembleFromResponses(project, config);
  if (!doc && !opts.force) doc = await readCachedTranscript(project.rawTranscriptPath);

  if (doc && !opts.force) {
    log.info('reusing the archived ASR output, no API call needed');
  } else if (opts.reshapeOnly) {
    throw new RedubError(
      `--reshape-only needs an archived transcript at ${project.rawTranscriptPath}.`,
      `Run: redub transcribe ${project.name}`,
    );
  } else {
    doc = await runProvider(project, config, models, glossary, opts);
  }

  await buildSegments(project, config, doc);
}

/**
 * Rebuild the transcript from archived per-chunk API responses.
 *
 * Only the chunked provider writes these. Re-parsing the responses rather than
 * the assembled document is what makes a parser fix apply to audio already paid
 * for, which matters because this provider has to derive its own utterance
 * boundaries and so has real parsing to get wrong.
 */
async function reassembleFromResponses(
  project: Project,
  config: Config,
): Promise<TranscriptionDoc | undefined> {
  if (!existsSync(project.rawResponsesPath)) return undefined;
  try {
    const parsed = ArchivedResponsesSchema.safeParse(
      JSON.parse(await readFile(project.rawResponsesPath, 'utf8')),
    );
    if (!parsed.success) return undefined;
    const doc = assembleFromResponses(parsed.data, config.segments);
    log.debug('rebuilt the transcript from archived responses', {
      chunks: parsed.data.chunks.length,
    });
    // Keep the assembled document in step with the parser that produced it.
    await writeFile(project.rawTranscriptPath, `${JSON.stringify(doc, null, 2)}\n`, 'utf8');
    return doc;
  } catch (err) {
    log.warn('could not rebuild from archived responses', {
      error: (err as Error).message?.slice(0, 120),
    });
    return undefined;
  }
}

async function readCachedTranscript(path: string): Promise<TranscriptionDoc | undefined> {
  if (!existsSync(path)) return undefined;
  try {
    const parsed = TranscriptionDocSchema.safeParse(JSON.parse(await readFile(path, 'utf8')));
    if (parsed.success) return parsed.data;
    log.warn('the archived transcript did not validate, transcribing again');
  } catch (err) {
    log.warn('the archived transcript is unreadable, transcribing again', {
      error: (err as Error).message?.slice(0, 120),
    });
  }
  return undefined;
}

/** Write the raw response before parsing, so a schema surprise is inspectable. */
async function archiveRaw(path: string, raw: unknown): Promise<void> {
  await writeFile(path, `${JSON.stringify(raw, null, 2)}\n`, 'utf8');
  log.info('raw ASR response archived', { path });
}

async function runProvider(
  project: Project,
  config: Config,
  models: Models,
  glossary: Glossary,
  opts: TranscribeOptions,
): Promise<TranscriptionDoc> {
  const provider = resolveProvider(
    opts.provider ?? models.asr.provider,
    storageConfigured(),
  );
  if (provider === 'whisperLocal') {
    throw new RedubError(
      'The local Whisper provider is not implemented yet.',
      'Use the filetrans provider, which also gives speaker labels.',
    );
  }

  let state = await project.readState();
  if (
    !opts.language &&
    !state.asr?.detectedLanguage &&
    !(state.asr?.languageHints && state.asr.languageHints.length > 0)
  ) {
    await detectLanguageCommand(project.name);
    state = await project.readState();
  }
  const endpoints = resolveEndpoints(models.endpoints);
  const providerConfig = provider === 'filetrans' ? models.asr.filetrans : models.asr.chunked;
  let languageHints = resolveLanguageHints(
    opts.language,
    state.asr?.languageHints ?? (state.asr?.detectedLanguage ? [state.asr.detectedLanguage] : undefined),
    providerConfig.languageHints,
  );
  if (provider === 'filetrans') {
    languageHints = languageHints.map((h) => (h === 'yue' ? 'zh' : h));
  }

  const vocabulary = opts.noHotwords ? undefined : buildVocabulary(glossary);
  if (!opts.noHotwords && !vocabulary) {
    const missing = countMissingSourceSpellings(glossary);
    log.debug('no ASR hotwords built from the glossary', {
      englishOnlyEntries: missing,
      hint: 'add source-language spellings to config/glossary.json to bias recognition',
    });
  }

  // Record the language choice so reruns and later stages agree on it.
  await project.writeState({
    ...state,
    asr: { ...state.asr, languageHints, provider },
  });

  const doc =
    provider === 'filetrans'
      ? await viaFiletrans(project, config, models, endpoints, languageHints, vocabulary, opts)
      : await viaChunked(project, config, models, endpoints, languageHints, vocabulary, opts);

  return doc;
}

async function viaFiletrans(
  project: Project,
  config: Config,
  models: Models,
  endpoints: ReturnType<typeof resolveEndpoints>,
  languageHints: string[],
  vocabulary: Record<string, number> | undefined,
  opts: TranscribeOptions,
): Promise<TranscriptionDoc> {
  const storage = openStorage();
  if (!storage) {
    throw new RedubError(
      `The filetrans provider needs ${missingStorageVars().join(', ')}.`,
      'The file transcription API only accepts a URL, so the audio has to be ' +
        'hosted. Set STORAGE_PROVIDER to oss or r2 and fill in that backend\'s ' +
        'variables; see .env.example.',
    );
  }

  const diarize = models.asr.filetrans.diarizationEnabled && !opts.noDiarization;
  const seconds = await duration(project.dialoguePath, config.ffmpeg);

  if (diarize && seconds > DIARIZATION_MAX_SECONDS) {
    throw new RedubError(
      `The dialogue stem is ${fmtDuration(seconds)}, over the two-hour limit for ` +
        'speaker diarization.',
      'Split the film at a scene break and run each part as its own project, ' +
        'using `redub init <name> <video> --start HH:MM:SS --duration SEC`. Cut at ' +
        'a scene change rather than an exact hour so no line is split across parts. ' +
        'Alternatively pass --no-diarization to transcribe it in one pass and ' +
        'assign speakers by hand during review.',
    );
  }

  // Lossless, so the codec cannot cost recognition accuracy, and still about a
  // tenth the size of the 44.1 kHz stereo stem.
  log.info('encoding for upload', { codec: 'flac', channels: 1, rate: 16000 });
  const { bytes } = await encodeForAsr(project.dialoguePath, project.asrInputPath, 'flac', {
    cfg: config.ffmpeg,
  });

  const key = asrObjectKey(config.oss.prefix, project.name, 'input.flac');
  const { url } = await storage.upload(project.asrInputPath, key, {
    expiresSeconds: SIGNED_URL_SECONDS,
    contentType: 'audio/flac',
  });

  log.info('transcribing', {
    provider: 'filetrans',
    model: models.asr.filetrans.model,
    host: endpoints.host,
    duration: fmtDuration(seconds),
    mb: Math.round((bytes / 1e6) * 10) / 10,
    diarization: diarize,
    languageHints: languageHints.join(',') || 'auto',
    hotwords: vocabulary ? Object.keys(vocabulary).length : 0,
  });

  try {
    const result = await transcribeFile({
      audioUrl: url,
      model: models.asr.filetrans.model,
      languageHints,
      diarizationEnabled: diarize,
      // Left unset deliberately: auto-detection is more reliable than a guess,
      // and the parameter is only a hint even when supplied.
      speakerCount: opts.speakers,
      vocabulary,
      endpoints: {
        asrTranscription: endpoints.asrTranscription,
        tasks: endpoints.tasks,
      },
      onRawResult: (raw) => archiveRaw(project.rawTranscriptPath, raw),
    });

    if (result.billedSeconds !== undefined) {
      log.info('transcription complete', {
        taskId: result.taskId,
        billedSpeechSeconds: result.billedSeconds,
        estimatedUsd: Math.round(result.billedSeconds * 0.000035 * 10000) / 10000,
      });
    }
    return result.doc;
  } finally {
    const keep = opts.keepUpload || config.oss.keepUploads;
    if (keep) {
      log.info('keeping the uploaded audio', { provider: storage.kind, key });
    } else {
      await storage.remove(key);
    }
  }
}

async function viaChunked(
  project: Project,
  config: Config,
  models: Models,
  endpoints: ReturnType<typeof resolveEndpoints>,
  languageHints: string[],
  vocabulary: Record<string, number> | undefined,
  opts: TranscribeOptions,
): Promise<TranscriptionDoc> {
  const chunked = models.asr.chunked;
  const model = opts.model?.trim() || chunked.model;
  const qwen3 = isQwen3SyncModel(model);
  log.warn('using the synchronous ASR provider', {
    model,
    reason: storageConfigured() ? 'selected' : 'storage is not configured; filetrans will not run',
    note: qwen3
      ? 'qwen3-asr-flash does not diarize and does not return word timings'
      : 'this model does not diarize, so every speaker will be UNKNOWN',
  });
  if (qwen3 && vocabulary) {
    log.info('skipping glossary hotwords', {
      reason: 'qwen3-asr-flash has no vocabulary parameter',
    });
  }

  const tmp = await mkdtemp(join(tmpdir(), 'redub-asr-'));
  try {
    const doc = await transcribeChunked({
      audioPath: project.dialoguePath,
      model,
      languageHints,
      vocabulary: qwen3 ? undefined : vocabulary,
      maxChunkSeconds: chunked.maxChunkSeconds,
      maxChunkBytes: chunked.maxChunkBytes,
      bitrateKbps: chunked.bitrateKbps,
      // Opus, not by preference: the sync model's required `format` parameter
      // only accepts wav, mp3 or opus, and base64 makes size the binding limit.
      codec: 'opus',
      endpoint: endpoints.asrSync,
      concurrency: config.synthesize.concurrency,
      tmpDir: tmp,
      // This provider derives its own utterance boundaries, so it needs these.
      segments: config.segments,
      cfg: config.ffmpeg,
      onRawResponses: (archive) => archiveRaw(project.rawResponsesPath, archive),
    });
    // The assembled document is what later runs reshape from; the per-chunk API
    // responses sit beside it untouched.
    await archiveRaw(project.rawTranscriptPath, doc);
    return doc;
  } finally {
    await rm(tmp, { recursive: true, force: true });
  }
}

/** Reshape the transcript into segments and write the review artifacts. */
async function buildSegments(
  project: Project,
  config: Config,
  doc: TranscriptionDoc,
): Promise<void> {
  const sentences: ExtractedSentence[] = docToSentences(doc);
  if (sentences.length === 0) {
    throw new RedubError(
      'The transcript contains no speech.',
      `Listen to ${project.dialoguePath}: if it is silent or music only, stage 3 ` +
        'separated the wrong stem.',
    );
  }

  const { sentences: shaped, stats } = shapeSentences(
    sentences,
    sentences.map((s) => s.words),
    config.segments,
  );

  const segments = toSegments(shaped);
  const validatedDraft = SegmentsFileSchema.parse(segments);
  await writeFile(project.segmentsPath, `${JSON.stringify(validatedDraft, null, 2)}\n`, 'utf8');

  // Word timings live apart from segments.json: bulky, and only stage 9 uses
  // them, to shorten a line at a real word boundary.
  const words = shaped.map((s, i) => ({
    id: i,
    words: sentences
      .flatMap((orig) => orig.words)
      .filter((w) => w.start >= s.start - 0.001 && w.end <= s.end + 0.001),
  }));
  await writeFile(project.wordsPath, `${JSON.stringify(words)}\n`, 'utf8');

  await applyGroupDetection(project);
  const validated = SegmentsFileSchema.parse(JSON.parse(await readFile(project.segmentsPath, 'utf8')));

  const speakers = summariseSpeakers(validated);
  await writeSpeakerMap(project.speakerMapPath, speakers);

  const diarized = speakers.some((s) => s.speaker_id !== 'UNKNOWN');
  let samplesWritten = 0;
  if (diarized) {
    samplesWritten = await exportSpeakerSamples(
      project.dialoguePath,
      project.speakerSamplesDir,
      speakers,
      config.ffmpeg,
    );
  }

  const speechSeconds = validated.reduce((sum, s) => sum + (s.end - s.start), 0);
  const likelyGroup = validated.filter((s) => s.flag.startsWith('likely-group')).length;

  await project.markStage('transcribe', {
    segments: validated.length,
    speakers: speakers.length,
    rawSentences: stats.input,
    merged: stats.merged,
    split: stats.split,
    overlong: stats.overlong,
    speechSeconds: Math.round(speechSeconds),
    diarized,
    likelyGroup,
  });

  log.info('segments written', {
    segments: validated.length,
    speakers: speakers.length,
    speech: fmtDuration(speechSeconds),
  });
  if (likelyGroup > 0) {
    log.info('flagged likely group/chant lines for review (kind left as speech)', {
      count: likelyGroup,
      ids: validated.filter((s) => s.flag.startsWith('likely-group')).map((s) => s.id),
    });
  }
  if (stats.merged > 0 || stats.split > 0) {
    log.info('reshaped ASR output', {
      mergedAway: stats.merged,
      splitInto: stats.split,
      stillOverlong: stats.overlong,
    });
  }
  if (stats.overlong > 0) {
    log.warn('some segments are longer than the configured maximum', {
      count: stats.overlong,
      maxSeconds: config.segments.maxSegmentSeconds,
      note: 'they had no internal pause to split at; they will be hard to time-fit',
    });
  }

  printNextSteps(project, speakers.length, samplesWritten, diarized);
}

function printNextSteps(
  project: Project,
  speakerCount: number,
  samplesWritten: number,
  diarized: boolean,
): void {
  const lines: string[] = ['', `Wrote ${project.segmentsPath}`];

  if (diarized) {
    lines.push(
      '',
      `Found ${speakerCount} speaker(s). To name them:`,
      `  1. Listen to the clips in ${project.speakerSamplesDir}` +
        (samplesWritten ? ` (${samplesWritten} file(s))` : ''),
      `  2. Fill in the "name" column of ${project.speakerMapPath}`,
      `  3. Run: redub import-review ${project.name}`,
      '',
      'Leave a name blank to keep the speaker_n label. Rows are ordered by how',
      'much each voice speaks, so the leads are at the top.',
    );
  } else {
    lines.push(
      '',
      'Diarization did not run, so every segment is labelled UNKNOWN.',
      `Assign speakers in ${project.reviewCsvPath} during review.`,
    );
  }

  lines.push(
    '',
    'Retuning the segments block in config/config.json is free; the transcript is',
    'cached. Re-derive with:',
    `  redub transcribe ${project.name} --reshape-only`,
    'Only --force calls the ASR API again.',
    '',
    `Next: redub review ${project.name}`,
    '',
  );
  process.stdout.write(lines.join('\n'));
}
