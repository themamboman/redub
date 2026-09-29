/**
 * Synchronous ASR via `qwen-audio-3.0-asr-flash`, the fallback for when there is
 * no OSS bucket to upload to.
 *
 * This model takes audio inline as a base64 data URI, which removes the hosting
 * requirement but imposes two hard caps: five minutes and ten megabytes per
 * request. Long audio is therefore cut into chunks, and each chunk's timestamps
 * are shifted back onto the film's timeline.
 *
 * It does NOT diarize - confirmed across three separate doc pages - so every
 * segment from this path is labelled UNKNOWN and speakers have to be assigned by
 * hand during review. That is the whole reason the filetrans path is preferred.
 *
 * Chunk boundaries are placed inside detected silence rather than at exact
 * five-minute marks, because a cut through a word loses it: neither chunk has
 * enough of it to recognise, and the transcript gets a hole at every boundary.
 */

import { readFile, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { z } from 'zod';
import { detectSilence, duration, type SilenceRange } from '../core/ffmpeg.js';
import { log } from '../core/log.js';
import { mapPool, withRetry } from '../core/pool.js';
import {
  sentencesFromWords,
  type SegmentOptions,
  type WordTiming,
} from '../core/segments.js';
import { postJson } from '../core/dashscope.js';
import type { BinaryConfig } from '../core/binaries.js';
import {
  assertFitsBase64,
  encodeForAsr,
  extensionFor,
  mimeFor,
  syncFormatFor,
  type AsrCodec,
} from './encode.js';
import { SyncAsrResponseSchema, textFromQwen3Sync, type RawSentence, type TranscriptionDoc } from './types.js';

export interface ChunkPlan {
  index: number;
  start: number;
  end: number;
  /** True when the boundary landed in silence rather than being forced. */
  cutInSilence: boolean;
}

/**
 * Plan chunk boundaries, preferring the middle of a silent stretch.
 *
 * Walks forward from the current position, looking for the latest silence that
 * both starts after a useful minimum and ends before the hard cap. Taking the
 * latest such silence keeps the chunk count down, which matters because each
 * chunk is a billed request.
 */
export function planChunks(
  totalSeconds: number,
  silences: readonly SilenceRange[],
  maxChunkSeconds: number,
  /** Do not produce a chunk shorter than this unless it is the last one. */
  minChunkSeconds = Math.min(30, maxChunkSeconds / 2),
): ChunkPlan[] {
  const chunks: ChunkPlan[] = [];
  let start = 0;
  let index = 0;

  while (start < totalSeconds - 0.01) {
    const hardEnd = Math.min(start + maxChunkSeconds, totalSeconds);

    // Last chunk: nothing left to cut against.
    if (hardEnd >= totalSeconds - 0.01) {
      chunks.push({ index, start, end: totalSeconds, cutInSilence: true });
      break;
    }

    const usable = silences
      .filter((s) => {
        const mid = (s.start + s.end) / 2;
        return mid > start + minChunkSeconds && mid < hardEnd;
      })
      .sort((a, b) => (a.start + a.end) / 2 - (b.start + b.end) / 2);

    const chosen = usable[usable.length - 1];
    // Cutting in the middle of the silence leaves breathing room on both sides,
    // so neither chunk starts or ends mid-breath.
    const end = chosen ? (chosen.start + chosen.end) / 2 : hardEnd;

    chunks.push({ index, start, end, cutInSilence: chosen !== undefined });
    start = end;
    index++;
  }

  return chunks;
}

export interface ChunkedRequest {
  audioPath: string;
  model: string;
  languageHints: string[];
  vocabulary?: Record<string, number>;
  maxChunkSeconds: number;
  maxChunkBytes: number;
  bitrateKbps: number;
  codec: AsrCodec;
  endpoint: string;
  concurrency: number;
  tmpDir: string;
  /** Shapes utterance boundaries, which this provider has to derive itself. */
  segments: SegmentOptions;
  cfg?: BinaryConfig;
  /** Receives every API response verbatim, for archiving before parsing. */
  onRawResponses?: (archive: {
    model: string;
    totalSeconds: number;
    chunks: ArchivedChunk[];
  }) => Promise<void>;
}

const RETRY = { maxRetries: 4, baseMs: 1000, maxMs: 30_000 };

/**
 * True for the synchronous Qwen3 ASR model, not the filetrans sibling.
 *
 * The request and response are a different shape from qwen-audio-3.0-asr-flash:
 * language is a single `asr_options.language` string (and `yue` is valid), audio
 * is `content[].audio`, and the transcript comes back as choices[].message with
 * no word timings.
 */
export function isQwen3SyncModel(model: string): boolean {
  return /^qwen3-asr-flash($|-)/.test(model) && !model.includes('filetrans');
}

export interface SyncAsrBodyInput {
  model: string;
  dataUri: string;
  codec: AsrCodec;
  languageHints: string[];
  vocabulary?: Record<string, number>;
}

/** Build the JSON body for one synchronous ASR request. */
export function buildSyncAsrBody(input: SyncAsrBodyInput): Record<string, unknown> {
  if (isQwen3SyncModel(input.model)) {
    const asr_options: Record<string, unknown> = {};
    // Exactly one language. `yue` is valid here; `zh` is documented as
    // Mandarin/Sichuanese/Minnan/Wu and explicitly excludes Cantonese.
    const language = input.languageHints[0];
    if (language) asr_options.language = language;
    return {
      model: input.model,
      input: {
        messages: [
          {
            role: 'user',
            content: [{ audio: input.dataUri }],
          },
        ],
      },
      parameters: { asr_options },
    };
  }

  const parameters: Record<string, unknown> = {
    // Required, and a closed set: wav, mp3 or opus.
    format: syncFormatFor(input.codec),
  };
  if (input.languageHints.length > 0) parameters.language_hints = input.languageHints.slice(0, 4);
  if (input.vocabulary) parameters.vocabulary = input.vocabulary;

  return {
    model: input.model,
    input: {
      messages: [
        {
          role: 'user',
          content: [
            {
              type: 'input_audio',
              // Both the type tag and the sibling object are required.
              input_audio: { data: input.dataUri },
            },
          ],
        },
      ],
    },
    parameters,
  };
}

/** One chunk's raw API response, plus where it sat on the timeline. */
export interface ArchivedChunk {
  chunk: number;
  start: number;
  end: number;
  cutInSilence?: boolean;
  response: unknown;
}

export const ArchivedResponsesSchema = z.object({
  model: z.string().optional(),
  totalSeconds: z.number().optional(),
  chunks: z.array(
    z.object({
      chunk: z.number(),
      start: z.number(),
      end: z.number(),
      cutInSilence: z.boolean().optional(),
      response: z.unknown(),
    }),
  ),
});

export interface ChunkResult {
  sentences: Array<RawSentence & { words?: WordTiming[] }>;
  /** The API response verbatim, archived before parsing. */
  raw: unknown;
}

/** Transcribe one chunk and shift its timings onto the film's timeline. */
async function transcribeChunk(
  req: ChunkedRequest,
  chunk: ChunkPlan,
): Promise<ChunkResult> {
  const encoded = join(req.tmpDir, `chunk-${chunk.index}${extensionFor(req.codec)}`);
  const { bytes } = await encodeForAsr(req.audioPath, encoded, req.codec, {
    startSeconds: chunk.start,
    durationSeconds: chunk.end - chunk.start,
    bitrateKbps: req.bitrateKbps,
    cfg: req.cfg,
  });

  // Checked before sending: the cap is on the base64 payload, so a chunk that
  // looks fine on disk can still be over.
  assertFitsBase64(bytes, req.maxChunkBytes, `chunk ${chunk.index}`);

  const b64 = (await readFile(encoded)).toString('base64');
  const dataUri = `data:${mimeFor(req.codec)};base64,${b64}`;
  const body = buildSyncAsrBody({
    model: req.model,
    dataUri,
    codec: req.codec,
    languageHints: req.languageHints,
    vocabulary: req.vocabulary,
  });

  const raw = await withRetry(`asr chunk ${chunk.index}`, () => postJson(req.endpoint, body), RETRY);
  await rm(encoded, { force: true });

  return { sentences: parseChunkResponse(raw, chunk, req.segments), raw };
}

/**
 * Turn one raw API response into utterances on the film's timeline.
 *
 * Pure, and the single parser for this provider: both the live path and a
 * re-derive from the archived responses go through here, so a parser fix applies
 * to already-paid-for audio and the two can never drift apart.
 */
export function parseChunkResponse(
  raw: unknown,
  chunk: { index: number; start: number; end: number },
  segments: SegmentOptions,
): Array<RawSentence & { words?: WordTiming[] }> {
  const parsed = SyncAsrResponseSchema.safeParse(raw);
  if (!parsed.success) {
    const qwen3 = textFromQwen3Sync(raw);
    if (qwen3) {
      log.warn('chunk has transcript text but no word timings', {
        chunk: chunk.index,
        note: 'qwen3-asr-flash does not return per-word timestamps',
      });
      return [{ start: chunk.start, end: chunk.end, text: qwen3 }];
    }
    log.warn('unexpected sync ASR response, skipping chunk', {
      chunk: chunk.index,
      body: JSON.stringify(raw).slice(0, 200),
    });
    return [];
  }

  // The fields appear both at the top level and under `output`; prefer `output`.
  const out = parsed.data.output ?? parsed.data;
  const apiSentences = out.sentence
    ? Array.isArray(out.sentence)
      ? out.sentence
      : [out.sentence]
    : [];

  // Measured behaviour, not what the field name suggests: this model returns the
  // WHOLE request as one "sentence" spanning the entire chunk, with real
  // per-word timings underneath. Taking begin_time/end_time at face value gives
  // one unusable segment per chunk, so utterances are rebuilt from the words.
  const words: WordTiming[] = apiSentences.flatMap((s) =>
    (s.words ?? []).map((w) => ({
      start: chunk.start + w.begin_time / 1000,
      end: chunk.start + w.end_time / 1000,
      text: w.text,
      punctuation: w.punctuation,
    })),
  );

  if (words.length > 0) return sentencesFromWords(words, segments);

  // No word timings: fall back to whatever sentence spans were given, and only
  // then to untimed text, rather than dropping dialogue entirely.
  const spans = apiSentences
    .map((s) => ({
      start: chunk.start + s.begin_time / 1000,
      end: chunk.start + s.end_time / 1000,
      text: (s.text ?? '').trim(),
    }))
    .filter((s) => s.text.length > 0 && s.end > s.start);

  if (spans.length > 0) return spans;

  const text = out.text?.trim();
  if (text) {
    log.warn('chunk returned text with no timings at all', { chunk: chunk.index });
    return [{ start: chunk.start, end: chunk.end, text }];
  }

  // qwen3-asr-flash uses choices[].message.content and has no word timings.
  const qwen3 = textFromQwen3Sync(raw);
  if (qwen3) {
    log.warn('chunk has transcript text but no word timings', {
      chunk: chunk.index,
      note: 'qwen3-asr-flash does not return per-word timestamps',
    });
    return [{ start: chunk.start, end: chunk.end, text: qwen3 }];
  }
  return [];
}

/**
 * Rebuild the transcript document from archived raw responses, with no API call.
 *
 * This is what makes the chunked path's cache genuinely useful: the archived
 * responses are the source of truth, so re-deriving picks up parser improvements
 * rather than replaying an old parse of them.
 */
export function assembleFromResponses(
  archived: z.infer<typeof ArchivedResponsesSchema>,
  segments: SegmentOptions,
): TranscriptionDoc {
  const sentences = archived.chunks
    .flatMap((c) =>
      parseChunkResponse(c.response, { index: c.chunk, start: c.start, end: c.end }, segments),
    )
    .sort((a, b) => a.start - b.start);

  const totalSeconds =
    archived.totalSeconds ?? Math.max(0, ...archived.chunks.map((c) => c.end));

  return buildDoc(sentences, totalSeconds);
}

/** Assemble utterances into the document shape the async API also produces. */
function buildDoc(
  sentences: Array<RawSentence & { words?: WordTiming[] }>,
  totalSeconds: number,
): TranscriptionDoc {
  return {
    transcripts: [
      {
        channel_id: 0,
        text: sentences.map((s) => s.text).join(' '),
        sentences: sentences.map((s, i) => ({
          begin_time: Math.round(s.start * 1000),
          end_time: Math.round(s.end * 1000),
          text: s.text,
          sentence_id: i + 1,
          words: (s.words ?? []).map((w) => ({
            begin_time: Math.round(w.start * 1000),
            end_time: Math.round(w.end * 1000),
            text: w.text,
            punctuation: w.punctuation ?? '',
          })),
        })),
      },
    ],
    properties: {
      original_duration_in_milliseconds: Math.round(totalSeconds * 1000),
      channels: [0],
    },
  };
}

/**
 * Transcribe a whole file in chunks.
 *
 * Returns the same document shape the async API produces, so downstream code and
 * the archived `raw.json` do not have to care which provider ran.
 */
export async function transcribeChunked(req: ChunkedRequest): Promise<TranscriptionDoc> {
  const totalSeconds = await duration(req.audioPath, req.cfg);

  log.info('finding silence for chunk boundaries', {
    seconds: Math.round(totalSeconds),
  });
  const silences = await detectSilence(req.audioPath, {
    noiseDb: -35,
    minDurationSeconds: 0.4,
    cfg: req.cfg,
  });

  const chunks = planChunks(totalSeconds, silences, req.maxChunkSeconds);
  const forced = chunks.filter((c) => !c.cutInSilence).length;
  log.info('chunk plan', {
    chunks: chunks.length,
    silencesFound: silences.length,
    forcedCuts: forced,
  });
  if (forced > 0) {
    log.warn('some chunk boundaries had to be cut mid-speech', {
      count: forced,
      note: 'expect a dropped word at those points',
    });
  }

  let done = 0;
  const perChunk = await mapPool(chunks, req.concurrency, async (chunk) => {
    const result = await transcribeChunk(req, chunk);
    done++;
    log.progress(`transcribed chunk ${done}/${chunks.length}`);
    return result;
  });
  log.progressDone();

  const sentences = perChunk
    .flatMap((r) => r.sentences)
    .sort((a, b) => a.start - b.start);

  // Every response verbatim, so a re-derive never needs the API again and an
  // unexpected shape can be inspected rather than guessed at.
  await req.onRawResponses?.({
    model: req.model,
    totalSeconds,
    chunks: chunks.map((c, i) => ({
      chunk: c.index,
      start: c.start,
      end: c.end,
      cutInSilence: c.cutInSilence,
      response: perChunk[i]?.raw ?? null,
    })),
  });

  return buildDoc(sentences, totalSeconds);
}
