/**
 * Wire schemas for the Model Studio ASR APIs.
 *
 * Verified against the international docs for
 * `qwen-audio-3.0-asr-flash-filetrans` (2026-09-15). Two traps worth knowing:
 *
 *  - All time fields in the transcription document are integer MILLISECONDS.
 *    The only seconds-valued field anywhere is `usage.duration` on the poll
 *    response, which is billing, not timing.
 *  - The doc's prose table abbreviates three keys (`content_duration`,
 *    `original_duration`, `transcript`) relative to the JSON the API actually
 *    emits. The names below follow the JSON examples, which match across the
 *    English, Chinese and Paraformer pages.
 *
 * Everything is `passthrough()` so that fields added later flow into the raw
 * transcript we archive on disk, rather than being silently dropped.
 */

import { z } from 'zod';

/** Non-terminal states mean keep polling. */
export const TASK_STATUS = [
  'PENDING',
  'RUNNING',
  'SUCCEEDED',
  'FAILED',
  'CANCELED',
  'UNKNOWN',
] as const;

export type TaskStatus = (typeof TASK_STATUS)[number];

export const TERMINAL_STATUSES: ReadonlySet<string> = new Set([
  'SUCCEEDED',
  'FAILED',
  'CANCELED',
  // Not documented as terminal, but it means "no such task", so polling on
  // would just burn quota until the timeout.
  'UNKNOWN',
]);

export const SubmitResponseSchema = z
  .object({
    output: z
      .object({
        task_id: z.string().min(1),
        task_status: z.string().optional(),
      })
      .passthrough(),
    request_id: z.string().optional(),
  })
  .passthrough();

const SubtaskResultSchema = z
  .object({
    file_url: z.string().optional(),
    transcription_url: z.string().optional(),
    subtask_status: z.string().optional(),
    /** Present only when the subtask failed. */
    code: z.string().optional(),
    message: z.string().optional(),
  })
  .passthrough();

export const TaskOutputSchema = z
  .object({
    task_id: z.string().optional(),
    task_status: z.string(),
    submit_time: z.string().optional(),
    scheduled_time: z.string().optional(),
    end_time: z.string().optional(),
    results: z.array(SubtaskResultSchema).optional(),
    task_metrics: z
      .object({
        TOTAL: z.number().optional(),
        SUCCEEDED: z.number().optional(),
        FAILED: z.number().optional(),
      })
      .passthrough()
      .optional(),
    /** Present on request-level failure. */
    code: z.string().optional(),
    message: z.string().optional(),
  })
  .passthrough();

export type TaskOutput = z.infer<typeof TaskOutputSchema>;

// --- the transcription document at transcription_url ---

/**
 * A speaker index that may legitimately arrive as null.
 *
 * The synchronous model emits `"speaker_id": null` on every sentence and word
 * rather than omitting the field, since it cannot diarize. Plain `coerce.number`
 * would turn that null into 0 and invent a "speaker_0" for the whole film, so
 * null has to map to undefined explicitly. Coercion is kept for the string case
 * because sibling models quote the index.
 */
const SpeakerIdSchema = z
  .union([z.number(), z.string(), z.null()])
  .optional()
  .transform((v) => {
    if (v === null || v === undefined || v === '') return undefined;
    const n = Number(v);
    return Number.isFinite(n) ? Math.trunc(n) : undefined;
  });

export const AsrWordSchema = z
  .object({
    begin_time: z.number(),
    end_time: z.number(),
    text: z.string(),
    punctuation: z.string().default(''),
    speaker_id: SpeakerIdSchema,
    confidence: z.number().optional(),
  })
  .passthrough();

export const AsrSentenceSchema = z
  .object({
    begin_time: z.number(),
    end_time: z.number(),
    text: z.string(),
    sentence_id: z.number().optional(),
    /** Integer, 0-based. Absent or null unless diarization actually ran. */
    speaker_id: SpeakerIdSchema,
    words: z.array(AsrWordSchema).optional(),
  })
  .passthrough();

export const AsrTranscriptSchema = z
  .object({
    channel_id: z.number().default(0),
    content_duration_in_milliseconds: z.number().optional(),
    text: z.string().default(''),
    sentences: z.array(AsrSentenceSchema).default([]),
  })
  .passthrough();

export const TranscriptionDocSchema = z
  .object({
    file_url: z.string().optional(),
    properties: z
      .object({
        audio_format: z.string().optional(),
        channels: z.array(z.number()).optional(),
        original_sampling_rate: z.number().optional(),
        original_duration_in_milliseconds: z.number().optional(),
      })
      .passthrough()
      .optional(),
    transcripts: z.array(AsrTranscriptSchema).default([]),
  })
  .passthrough();

export type TranscriptionDoc = z.infer<typeof TranscriptionDocSchema>;
export type AsrSentence = z.infer<typeof AsrSentenceSchema>;

/**
 * The synchronous model's response, a different shape entirely: the transcript is
 * inline, `sentence` is a single object rather than an array, and there is no
 * `choices` field.
 *
 * Observed on the wire: `sentence` and `text` appear BOTH at the top level and
 * under `output`, so both positions are typed and the caller prefers `output`.
 * `sentence` is accepted as an array too, defensively.
 */
const SyncPayloadSchema = z.object({
  text: z.string().optional(),
  sentence: z.union([AsrSentenceSchema, z.array(AsrSentenceSchema)]).optional(),
});

export const SyncAsrResponseSchema = SyncPayloadSchema.extend({
  output: SyncPayloadSchema.passthrough().optional(),
  usage: z.object({ duration: z.number().optional() }).passthrough().optional(),
  request_id: z.string().optional(),
}).passthrough();

/**
 * Synchronous `qwen3-asr-flash` response. Same endpoint as qwen-audio, different
 * payload: the transcript is in choices[].message.content, with language and
 * emotion in annotations. There are no word timings in the documented schema.
 */
export const Qwen3SyncResponseSchema = z
  .object({
    output: z
      .object({
        choices: z
          .array(
            z
              .object({
                message: z
                  .object({
                    content: z
                      .union([
                        z.string(),
                        z.array(z.object({ text: z.string().optional() }).passthrough()),
                      ])
                      .optional(),
                    annotations: z
                      .array(
                        z
                          .object({
                            language: z.string().optional(),
                            emotion: z.string().optional(),
                          })
                          .passthrough(),
                      )
                      .optional(),
                  })
                  .passthrough()
                  .optional(),
              })
              .passthrough(),
          )
          .optional(),
      })
      .passthrough()
      .optional(),
    usage: z.object({ seconds: z.number().optional() }).passthrough().optional(),
    request_id: z.string().optional(),
  })
  .passthrough();

export function textFromQwen3Sync(raw: unknown): string | undefined {
  const parsed = Qwen3SyncResponseSchema.safeParse(raw);
  if (!parsed.success) return undefined;
  const content = parsed.data.output?.choices?.[0]?.message?.content;
  if (typeof content === 'string') {
    const t = content.trim();
    return t.length > 0 ? t : undefined;
  }
  if (!Array.isArray(content)) return undefined;
  const text = content
    .map((c) => c.text ?? '')
    .join('')
    .trim();
  return text.length > 0 ? text : undefined;
}

/**
 * What the rest of the pipeline consumes, regardless of which provider ran.
 * Times are SECONDS here; conversion happens at the provider boundary so no
 * downstream code has to remember the units.
 */
export interface RawSentence {
  start: number;
  end: number;
  text: string;
  /** Undefined when the provider did not diarize. */
  speakerId?: number;
}
