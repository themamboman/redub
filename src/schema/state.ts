import { z } from 'zod';

/** Stage names, in pipeline order. `redub run` walks this list. */
export const STAGES = [
  'init',
  'extract',
  'separate',
  'transcribe',
  'review',
  'plan-voices',
  'translate',
  'voices',
  'synthesize',
  'fit',
  'mix',
] as const;

export type StageName = (typeof STAGES)[number];

export const StageRecordSchema = z.object({
  completedAt: z.string(),
  /** Free-form counters for `redub status`, e.g. segment counts. */
  stats: z.record(z.union([z.string(), z.number(), z.boolean()])).default({}),
});

export const SourceMetaSchema = z.object({
  path: z.string(),
  container: z.string().optional(),
  durationSeconds: z.number().nonnegative(),
  sizeBytes: z.number().nonnegative().optional(),
  video: z
    .object({
      codec: z.string().optional(),
      width: z.number().optional(),
      height: z.number().optional(),
      frameRate: z.string().optional(),
    })
    .optional(),
    audio: z
    .object({
      streamIndex: z.number(),
      codec: z.string().optional(),
      channels: z.number().optional(),
      sampleRate: z.string().optional(),
      language: z.string().optional(),
      title: z.string().optional(),
    })
    .optional(),
  /** Set when init produced a trimmed working clip via --start/--duration. */
  trim: z
    .object({
      start: z.string(),
      durationSeconds: z.number().positive(),
      clipPath: z.string(),
    })
    .optional(),
});

export type SourceMeta = z.infer<typeof SourceMetaSchema>;

export const StateSchema = z.object({
  name: z.string().min(1),
  createdAt: z.string(),
  redubVersion: z.string(),
  source: SourceMetaSchema,
  /** The media the pipeline actually operates on: the trim clip if any, else the source. */
  workingVideo: z.string(),
  /**
   * Per-project transcription settings, recorded on the first run so that a
   * rerun keeps the same choices. Without this a non-Cantonese film would
   * silently revert to the config default on every rerun.
   */
  asr: z
    .object({
      languageHints: z.array(z.string()).optional(),
      provider: z.string().optional(),
      /** Set by detect-language: `zh` (Mandarin) or `yue` (Cantonese). */
      detectedLanguage: z.string().optional(),
      detectedLanguageLabel: z.string().optional(),
    })
    .optional(),
  /**
   * Spoken language of the dub, sent as TTS `language_type` (e.g. "English").
   * Copied from config.synthesize.languageType at init; edit per project.
   */
  targetLanguage: z.string().optional(),
  stages: z.record(StageRecordSchema).default({}),
});

export type State = z.infer<typeof StateSchema>;
