import { z } from 'zod';

export const SegmentKindSchema = z.enum(['speech', 'nonverbal', 'group']);
export type SegmentKind = z.infer<typeof SegmentKindSchema>;
export const GroupModeSchema = z.enum(['', 'group-synth']).default('');
export type GroupMode = z.infer<typeof GroupModeSchema>;

/** A single line of dialogue with its slot in the film's timeline. */
export const SegmentSchema = z.object({
  id: z.number().int().nonnegative(),
  start: z.number().nonnegative(),
  end: z.number().nonnegative(),
  text_original: z.string(),
  /** Display name after review (or speaker_N / UNKNOWN before naming). */
  speaker: z.string().default('UNKNOWN'),
  /**
   * Immutable diarization id (`speaker_0`, …, or UNKNOWN). import-review maps
   * names from this field via speakers.map.csv and never overwrites it.
   */
  diarized_speaker: z.string().optional(),
  notes: z.string().default(''),
  /**
   * speech (default) is translated and synthesized. nonverbal (shouts, kiai,
   * laughter) and group (chants, several people at once) pass through from the
   * original dialogue stem, unless group mode is group-synth.
   */
  kind: SegmentKindSchema.default('speech'),
  /** Detector suggestion only; never applied as kind. `likely-group` plus a reason. */
  flag: z.string().default(''),
  /** Empty (pass-through) or group-synth. Ignored unless kind is group. */
  mode: z.string().default(''),
  /** Comma-separated TTS voices for group-synth. Empty means preset fallbacks. */
  voices: z.string().default(''),
  /** Group row that reuses the English of this leader segment id. */
  repeat_of: z.number().int().nonnegative().optional(),
});

export type Segment = z.infer<typeof SegmentSchema>;

export const SegmentsFileSchema = z
  .array(SegmentSchema)
  .superRefine((segments, ctx) => {
    segments.forEach((s, i) => {
      if (s.end <= s.start) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: [i, 'end'],
          message: `segment ${s.id}: end (${s.end}) must be greater than start (${s.start})`,
        });
      }
    });
  });

/** Written by translate; adds the English line and its delivery direction. */
export const TranslatedSegmentSchema = SegmentSchema.extend({
  text_en: z.string().default(''),
  delivery: z.string().default(''),
  /** When true, skip TTS and pass the original dialogue stem through at mix. */
  nonverbal: z.boolean().default(false),
});

export type TranslatedSegment = z.infer<typeof TranslatedSegmentSchema>;

export const TranslatedFileSchema = z.array(TranslatedSegmentSchema);

/** One diarized speaker, for the review mapping step. */
export const SpeakerMapRowSchema = z.object({
  speaker_id: z.string().min(1),
  line_count: z.number().int().nonnegative(),
  first_timestamp: z.string(),
  sample_text: z.string(),
  /** Filled in by the user; blank means "not yet identified". */
  name: z.string().default(''),
});

export type SpeakerMapRow = z.infer<typeof SpeakerMapRowSchema>;
