import { z } from 'zod';

/**
 * Schemas for config/config.json and config/models.json.
 *
 * Keys beginning with `$` are documentation inside the JSON files and are
 * stripped before validation, so contributors can annotate config freely
 * without the schema rejecting it.
 */

export function stripComments<T>(value: T): T {
  if (Array.isArray(value)) return value.map(stripComments) as unknown as T;
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (k.startsWith('$')) continue;
      out[k] = stripComments(v);
    }
    return out as T;
  }
  return value;
}

export const BinaryConfigSchema = z.object({
  ffmpegPath: z.string().nullable().default(null),
  ffprobePath: z.string().nullable().default(null),
});

export const ConfigSchema = z.object({
  ffmpeg: BinaryConfigSchema.default({ ffmpegPath: null, ffprobePath: null }),
  python: z
    .object({
      pythonPath: z.string().nullable().default(null),
      venvDir: z.string().default('python/.venv'),
      /**
       * Separate environment for the optional local ASR fallback. Isolated
       * because faster-whisper depends on plain onnxruntime, which conflicts
       * with the DirectML build separation needs.
       */
      whisperVenvDir: z.string().default('python/.venv-whisper'),
      /**
       * Isolated SpeechBrain ECAPA environment for diarize-check. Separate
       * because it installs CPU torch and must not share site-packages with
       * onnxruntime-directml.
       */
      embedVenvDir: z.string().default('python/.venv-embed'),
    })
    .default({
      pythonPath: null,
      venvDir: 'python/.venv',
      whisperVenvDir: 'python/.venv-whisper',
      embedVenvDir: 'python/.venv-embed',
    }),
  audio: z
    .object({
      extractSampleRate: z.number().int().positive().default(44100),
      extractChannels: z.number().int().min(1).max(2).default(2),
      workSampleRate: z.number().int().positive().default(44100),
    })
    .default({ extractSampleRate: 44100, extractChannels: 2, workSampleRate: 44100 }),
  separation: z
    .object({
      backend: z.enum(['audio-separator', 'demucs']).default('audio-separator'),
      audioSeparatorModel: z.string().default('UVR-MDX-NET-Voc_FT.onnx'),
      audioSeparatorModelDir: z.string().default('.cache/separator-models'),
      demucsModel: z.string().default('htdemucs'),
      /** "auto" prefers CUDA, then DirectML, then CPU. */
      device: z.enum(['auto', 'directml', 'cuda', 'cpu']).default('auto'),
      /** 0 derives the chunk length from detected VRAM. */
      chunkSeconds: z.number().int().nonnegative().default(0),
      crossfadeSeconds: z.number().positive().default(1),
      /** MDX spectrogram segment size. Lower uses less memory. */
      segmentSize: z.number().int().positive().default(256),
      /** demucs segment length in seconds. */
      demucsSegment: z.number().int().positive().default(7),
      /** 0 selects the physical core count. */
      threads: z.number().int().nonnegative().default(0),
      /** Keep per-chunk stems after assembly, for debugging seams. */
      keepChunks: z.boolean().default(false),
      /**
       * After MDX recovery, duck the background mid channel during ASR speech
       * windows. Off by default: it also ducks centre music/effects, and a
       * mono source has no sides left. The sanity gate always scores the
       * un-ducked stems (mix-like, swap, and adjacent-background preserve).
       */
      duckCenterDuringSpeech: z.boolean().default(false),
    })
    .default({
      backend: 'audio-separator',
      audioSeparatorModel: 'UVR-MDX-NET-Voc_FT.onnx',
      audioSeparatorModelDir: '.cache/separator-models',
      demucsModel: 'htdemucs',
      device: 'auto',
      chunkSeconds: 0,
      crossfadeSeconds: 1,
      segmentSize: 256,
      demucsSegment: 7,
      threads: 0,
      keepChunks: false,
      duckCenterDuringSpeech: false,
    }),
  segments: z
    .object({
      minSegmentSeconds: z.number().positive().default(1.2),
      maxSegmentSeconds: z.number().positive().default(12),
      mergeGapSeconds: z.number().nonnegative().default(0.35),
    })
    .default({ minSegmentSeconds: 1.2, maxSegmentSeconds: 12, mergeGapSeconds: 0.35 }),
  groupDetect: z
    .object({
      /**
       * Flag when combined score >= this. Default 45 was calibrated on the
       * zu3 cult chant only and is not held-out validated.
       */
      minScore: z.number().min(0).max(100).default(45),
      /**
       * Unattended runs set kind=group (with split-suggest children) only for a
       * role=crowd row at or above minParentScore with at least minAudioPoints
       * of multi-voice audio evidence; children become group-synth at or above
       * minChildScore. Calibrated on one chant; provisional.
       */
      autoApply: z
        .object({
          enabled: z.boolean().default(true),
          minParentScore: z.number().min(0).max(100).default(75),
          minAudioPoints: z.number().min(0).max(40).default(20),
          minChildScore: z.number().min(0).max(100).default(90),
        })
        .default({}),
    })
    .default({ minScore: 45 }),
  oss: z
    .object({
      prefix: z.string().default('redub'),
      keepUploads: z.boolean().default(false),
    })
    .default({ prefix: 'redub', keepUploads: false }),
  translate: z
    .object({
      batchSize: z.number().int().positive().default(40),
      contextSize: z.number().int().nonnegative().default(10),
      wordsPerSecond: z.number().positive().default(2.5),
    })
    .default({ batchSize: 40, contextSize: 10, wordsPerSecond: 2.5 }),
  synthesize: z
    .object({
      concurrency: z.number().int().positive().default(3),
      maxRetries: z.number().int().nonnegative().default(5),
      backoffBaseMs: z.number().int().positive().default(1000),
      backoffMaxMs: z.number().int().positive().default(60000),
      /** Spoken language sent as TTS `language_type`. Project state can override. */
      languageType: z.string().default('English'),
    })
    .default({
      concurrency: 3,
      maxRetries: 5,
      backoffBaseMs: 1000,
      backoffMaxMs: 60000,
      languageType: 'English',
    }),
  fit: z
    .object({
      tailToleranceSeconds: z.number().nonnegative().default(0.3),
      compressMaxRatio: z.number().positive().default(1.25),
      reshortenAttempts: z.number().int().nonnegative().default(1),
      preferRubberband: z.boolean().default(true),
    })
    .default({
      tailToleranceSeconds: 0.3,
      compressMaxRatio: 1.25,
      reshortenAttempts: 1,
      preferRubberband: true,
    }),
  mix: z
    .object({
      targetLufs: z.number().default(-16),
      renderBlockSeconds: z.number().positive().default(30),
      /** Hard cap on per-ffmpeg line inputs; extra overlapping lines are submixed first. */
      maxInputsPerGraph: z.number().int().positive().default(16),
      duckBackground: z.boolean().default(false),
      duckReductionDb: z.number().nonnegative().default(6),
      originalAudioLanguage: z.string().default('yue'),
      dubAudioLanguage: z.string().default('eng'),
    })
    .default({
      targetLufs: -16,
      renderBlockSeconds: 30,
      maxInputsPerGraph: 16,
      duckBackground: false,
      duckReductionDb: 6,
      originalAudioLanguage: 'yue',
      dubAudioLanguage: 'eng',
    }),
  logging: z.object({ verbose: z.boolean().default(false) }).default({ verbose: false }),
});

export type Config = z.infer<typeof ConfigSchema>;

const SampleRequirementsSchema = z
  .object({
    channels: z.string().optional(),
    minSampleRate: z.number().optional(),
    maxSeconds: z.number().optional(),
    maxBytes: z.number().optional(),
  })
  .passthrough();

export const EndpointPathsSchema = z.object({
  compatibleMode: z.string().startsWith('/'),
  asrTranscription: z.string().startsWith('/'),
  asrSync: z.string().startsWith('/'),
  tasks: z.string().startsWith('/'),
  ttsSynthesis: z.string().startsWith('/'),
  voiceCustomization: z.string().startsWith('/'),
});

export type EndpointPaths = z.infer<typeof EndpointPathsSchema>;

export const ModelsSchema = z.object({
  endpoints: z.object({
    /** Bare hostname used when DASHSCOPE_HOST is unset. */
    defaultHost: z.string().min(1).default('dashscope-intl.aliyuncs.com'),
    paths: EndpointPathsSchema,
  }),
  llm: z.object({
    model: z.string().min(1),
    temperature: z.number().min(0).max(2).default(0.3),
    maxRetries: z.number().int().nonnegative().default(1),
  }),
  asr: z.object({
    provider: z.enum(['auto', 'filetrans', 'chunked', 'whisperLocal']).default('auto'),
    filetrans: z.object({
      model: z.string().min(1),
      /** "zh" covers Cantonese; "yue" is not a valid code for this model. */
      languageHints: z.array(z.string()).default(['zh']),
      diarizationEnabled: z.boolean().default(true),
    }),
    chunked: z.object({
      model: z.string().min(1),
      languageHints: z.array(z.string()).default(['zh']),
      maxChunkSeconds: z.number().positive().default(270),
      /** Applies to the base64 payload, not the file on disk. */
      maxChunkBytes: z.number().positive().default(9_500_000),
      bitrateKbps: z.number().positive().default(32),
    }),
    whisperLocal: z.object({
      model: z.string().default('large-v3'),
      language: z.string().default('yue'),
      computeType: z.string().default('int8'),
      device: z.string().default('cpu'),
      beamSize: z.number().int().positive().default(5),
    }),
  }),
  tts: z.object({
    defaultMode: z.enum(['preset', 'clone', 'design', 'clone-instruct']).default('clone-instruct'),
    preset: z.object({
      model: z.string().min(1),
      supportsInstructions: z.boolean(),
      languageType: z.string().default('English'),
      optimizeInstructions: z.boolean().default(true),
      maxCharsPerRequest: z.number().int().positive().default(600),
    }),
    clone: z.object({
      model: z.string().min(1),
      supportsInstructions: z.boolean(),
      enrollment: z.object({
        model: z.string().min(1),
        action: z.string().min(1),
        audioInput: z.enum(['base64', 'url']),
        language: z.string().default('en'),
        sampleRequirements: SampleRequirementsSchema.optional(),
      }),
    }),
    design: z.object({
      model: z.string().min(1),
      supportsInstructions: z.boolean(),
      enrollment: z.object({
        model: z.string().min(1),
        action: z.string().min(1),
        language: z.string().default('en'),
        sampleRate: z.number().int().positive().default(24000),
        responseFormat: z.string().default('wav'),
      }),
    }),
    cloneInstruct: z
      .object({
        model: z.string().min(1),
        supportsInstructions: z.boolean(),
        instructionParam: z.string().default('instruction'),
        format: z.enum(['pcm', 'wav', 'mp3']).default('pcm'),
        sampleRate: z.number().int().positive().default(24000),
        maxCharsPerRequest: z.number().int().positive().default(600),
        enrollment: z.object({
          model: z.string().min(1),
          action: z.string().min(1),
          audioInput: z.enum(['url']).default('url'),
          language: z.string().default('en'),
          maxPromptAudioLength: z.number().positive().default(20),
          enablePreprocess: z.boolean().default(true),
        }),
      })
      .optional(),
  }),
});

export type Models = z.infer<typeof ModelsSchema>;

/**
 * A glossary entry is either just the English rendering, or an object that also
 * carries the source-language spelling. Only the object form can bias ASR: the
 * English side is translation output, so it says nothing about what was spoken.
 */
export const GlossaryEntrySchema = z.union([
  z.string(),
  z
    .object({
      en: z.string().optional(),
      /** Source-language spelling, used as an ASR hotword. */
      zh: z.string().optional(),
      /** Hotword weight: 1-5, or 50 for a "super" hotword. */
      weight: z.number().optional(),
      note: z.string().optional(),
    })
    .passthrough(),
]);

export const GlossarySchema = z
  .object({
    characters: z.record(GlossaryEntrySchema).default({}),
    places: z.record(GlossaryEntrySchema).default({}),
    techniques: z.record(GlossaryEntrySchema).default({}),
    terms: z.record(GlossaryEntrySchema).default({}),
    styleNotes: z.array(z.string()).default([]),
  })
  .passthrough();

export type Glossary = z.infer<typeof GlossarySchema>;
