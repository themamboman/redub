/**
 * Stage 7: voices - enroll designed / clone-instruct voices from speakers.json.
 *
 * `plan-voices` writes the proposal (clone-instruct when a speaker has 10s of
 * usable speech, otherwise an instruct-flash preset by age/sex). Edit that
 * file, then `enroll-voices` builds samples and creates clone IDs. This stage
 * enrolls any still-pending designed or clone-instruct rows.
 */

import { existsSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { z } from 'zod';
import { loadConfig } from '../core/config.js';
import { resolveEndpoints } from '../core/endpoints.js';
import { log, RedubError } from '../core/log.js';
import { Project, shouldSkip } from '../core/project.js';
import { asrObjectKey, openStorage } from '../core/storage.js';
import { clonePrefixFor, createClonedVoice, isCloneInstructVoiceId } from '../core/voice-clone.js';
import { createDesignedVoice, isDesignedVoiceId, preferredNameFor } from '../core/voice-design.js';
import { pickPreset } from '../core/voice-plan.js';
import { SegmentsFileSchema } from '../schema/segments.js';

const ENGLISH_PREVIEW = 'Hello. Can you hear me clearly? It is me.';

export const SpeakingRateSchema = z.object({
  wordsPerSecond: z.number().positive(),
  syllablesPerSecond: z.number().nonnegative(),
  takeSeconds: z.number().nonnegative(),
  lineCount: z.number().int().nonnegative(),
});

export const VoiceAssignmentSchema = z.object({
  speaker: z.string(),
  mode: z.enum(['preset', 'clone', 'design', 'clone-instruct']).default('preset'),
  voice: z.string().min(1),
  /** Natural-language timbre for voice-design enrollment. */
  description: z.string().default(''),
  notes: z.string().default(''),
  /** TTS model this assignment must use. Filled for designed / clone-instruct voices. */
  ttsModel: z.string().optional(),
  /** Project-relative WAV used to enroll a clone-instruct voice. */
  samplePath: z.string().optional(),
  /** Segment ids concatenated into the clone sample. Manual list wins over auto. */
  cloneSampleIds: z.array(z.number().int().nonnegative()).optional(),
  /** When true, plan-voices / auto-select will not replace cloneSampleIds. */
  cloneSampleManual: z.boolean().optional(),
  speechSeconds: z.number().nonnegative().optional(),
  usableSeconds: z.number().nonnegative().optional(),
  speakingRate: SpeakingRateSchema.optional(),
  /**
   * qwen-audio-3.0-tts-flash WebSocket SpeechSynthesizer `rate` ([0.5, 2.0]).
   * Auto-set from speakingRate toward ~2.6 words/s unless rateManual is true.
   */
  rate: z.number().min(0.5).max(2).optional(),
  rateManual: z.boolean().optional(),
});

export const SpeakersFileSchema = z.object({
  defaultVoice: z.string().default('Ethan'),
  assignments: z.array(VoiceAssignmentSchema),
});

export type VoiceAssignment = z.infer<typeof VoiceAssignmentSchema>;
export type SpeakersFile = z.infer<typeof SpeakersFileSchema>;

export function assignVoices(
  speakers: string[],
  existing?: SpeakersFile,
): SpeakersFile {
  const prev = new Map((existing?.assignments ?? []).map((a) => [a.speaker, a]));
  const used = new Set(
    [...prev.values()].filter((a) => a.mode === 'preset').map((a) => a.voice),
  );
  const assignments = speakers.map((speaker) => {
    const kept = prev.get(speaker);
    if (kept) return kept;
    return {
      speaker,
      mode: 'preset' as const,
      voice: pickPreset(speaker, used),
      description: '',
      notes: '',
    };
  });
  const extras = (existing?.assignments ?? []).filter((a) => !speakers.includes(a.speaker));
  return { defaultVoice: existing?.defaultVoice ?? 'Ethan', assignments: [...assignments, ...extras] };
}

export function assignmentForSpeaker(speakers: SpeakersFile, speaker: string): VoiceAssignment {
  return (
    speakers.assignments.find((a) => a.speaker === speaker) ?? {
      speaker,
      mode: 'preset' as const,
      voice: speakers.defaultVoice,
      description: '',
      notes: '',
    }
  );
}

export function needsCloneEnrollment(a: VoiceAssignment): boolean {
  return a.mode === 'clone-instruct' && !isCloneInstructVoiceId(a.voice);
}

export function wordsPerSecondFor(assignment: VoiceAssignment | undefined, fallback: number): number {
  const rate = assignment?.speakingRate?.wordsPerSecond;
  if (typeof rate === 'number' && rate > 0.3) return rate;
  return fallback;
}

function pendingDesignEnrollments(file: SpeakersFile): VoiceAssignment[] {
  return file.assignments.filter(
    (a) => a.mode === 'design' && a.description.trim() && !isDesignedVoiceId(a.voice),
  );
}

function pendingCloneInstructEnrollments(file: SpeakersFile): VoiceAssignment[] {
  return file.assignments.filter(
    (a) =>
      a.mode === 'clone-instruct' &&
      Boolean(a.samplePath?.trim()) &&
      !isCloneInstructVoiceId(a.voice),
  );
}

export async function voicesCommand(name: string, opts: { force?: boolean }): Promise<void> {
  const project = new Project(name);
  await project.readState();

  if (!existsSync(project.segmentsPath)) {
    throw new RedubError(`No segments.json.`, `Run: redub transcribe ${name}`);
  }
  const segments = SegmentsFileSchema.parse(
    JSON.parse(await readFile(project.segmentsPath, 'utf8')),
  );
  const speakers = [...new Set(segments.map((s) => s.speaker))];

  const existing = existsSync(project.speakersPath)
    ? SpeakersFileSchema.parse(JSON.parse(await readFile(project.speakersPath, 'utf8')))
    : undefined;
  const pending = existing
    ? pendingDesignEnrollments(existing).length + pendingCloneInstructEnrollments(existing).length
    : 0;

  if (
    pending === 0 &&
    (await shouldSkip(project, 'voices', [project.speakersPath], opts.force ?? false))
  ) {
    log.info('voices already assigned, skipping', {
      hint: 'edit speakers.json (mode/description/voice), then rerun; --force remaps new speaker labels',
    });
    return;
  }

  const file = assignVoices(speakers, existing);
  const enrolled = await enrollCloneInstructVoices(project, await enrollDesignedVoices(file));
  await writeFile(project.speakersPath, `${JSON.stringify(enrolled, null, 2)}\n`, 'utf8');
  await project.markStage('voices', {
    speakers: enrolled.assignments.length,
    designed: enrolled.assignments.filter((a) => a.mode === 'design').length,
    cloneInstruct: enrolled.assignments.filter((a) => a.mode === 'clone-instruct').length,
  });
  log.info('voices written', { path: project.speakersPath, speakers: enrolled.assignments.length });
  process.stdout.write(
    `\nEdit ${project.speakersPath} to change a voice (Cherry, Serena, Ethan, Moon, …)\n` +
      `or set mode to "design" and fill description, then:  redub voices ${project.name}\n` +
      `then:  redub synthesize ${project.name}\n\n`,
  );
}

async function enrollDesignedVoices(file: SpeakersFile): Promise<SpeakersFile> {
  const pending = pendingDesignEnrollments(file);
  if (pending.length === 0) return file;

  const { config, models } = await loadConfig();
  const endpoints = resolveEndpoints(models.endpoints);
  const design = models.tts.design;
  const retry = {
    maxRetries: config.synthesize.maxRetries,
    baseMs: config.synthesize.backoffBaseMs,
    maxMs: config.synthesize.backoffMaxMs,
  };

  const assignments = [...file.assignments];
  for (const a of pending) {
    log.info('creating a designed voice', { speaker: a.speaker });
    const created = await createDesignedVoice({
      endpoint: endpoints.voiceCustomization,
      enrollmentModel: design.enrollment.model,
      targetModel: design.model,
      voicePrompt: a.description,
      preferredName: preferredNameFor(a.speaker),
      language: design.enrollment.language || 'en',
      previewText: ENGLISH_PREVIEW,
      sampleRate: design.enrollment.sampleRate,
      responseFormat: design.enrollment.responseFormat,
      retry,
    });
    const idx = assignments.findIndex((x) => x.speaker === a.speaker);
    assignments[idx] = {
      ...a,
      voice: created.voice,
      ttsModel: created.targetModel,
    };
  }
  return { ...file, assignments };
}

async function enrollCloneInstructVoices(
  project: Project,
  file: SpeakersFile,
): Promise<SpeakersFile> {
  const pending = pendingCloneInstructEnrollments(file);
  if (pending.length === 0) return file;

  const { config, models } = await loadConfig();
  const cloneInstruct = models.tts.cloneInstruct;
  if (!cloneInstruct) {
    throw new RedubError('config/models.json is missing tts.cloneInstruct.');
  }
  const storage = openStorage();
  if (!storage) {
    throw new RedubError(
      'clone-instruct enrollment needs object storage for a public sample URL.',
      'Set STORAGE_PROVIDER and its credentials, then rerun voices.',
    );
  }
  const endpoints = resolveEndpoints(models.endpoints);
  const retry = {
    maxRetries: config.synthesize.maxRetries,
    baseMs: config.synthesize.backoffBaseMs,
    maxMs: config.synthesize.backoffMaxMs,
  };

  const assignments = [...file.assignments];
  for (const a of pending) {
    const sample = project.path(a.samplePath!);
    if (!existsSync(sample)) {
      throw new RedubError(
        `clone-instruct sample missing for ${a.speaker}: ${sample}`,
        `Run: redub clone-sample ${project.name} --speaker ${a.speaker}`,
      );
    }
    log.info('creating a cloned instruct voice', { speaker: a.speaker, sample });
    const key = asrObjectKey(config.oss.prefix, project.name, `clone-${a.speaker}-${Date.now()}.wav`);
    const uploaded = await storage.upload(sample, key, {
      expiresSeconds: 3600,
      contentType: 'audio/wav',
    });
    try {
      const created = await createClonedVoice({
        endpoint: endpoints.voiceCustomization,
        enrollmentModel: cloneInstruct.enrollment.model,
        targetModel: cloneInstruct.model,
        prefix: clonePrefixFor(a.speaker),
        url: uploaded.url,
        language: cloneInstruct.enrollment.language,
        maxPromptAudioLength: cloneInstruct.enrollment.maxPromptAudioLength,
        enablePreprocess: cloneInstruct.enrollment.enablePreprocess,
        retry,
      });
      const idx = assignments.findIndex((x) => x.speaker === a.speaker);
      assignments[idx] = {
        ...a,
        voice: created.voice,
        ttsModel: created.targetModel,
      };
    } finally {
      await storage.remove(uploaded.objectKey);
    }
  }
  return { ...file, assignments };
}
