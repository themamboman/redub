/**
 * Stage 8: synthesize - speak each English line with Qwen-TTS.
 *
 * Default is qwen3-tts-instruct-flash so the delivery note from translation
 * can be sent as `instructions`. A sidecar JSON next to each wav records the
 * inputs; matching sidecars skip the paid call on a rerun.
 */

import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { z } from 'zod';
import { loadConfig } from '../core/config.js';
import { resolveEndpoints } from '../core/endpoints.js';
import { duration, mixOffsetTakes } from '../core/ffmpeg.js';
import { isGroupKind, isGroupSynth, isPassThrough, groupSynthLayout, resolveGroupVoices } from '../core/group.js';
import { withProjectLock } from '../core/lock.js';
import { log, RedubError } from '../core/log.js';
import { recordFailure } from '../core/failures.js';
import { mapPool } from '../core/pool.js';
import { Project, shouldSkip } from '../core/project.js';
import { speakingRateFromTakes, ttsRateTowardTarget } from '../core/speaking-rate.js';
import { synthesizeLine } from '../core/tts.js';
import { synthesizeLineWs } from '../core/tts-ws.js';
import { loadTranslatedWithFreshSpeakers } from '../core/translated.js';
import { removeOrphanTakes } from '../core/takes.js';
import { ttsInstructionsForLine } from '../core/delivery.js';
import type { TranslatedSegment } from '../schema/segments.js';
import { assignmentForSpeaker, SpeakersFileSchema, type SpeakersFile, type VoiceAssignment } from './voices.js';
import { isCloneInstructVoiceId } from '../core/voice-clone.js';

const LineCacheSchema = z.object({
  text: z.string(),
  voice: z.string(),
  instructions: z.string(),
  model: z.string(),
  fingerprint: z.string(),
  rate: z.number().optional(),
});

export function lineWavPath(project: Project, id: number): string {
  return join(project.linesDir, `${id}.wav`);
}

export function lineCachePath(project: Project, id: number): string {
  return join(project.linesDir, `${id}.json`);
}

export function ttsFingerprint(input: {
  text: string;
  voice: string;
  instructions: string;
  model: string;
  languageType?: string;
  rate?: number;
  group?: unknown;
}): string {
  return createHash('sha256')
    .update(JSON.stringify(input))
    .digest('hex')
    .slice(0, 16);
}

/** Spoken language for TTS `language_type`: project, then config, then models.json. */
export function resolveTtsLanguageType(
  projectLanguage: string | undefined,
  configLanguage: string,
  modelsLanguage: string,
): string {
  const chosen = (projectLanguage ?? configLanguage ?? modelsLanguage).trim();
  return chosen || 'English';
}

export function voiceForSpeaker(speakers: SpeakersFile, speaker: string): string {
  return assignmentForSpeaker(speakers, speaker).voice;
}

async function isCached(
  project: Project,
  id: number,
  fingerprint: string,
): Promise<boolean> {
  const wav = lineWavPath(project, id);
  const meta = lineCachePath(project, id);
  if (!existsSync(wav) || !existsSync(meta)) return false;
  try {
    const parsed = LineCacheSchema.safeParse(JSON.parse(await readFile(meta, 'utf8')));
    return parsed.success && parsed.data.fingerprint === fingerprint;
  } catch {
    return false;
  }
}

export async function synthesizeOne(
  project: Project,
  line: TranslatedSegment,
  speakers: SpeakersFile,
  opts: {
    endpoint: string;
    websocketUrl: string;
    languageType: string;
    optimizeInstructions: boolean;
    maxChars: number;
    retry: { maxRetries: number; baseMs: number; maxMs: number };
    presetModel: string;
    designModel: string;
    cloneModel: string;
    cloneInstructModel: string;
    presetSupportsInstructions: boolean;
    cloneInstructSupportsInstructions: boolean;
    cloneInstructFormat: 'pcm' | 'wav' | 'mp3';
    cloneInstructSampleRate: number;
    force?: boolean;
    workSampleRate?: number;
    ffmpeg?: { ffmpegPath: string | null; ffprobePath: string | null };
  },
): Promise<'synthesized' | 'cached' | 'skipped'> {
  const text = line.text_en.trim();
  if (isPassThrough(line) || !text) return 'skipped';
  if (text.length > opts.maxChars) {
    throw new RedubError(
      `Line ${line.id} is ${text.length} characters, over the TTS limit of ${opts.maxChars}.`,
      'Shorten text_en in translated.json and rerun synthesize.',
    );
  }

  if (isGroupSynth(line)) {
    return synthesizeGroupOne(project, line, speakers, opts);
  }

  const assignment = assignmentForSpeaker(speakers, line.speaker);
  const voice = assignment.voice;
  const model =
    assignment.ttsModel ||
    (assignment.mode === 'design'
      ? opts.designModel
      : assignment.mode === 'clone'
        ? opts.cloneModel
        : assignment.mode === 'clone-instruct'
          ? opts.cloneInstructModel
          : opts.presetModel);
  const useWs = assignment.mode === 'clone-instruct';
  const useInstructions =
    (assignment.mode === 'preset' && opts.presetSupportsInstructions) ||
    (useWs && opts.cloneInstructSupportsInstructions);
  const slotSeconds = Math.max(0.05, line.end - line.start);
  const instructions = useInstructions ? ttsInstructionsForLine(line.delivery, slotSeconds) : '';
  const rate = useWs ? rateForAssignment(assignment) : undefined;
  const fingerprint = ttsFingerprint({
    text,
    voice,
    instructions,
    model,
    languageType: opts.languageType,
    rate,
  });

  if (!opts.force && (await isCached(project, line.id, fingerprint))) {
    return 'cached';
  }

  if (useWs) {
    await synthesizeLineWs(
      {
        url: opts.websocketUrl,
        model,
        text,
        voice,
        instruction: instructions || undefined,
        rate,
        format: opts.cloneInstructFormat,
        sampleRate: opts.cloneInstructSampleRate,
        retry: opts.retry,
      },
      lineWavPath(project, line.id),
    );
  } else {
    await synthesizeLine(
      {
        endpoint: opts.endpoint,
        model,
        text,
        voice,
        languageType: opts.languageType,
        instructions: instructions || undefined,
        optimizeInstructions: assignment.mode === 'preset' && opts.optimizeInstructions,
        retry: opts.retry,
      },
      lineWavPath(project, line.id),
    );
  }

  await writeFile(
    lineCachePath(project, line.id),
    `${JSON.stringify(
      {
        text,
        voice,
        instructions,
        model,
        fingerprint,
        rate,
      },
      null,
      2,
    )}\n`,
    'utf8',
  );
  return 'synthesized';
}

type SynthOpts = Parameters<typeof synthesizeOne>[3];

async function synthesizeGroupOne(
  project: Project,
  line: TranslatedSegment,
  speakers: SpeakersFile,
  opts: SynthOpts,
): Promise<'synthesized' | 'cached' | 'skipped'> {
  const text = line.text_en.trim();
  const voices = resolveGroupVoices(line.voices);
  const layout = groupSynthLayout(line.id, voices);
  const slotSeconds = Math.max(0.05, line.end - line.start);
  const instructions = opts.presetSupportsInstructions
    ? ttsInstructionsForLine(line.delivery, slotSeconds)
    : '';
  const fingerprint = ttsFingerprint({
    text,
    voice: voices.join(','),
    instructions,
    model: opts.presetModel,
    languageType: opts.languageType,
    group: layout,
  });
  if (!opts.force && (await isCached(project, line.id, fingerprint))) {
    return 'cached';
  }

  const tmp = await mkdtemp(join(tmpdir(), 'redub-group-'));
  try {
    const layers: Array<{ path: string; delayMs: number; tempo: number }> = [];
    for (const [i, layer] of layout.entries()) {
      const dest = join(tmp, `${i}.wav`);
      const assignment = assignmentForVoiceName(speakers, layer.voice);
      await synthesizeVoiceTake(assignment, layer.voice, text, dest, instructions, 1, opts);
      layers.push({ path: dest, delayMs: layer.delayMs, tempo: layer.tempo });
    }
    await mixOffsetTakes(layers, lineWavPath(project, line.id), {
      sampleRate: opts.workSampleRate ?? 44100,
      cfg: opts.ffmpeg,
    });
  } finally {
    await rm(tmp, { recursive: true, force: true });
  }

  await writeFile(
    lineCachePath(project, line.id),
    `${JSON.stringify(
      {
        text,
        voice: voices.join(','),
        instructions,
        model: opts.presetModel,
        fingerprint,
        group: layout,
      },
      null,
      2,
    )}\n`,
    'utf8',
  );
  log.info('group-synth mixed', {
    id: line.id,
    voices: voices.join(','),
    delaysMs: layout.map((l) => l.delayMs).join(','),
    tempos: layout.map((l) => l.tempo).join(','),
  });
  return 'synthesized';
}

function assignmentForVoiceName(speakers: SpeakersFile, voice: string): VoiceAssignment | undefined {
  const key = voice.toLowerCase();
  return speakers.assignments.find(
    (a) => a.voice.toLowerCase() === key || a.speaker.toLowerCase() === key,
  );
}

async function synthesizeVoiceTake(
  assignment: VoiceAssignment | undefined,
  voice: string,
  text: string,
  dest: string,
  instructions: string,
  tempo: number,
  opts: SynthOpts,
): Promise<void> {
  const useWs = Boolean(
    assignment && assignment.mode === 'clone-instruct' && isCloneInstructVoiceId(assignment.voice),
  );
  if (useWs && assignment) {
    await synthesizeLineWs(
      {
        url: opts.websocketUrl,
        model: assignment.ttsModel || opts.cloneInstructModel,
        text,
        voice: assignment.voice,
        instruction: instructions || undefined,
        rate: tempo,
        format: opts.cloneInstructFormat,
        sampleRate: opts.cloneInstructSampleRate,
        retry: opts.retry,
      },
      dest,
    );
    return;
  }
  await synthesizeLine(
    {
      endpoint: opts.endpoint,
      model: opts.presetModel,
      text,
      voice,
      languageType: opts.languageType,
      instructions: instructions || undefined,
      optimizeInstructions: opts.optimizeInstructions,
      retry: opts.retry,
    },
    dest,
  );
}

export async function synthesizeCommand(
  name: string,
  opts: { force?: boolean; ids?: number[] },
): Promise<void> {
  const project = new Project(name);
  await project.readState();

  const wavGlob = opts.ids?.map((id) => lineWavPath(project, id)) ?? [project.linesDir];
  if (
    !opts.force &&
    !opts.ids &&
    (await shouldSkip(project, 'synthesize', wavGlob, false)) &&
    existsSync(project.linesDir)
  ) {
    log.info('synthesize already done, skipping', { hint: 'pass --force to redo every line' });
    return;
  }

  await withProjectLock(project.lockPath, 'synthesize', async () => {
    await synthesizeUnlocked(project, opts);
  });
}

export async function synthesizeUnlocked(
  project: Project,
  opts: { force?: boolean; ids?: number[] },
): Promise<void> {
  const { config, models } = await loadConfig();
  if (!existsSync(project.translatedPath)) {
    throw new RedubError(`No translated.json.`, `Run: redub translate ${project.name}`);
  }
  if (!existsSync(project.speakersPath)) {
    throw new RedubError(`No speakers.json.`, `Run: redub voices ${project.name}`);
  }

  const translated = await loadTranslatedWithFreshSpeakers(project);
  const speakers = await applyTtsRates(
    project,
    SpeakersFileSchema.parse(JSON.parse(await readFile(project.speakersPath, 'utf8'))),
  );
  const lines = opts.ids
    ? translated.filter((l) => opts.ids!.includes(l.id))
    : translated;
  if (opts.ids && lines.length !== opts.ids.length) {
    const have = new Set(lines.map((l) => l.id));
    const missing = opts.ids.filter((id) => !have.has(id));
    throw new RedubError(`translated.json has no line(s) ${missing.join(', ')}.`);
  }

  await mkdir(project.linesDir, { recursive: true });
  if (!opts.ids) {
    await removeOrphanTakes(project.linesDir, new Set(translated.map((l) => l.id)), 'lines');
  }
  const endpoints = resolveEndpoints(models.endpoints);
  const tts = models.tts.preset;
  const cloneInstruct = models.tts.cloneInstruct;
  const retry = {
    maxRetries: config.synthesize.maxRetries,
    baseMs: config.synthesize.backoffBaseMs,
    maxMs: config.synthesize.backoffMaxMs,
  };

  const state = await project.readState();
  const languageType = resolveTtsLanguageType(
    state.targetLanguage,
    config.synthesize.languageType,
    tts.languageType,
  );

  log.stage('synthesize', `${lines.length} line(s)`);
  let synthesized = 0;
  let cached = 0;
  let skipped = 0;

  await mapPool(
    lines,
    config.synthesize.concurrency,
    async (line) => {
      try {
        const result = await synthesizeOne(project, line, speakers, {
          endpoint: endpoints.ttsSynthesis,
          websocketUrl: endpoints.ttsWebsocket,
          languageType,
          optimizeInstructions: tts.optimizeInstructions,
          maxChars: tts.maxCharsPerRequest,
          retry,
          presetModel: tts.model,
          designModel: models.tts.design.model,
          cloneModel: models.tts.clone.model,
          cloneInstructModel: cloneInstruct?.model ?? 'qwen-audio-3.0-tts-flash',
          presetSupportsInstructions: tts.supportsInstructions,
          cloneInstructSupportsInstructions: cloneInstruct?.supportsInstructions ?? true,
          cloneInstructFormat: cloneInstruct?.format ?? 'pcm',
          cloneInstructSampleRate: cloneInstruct?.sampleRate ?? 24000,
          force: opts.force,
          workSampleRate: config.audio.workSampleRate,
          ffmpeg: config.ffmpeg,
        });
        if (result === 'synthesized') synthesized++;
        else if (result === 'cached') cached++;
        else skipped++;
      } catch (err) {
        await recordFailure(project, 'synthesize', line.id, err);
        skipped++;
      }
    },
    (done, total) => log.progress(`synthesizing ${done}/${total}`),
  );
  log.progressDone();

  if (!opts.ids) {
    await storeSpeakingRates(project, translated, speakers, config.ffmpeg);
    await project.markStage('synthesize', { lines: translated.length, synthesized, cached, skipped });
  }
  log.info('synthesize complete', { synthesized, cached, skipped });
  if (!opts.ids) {
    process.stdout.write(`\nNext: redub fit ${project.name}\n\n`);
  }
}

async function storeSpeakingRates(
  project: Project,
  translated: TranslatedSegment[],
  speakers: SpeakersFile,
  cfg: { ffmpegPath: string | null; ffprobePath: string | null },
): Promise<void> {
  const takes = new Map<string, Array<{ text: string; seconds: number }>>();
  for (const line of translated) {
    if (isPassThrough(line) || isGroupKind(line) || !line.text_en.trim()) continue;
    const wav = lineWavPath(project, line.id);
    if (!existsSync(wav)) continue;
    const seconds = await duration(wav, cfg);
    const list = takes.get(line.speaker) ?? [];
    list.push({ text: line.text_en, seconds });
    takes.set(line.speaker, list);
  }
  let changed = false;
  const assignments = speakers.assignments.map((a) => {
    const rate = speakingRateFromTakes(takes.get(a.speaker) ?? []);
    if (!rate) return a;
    changed = true;
    log.info('measured speaking rate', {
      speaker: a.speaker,
      wordsPerSecond: rate.wordsPerSecond,
      syllablesPerSecond: rate.syllablesPerSecond,
      lines: rate.lineCount,
    });
    const nextRate =
      a.mode === 'clone-instruct' && !a.rateManual
        ? ttsRateTowardTarget(rate.wordsPerSecond, a.rate ?? 1)
        : a.rate;
    if (nextRate !== a.rate && a.mode === 'clone-instruct') {
      log.info('set tts rate toward target', {
        speaker: a.speaker,
        measuredWps: rate.wordsPerSecond,
        rate: nextRate,
      });
    }
    return { ...a, speakingRate: rate, rate: nextRate };
  });
  if (!changed) return;
  await writeFile(project.speakersPath, `${JSON.stringify({ ...speakers, assignments }, null, 2)}\n`, 'utf8');
}

function rateForAssignment(assignment: { rate?: number; speakingRate?: { wordsPerSecond: number } }): number {
  if (typeof assignment.rate === 'number' && Number.isFinite(assignment.rate)) {
    return assignment.rate;
  }
  const measured = assignment.speakingRate?.wordsPerSecond;
  if (measured && measured > 0.3) return ttsRateTowardTarget(measured, 1);
  return 1;
}

async function applyTtsRates(project: Project, speakers: SpeakersFile): Promise<SpeakersFile> {
  let changed = false;
  const assignments = speakers.assignments.map((a) => {
    if (a.mode !== 'clone-instruct' || a.rateManual || typeof a.rate === 'number') return a;
    const measured = a.speakingRate?.wordsPerSecond;
    if (!(measured && measured > 0.3)) return a;
    const next = ttsRateTowardTarget(measured, 1);
    changed = true;
    log.info('set tts rate toward target', { speaker: a.speaker, measuredWps: measured, rate: next });
    return { ...a, rate: next };
  });
  const next = { ...speakers, assignments };
  if (changed) {
    await writeFile(project.speakersPath, `${JSON.stringify(next, null, 2)}\n`, 'utf8');
  }
  return next;
}
