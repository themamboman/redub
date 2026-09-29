/**
 * After import-review: propose clone-instruct or an instruct-flash preset
 * per named speaker, and pick calm/clear clone-sample ids. Does not enroll.
 */

import { existsSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { duration, meanVolumeDb, readPcmF32Stereo } from '../core/ffmpeg.js';
import { analyzeChoralPcm } from '../core/choral-audio.js';
import { log, RedubError } from '../core/log.js';
import { Project } from '../core/project.js';
import {
  pickPreset,
  selectCloneSampleIds,
  shouldClone,
  speechSeconds,
  usableSeconds,
  usableSegments,
  type PlanSegment,
} from '../core/voice-plan.js';
import { isCloneInstructVoiceId } from '../core/voice-clone.js';
import { loadConfig } from '../core/config.js';
import { SegmentsFileSchema, TranslatedFileSchema, type TranslatedSegment } from '../schema/segments.js';
import {
  SpeakersFileSchema,
  type SpeakersFile,
  type VoiceAssignment,
} from './voices.js';

export async function planVoicesCommand(name: string, opts: { force?: boolean; unattended?: boolean } = {}): Promise<void> {
  const project = new Project(name);
  await project.readState();
  if (!existsSync(project.segmentsPath)) {
    throw new RedubError(`No segments.json.`, `Run: redub import-review ${name}`);
  }

  const segments = SegmentsFileSchema.parse(
    JSON.parse(await readFile(project.segmentsPath, 'utf8')),
  );
  const translated = existsSync(project.translatedPath)
    ? TranslatedFileSchema.parse(JSON.parse(await readFile(project.translatedPath, 'utf8')))
    : undefined;
  const deliveryById = new Map((translated ?? []).map((t: TranslatedSegment) => [t.id, t.delivery]));
  const planSegs: PlanSegment[] = segments.map((s) => ({
    id: s.id,
    start: s.start,
    end: s.end,
    speaker: s.speaker,
    kind: s.kind,
    notes: s.notes,
    delivery: deliveryById.get(s.id),
    nonverbal: s.kind === 'nonverbal' || s.kind === 'group',
  }));

  const speakers = [...new Set(segments.map((s) => s.speaker))];
  const existing = existsSync(project.speakersPath)
    ? SpeakersFileSchema.parse(JSON.parse(await readFile(project.speakersPath, 'utf8')))
    : undefined;
  if (existing && !opts.force && !opts.unattended) {
    const proposed = existing.assignments.some((a) => a.mode === 'clone-instruct' && a.usableSeconds !== undefined);
    if (proposed && existing.assignments.length > 0) {
      log.info('plan-voices already written, skipping', {
        hint: 'pass --force to recompute usable seconds and auto sample ids (manual cloneSampleIds are kept)',
      });
      await project.markStage('plan-voices', {
        speakers: existing.assignments.length,
        cloneInstruct: existing.assignments.filter((a) => a.mode === 'clone-instruct').length,
      });
      printPlan(project, existing);
      return;
    }
  }

  const { config } = await loadConfig();
  const energyDb = new Map<number, number>();
  if (existsSync(project.backgroundPath)) {
    for (const s of planSegs) {
      if (s.end <= s.start) continue;
      try {
        const db = await meanVolumeDb(project.backgroundPath, {
          start: s.start,
          duration: s.end - s.start,
          cfg: config.ffmpeg,
        });
        energyDb.set(s.id, db);
      } catch {
        // ranking still works without a volume for this slice
      }
    }
  }

  const prev = new Map((existing?.assignments ?? []).map((a) => [a.speaker, a]));
  const usedPresets = new Set(
    [...prev.values()].filter((a) => a.mode === 'preset').map((a) => a.voice),
  );
  const assignments: VoiceAssignment[] = [];

  for (const speaker of speakers) {
    const prevA = prev.get(speaker);
    const speech = speechSeconds(planSegs, speaker);
    const usable = usableSegments(planSegs, speaker);
    const usableSec = usableSeconds(planSegs, speaker);
    const autoIds = selectCloneSampleIds(usable, energyDb);
    const manual = prevA?.cloneSampleManual === true;
    const cloneSampleIds = manual && prevA?.cloneSampleIds?.length ? prevA.cloneSampleIds : autoIds;
    const clone = opts.unattended ? false : shouldClone(usableSec);

    if (!opts.unattended && prevA && isCloneInstructVoiceId(prevA.voice)) {
      assignments.push({
        ...prevA,
        mode: 'clone-instruct',
        speechSeconds: speech,
        usableSeconds: usableSec,
        cloneSampleIds,
        cloneSampleManual: manual,
        notes: noteFor(clone, usableSec, cloneSampleIds, true),
      });
      continue;
    }

    if (clone) {
      assignments.push({
        speaker,
        mode: 'clone-instruct',
        voice: prevA?.mode === 'clone-instruct' && prevA.voice ? prevA.voice : 'pending',
        description: prevA?.description ?? '',
        notes: noteFor(true, usableSec, cloneSampleIds, false),
        ttsModel: prevA?.ttsModel,
        samplePath: prevA?.samplePath,
        cloneSampleIds,
        cloneSampleManual: manual,
        speechSeconds: speech,
        usableSeconds: usableSec,
        speakingRate: prevA?.speakingRate,
        rate: prevA?.rate,
        rateManual: prevA?.rateManual,
      });
      continue;
    }

    const voice =
      prevA?.mode === 'preset' && prevA.voice && prevA.voice !== 'pending' && !opts.unattended
        ? prevA.voice
        : await pickUnattendedOrNamedPreset(project, speaker, usedPresets, opts.unattended === true, config.ffmpeg);
    usedPresets.add(voice);
    assignments.push({
      speaker,
      mode: 'preset',
      voice,
      description: prevA?.description ?? '',
      notes: opts.unattended
        ? `unattended pitch preset (${voice}); no cloning`
        : noteFor(false, usableSec, [], false),
      speechSeconds: speech,
      usableSeconds: usableSec,
      speakingRate: prevA?.speakingRate,
      rate: prevA?.rate,
      rateManual: prevA?.rateManual,
      cloneSampleIds: cloneSampleIds.length ? cloneSampleIds : undefined,
    });
  }

  const extras = (existing?.assignments ?? []).filter((a) => !speakers.includes(a.speaker));
  const file: SpeakersFile = {
    defaultVoice: existing?.defaultVoice ?? 'Ethan',
    assignments: [...assignments, ...extras],
  };
  await writeFile(project.speakersPath, `${JSON.stringify(file, null, 2)}\n`, 'utf8');
  await project.markStage('plan-voices', {
    speakers: file.assignments.length,
    cloneInstruct: file.assignments.filter((a) => a.mode === 'clone-instruct').length,
  });
  log.info('voice plan written', { path: project.speakersPath });
  printPlan(project, file);
}

const FEMALE_F0_HZ = 165;

async function pickUnattendedOrNamedPreset(
  project: Project,
  speaker: string,
  used: Set<string>,
  unattended: boolean,
  cfg: { ffmpegPath: string | null; ffprobePath: string | null },
): Promise<string> {
  if (!unattended) return pickPreset(speaker, used);
  const samplePath = join(project.speakerSamplesDir, `${speaker}.wav`);
  let persona = speaker;
  if (existsSync(samplePath)) {
    try {
      const pcm = await readPcmF32Stereo(samplePath, {
        start: 0,
        duration: Math.min(12, await duration(samplePath, cfg)),
        cfg,
      });
      const feat = analyzeChoralPcm(pcm.samples, pcm.channels ?? 2, pcm.sampleRate);
      if (feat.meanF0Hz >= FEMALE_F0_HZ) persona = 'woman';
      else if (feat.meanF0Hz > 0) persona = 'man';
      log.info('unattended pitch', { speaker, meanF0Hz: feat.meanF0Hz, persona });
    } catch (err) {
      log.warn('pitch measure failed; using name heuristic', {
        speaker,
        error: (err as Error).message,
      });
    }
  }
  return pickPreset(persona, used);
}

function noteFor(clone: boolean, usableSec: number, ids: number[], enrolled: boolean): string {
  const sample = ids.length ? ` sample lines ${ids.join(',')}` : '';
  if (clone) {
    return enrolled
      ? `${usableSec.toFixed(1)}s usable speech; keep enrolled clone-instruct.${sample}`
      : `${usableSec.toFixed(1)}s usable speech; propose clone-instruct.${sample}`;
  }
  return `${usableSec.toFixed(1)}s usable speech (under 10s); instruct-flash preset.`;
}

function printPlan(project: Project, file: SpeakersFile): void {
  const lines = file.assignments.map((a) => {
    const ids = a.cloneSampleIds?.length ? ` lines ${a.cloneSampleIds.join(',')}` : '';
    return `  ${a.speaker}: ${a.mode} ${a.voice}  speech=${a.speechSeconds ?? '?'}s usable=${a.usableSeconds ?? '?'}s${ids}`;
  });
  process.stdout.write(
    `\nVoice plan for ${project.name} (not enrolled):\n${lines.join('\n')}\n\n` +
      `Edit ${project.speakersPath} (mode, voice, cloneSampleIds, cloneSampleManual),\n` +
      `then:  redub enroll-voices ${project.name}\n\n`,
  );
}
