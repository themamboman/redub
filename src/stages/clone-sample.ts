/**
 * Build a clean enrollment clip from dialogue-stem slices.
 *
 * Cuts the listed line ids (or every line for a speaker) from dialogue.wav,
 * concatenates them, converts to mono 24 kHz WAV, and optionally enrolls a
 * clone-instruct voice. Residual music in the stem is expected; enrollment
 * enable_preprocess is the model's denoise, not a second separator pass.
 */

import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { loadConfig } from '../core/config.js';
import { resolveEndpoints } from '../core/endpoints.js';
import { concatListEntry, duration, ffmpeg, meanVolumeDb } from '../core/ffmpeg.js';
import { log, RedubError } from '../core/log.js';
import { Project, projectsRoot } from '../core/project.js';
import { asrObjectKey, openStorage } from '../core/storage.js';
import { synthesizeLineWs } from '../core/tts-ws.js';
import {
  clonePrefixFor,
  createClonedVoice,
  deleteEnrolledVoice,
  listEnrolledVoices,
  queryVoiceDetails,
} from '../core/voice-clone.js';
import { SegmentsFileSchema, TranslatedFileSchema } from '../schema/segments.js';
import {
  selectCloneSampleIds,
  usableSegments,
  type PlanSegment,
} from '../core/voice-plan.js';
import { SpeakersFileSchema, type VoiceAssignment } from './voices.js';

/** API floor for qwen-audio create_voice max_prompt_audio_length. */
export const MIN_CLONE_SECONDS = 3;
/** Alibaba recommended enrollment length. Warn, do not fail, below this. */
export const WARN_CLONE_SECONDS = 10;
export const MAX_CLONE_SECONDS = 20;

export interface CloneSampleOpts {
  ids?: number[];
  speaker?: string;
  diarizedSpeaker?: string;
  excludeIds?: number[];
  name?: string;
  maxSeconds?: number;
  language?: string;
  enroll?: boolean;
  probe?: boolean;
}

interface Slice {
  id: number;
  start: number;
  end: number;
}

export async function cloneSampleCommand(projectName: string, opts: CloneSampleOpts): Promise<void> {
  if (opts.probe && !opts.enroll) {
    throw new RedubError(
      'clone-sample --probe will not reuse a previously enrolled voice.',
      'Pass --enroll on the same command so a failed enrollment fails the step.',
    );
  }

  const project = new Project(projectName);
  await project.readState();
  if (!existsSync(project.dialoguePath)) {
    throw new RedubError(`No dialogue.wav.`, `Run: redub separate ${projectName}`);
  }

  const slices = await resolveSlices(project, opts);
  if (slices.length === 0) {
    throw new RedubError('No lines selected for the clone sample.');
  }

  const sampleName = (opts.name ?? opts.speaker ?? 'clone').replace(/[^A-Za-z0-9._-]/g, '_');
  const outDir = project.path('clone-samples');
  await mkdir(outDir, { recursive: true });
  const outPath = join(outDir, `${sampleName}.wav`);
  const maxSeconds = opts.maxSeconds ?? MAX_CLONE_SECONDS;
  const selectedSeconds = slices.reduce((sum, s) => sum + (s.end - s.start), 0);
  if (selectedSeconds < MIN_CLONE_SECONDS) {
    throw new RedubError(
      `Not enough distinct speech for enrollment (${selectedSeconds.toFixed(1)}s from unique lines ${slices.map((s) => s.id).join(', ')}). Alibaba recommends 10–20s; clone-sample will not repeat segments to pad a sample.`,
    );
  }
  if (selectedSeconds < WARN_CLONE_SECONDS) {
    log.warn('clone sample is shorter than Alibaba 10–20s guidance', {
      seconds: selectedSeconds,
      lines: slices.map((s) => s.id),
    });
  }

  await buildSample(project.dialoguePath, slices, outPath, maxSeconds);
  const seconds = await duration(outPath);
  if (seconds < MIN_CLONE_SECONDS) {
    throw new RedubError(
      `Not enough distinct speech for enrollment (${seconds.toFixed(1)}s after concat from unique lines ${slices.map((s) => s.id).join(', ')}). Alibaba recommends 10–20s; clone-sample will not repeat segments to pad a sample.`,
    );
  }
  if (seconds < WARN_CLONE_SECONDS) {
    log.warn('clone sample is shorter than Alibaba 10–20s guidance', { path: outPath, seconds });
  }
  log.info('clone sample written', { path: outPath, seconds, lines: slices.map((s) => s.id) });

  if (!opts.enroll) {
    process.stdout.write(
      `\nWrote ${outPath} (${seconds.toFixed(1)} s from lines ${slices.map((s) => s.id).join(', ')}).\n` +
        `Enroll with:  redub clone-sample ${projectName} --ids ${slices.map((s) => s.id).join(',')} --name ${sampleName} --enroll --speaker ${opts.speaker ?? sampleName}\n\n`,
    );
    return;
  }

  const voice = await enrollSample(project, outPath, opts.speaker ?? sampleName, opts.language);
  const metaPath = join(outDir, `${sampleName}.json`);
  await writeFile(
    metaPath,
    `${JSON.stringify({ voice: voice.voice, targetModel: voice.targetModel, sample: outPath, seconds }, null, 2)}\n`,
    'utf8',
  );

  await patchSpeaker(project, opts.speaker ?? sampleName, {
    speaker: opts.speaker ?? sampleName,
    mode: 'clone-instruct',
    voice: voice.voice,
    description: '',
    notes: `enrolled from ${outPath}; sample lines ${slices.map((s) => s.id).join(',')}`,
    ttsModel: voice.targetModel,
    samplePath: `clone-samples/${sampleName}.wav`,
    cloneSampleIds: slices.map((s) => s.id),
  });

  process.stdout.write(
    `\nEnrolled ${voice.voice}\n  sample ${outPath}\n  meta   ${metaPath}\n\n`,
  );

  await reportUnreferencedVoices();

  if (opts.probe) {
    await probeCloneInstruct(join(outDir, sampleName), voice.voice);
  }
}

const PROBE_TEXT = 'You must learn to govern your passions. They will be your undoing.';

const PROBE_INSTRUCTIONS: Array<{ label: string; instruction: string }> = [
  { label: 'calm', instruction: 'Speak calmly, even and unhurried, with no raised voice.' },
  { label: 'angry', instruction: 'Speak with contained anger, clipped and tight.' },
  { label: 'shouting', instruction: 'Shout this line, loud, urgent, and forceful.' },
];

async function probeCloneInstruct(stemPathWithoutExt: string, voice: string): Promise<void> {
  const { config, models } = await loadConfig();
  const cloneInstruct = models.tts.cloneInstruct;
  if (!cloneInstruct) {
    throw new RedubError('config/models.json is missing tts.cloneInstruct.');
  }
  const endpoints = resolveEndpoints(models.endpoints);
  const retry = {
    maxRetries: config.synthesize.maxRetries,
    baseMs: config.synthesize.backoffBaseMs,
    maxMs: config.synthesize.backoffMaxMs,
  };

  for (const probe of PROBE_INSTRUCTIONS) {
    const outPath = `${stemPathWithoutExt}-${probe.label}.wav`;
    log.info('clone-instruct probe', { instruction: probe.label, voice });
    await synthesizeLineWs(
      {
        url: endpoints.ttsWebsocket,
        model: cloneInstruct.model,
        text: PROBE_TEXT,
        voice,
        instruction: probe.instruction,
        format: cloneInstruct.format,
        sampleRate: cloneInstruct.sampleRate,
        retry,
      },
      outPath,
    );
    const seconds = await duration(outPath);
    process.stdout.write(`  ${probe.label}: ${outPath} (${seconds.toFixed(2)} s)\n`);
  }
}

export function assertNoRepeatedIds(ids: number[]): number[] {
  const seen = new Set<number>();
  for (const id of ids) {
    if (seen.has(id)) {
      throw new RedubError(
        `clone-sample will not repeat segment ${id} to pad a sample.`,
        'Select more distinct speech lines instead.',
      );
    }
    seen.add(id);
  }
  return ids;
}

async function resolveSlices(project: Project, opts: CloneSampleOpts): Promise<Slice[]> {
  const sourcePath = existsSync(project.translatedPath)
    ? project.translatedPath
    : project.segmentsPath;
  if (!existsSync(sourcePath)) {
    throw new RedubError(`No segments.json.`, `Run: redub transcribe ${project.name}`);
  }
  const raw = JSON.parse(await readFile(sourcePath, 'utf8')) as unknown;
  const rows = existsSync(project.translatedPath)
    ? TranslatedFileSchema.parse(raw)
    : SegmentsFileSchema.parse(raw);

  let ids = opts.ids;
  if ((!ids || ids.length === 0) && opts.speaker && existsSync(project.speakersPath)) {
    const file = SpeakersFileSchema.parse(JSON.parse(await readFile(project.speakersPath, 'utf8')));
    const planned = file.assignments.find((a) => a.speaker === opts.speaker)?.cloneSampleIds;
    if (planned && planned.length > 0) ids = planned;
  }

  if (ids && ids.length > 0) {
    assertNoRepeatedIds(ids);
  }

  let picked = rows;
  if (ids && ids.length > 0) {
    const byId = new Map(rows.map((r) => [r.id, r]));
    picked = [];
    const missing: number[] = [];
    for (const id of ids) {
      const row = byId.get(id);
      if (!row) missing.push(id);
      else picked.push(row);
    }
    if (missing.length) {
      throw new RedubError(`No line(s) ${missing.join(', ')} in ${sourcePath}.`);
    }
  } else if (opts.speaker) {
    const planRows: PlanSegment[] = rows.map((r) => ({
      id: r.id,
      start: r.start,
      end: r.end,
      speaker: r.speaker,
      kind: r.kind,
      notes: r.notes,
      delivery: 'delivery' in r ? String((r as { delivery?: string }).delivery ?? '') : '',
      nonverbal: r.kind === 'nonverbal' || r.kind === 'group' || ('nonverbal' in r && (r as { nonverbal?: boolean }).nonverbal === true),
    }));
    const usable = usableSegments(planRows, opts.speaker);
    if (usable.length === 0) {
      throw new RedubError(`No usable (calm, non-overlapping, speech) lines for speaker ${JSON.stringify(opts.speaker)}.`);
    }
    const { config } = await loadConfig();
    const energyDb = new Map<number, number>();
    if (existsSync(project.backgroundPath)) {
      for (const s of usable) {
        try {
          energyDb.set(
            s.id,
            await meanVolumeDb(project.backgroundPath, {
              start: s.start,
              duration: s.end - s.start,
              cfg: config.ffmpeg,
            }),
          );
        } catch {
          // rank without this slice's energy
        }
      }
    }
    const selected = new Set(selectCloneSampleIds(usable, energyDb));
    picked = rows.filter((r) => selected.has(r.id));
    log.info('auto-selected clone sample lines', {
      speaker: opts.speaker,
      lines: picked.map((r) => r.id),
    });
  } else if (opts.diarizedSpeaker) {
    picked = rows.filter((r) => r.diarized_speaker === opts.diarizedSpeaker);
    if (picked.length === 0) {
      throw new RedubError(
        `No lines for diarized speaker ${JSON.stringify(opts.diarizedSpeaker)}.`,
      );
    }
  } else {
    throw new RedubError(
      'Pass --ids, --speaker, or --diarized-speaker so clone-sample knows which dialogue slices to keep.',
    );
  }

  if (opts.diarizedSpeaker) {
    picked = picked.filter((r) => r.diarized_speaker === opts.diarizedSpeaker);
  }
  if (opts.excludeIds && opts.excludeIds.length > 0) {
    const skip = new Set(opts.excludeIds);
    picked = picked.filter((r) => !skip.has(r.id));
  }

  picked = picked.filter((r) => {
    const skip =
      r.kind === 'nonverbal' ||
      r.kind === 'group' ||
      ('nonverbal' in r && (r as { nonverbal?: boolean }).nonverbal === true);
    return !skip && r.end > r.start;
  });

  return picked.map((r) => ({ id: r.id, start: r.start, end: r.end }));
}

async function buildSample(
  dialoguePath: string,
  slices: Slice[],
  outPath: string,
  maxSeconds: number,
): Promise<void> {
  const tmp = await mkdtemp(join(tmpdir(), 'redub-clone-'));
  try {
    const parts: string[] = [];
    let used = 0;
    for (const slice of slices) {
      if (used >= maxSeconds) break;
      const dur = Math.min(slice.end - slice.start, maxSeconds - used);
      if (dur < 0.15) continue;
      const part = join(tmp, `${String(parts.length).padStart(3, '0')}.wav`);
      await ffmpeg([
        '-ss',
        slice.start.toFixed(3),
        '-t',
        dur.toFixed(3),
        '-i',
        dialoguePath,
        '-ac',
        '1',
        '-ar',
        '24000',
        '-c:a',
        'pcm_s16le',
        '-y',
        part,
      ]);
      parts.push(part);
      used += dur;
    }
    if (parts.length === 0) {
      throw new RedubError('clone-sample produced no audio slices.');
    }

    const listPath = join(tmp, 'concat.txt');
    await writeFile(listPath, parts.map((p) => concatListEntry(p)).join('\n') + '\n', 'utf8');
    await ffmpeg([
      '-f',
      'concat',
      '-safe',
      '0',
      '-i',
      listPath,
      '-af',
      'highpass=f=80,loudnorm=I=-16:LRA=11:TP=-1.5',
      '-ac',
      '1',
      '-ar',
      '24000',
      '-c:a',
      'pcm_s16le',
      '-y',
      outPath,
    ]);
  } finally {
    await rm(tmp, { recursive: true, force: true });
  }
}

async function enrollSample(
  project: Project,
  samplePath: string,
  speaker: string,
  language?: string,
) {
  const { config, models } = await loadConfig();
  const cloneInstruct = models.tts.cloneInstruct;
  if (!cloneInstruct) {
    throw new RedubError('config/models.json is missing tts.cloneInstruct.');
  }
  const storage = openStorage();
  if (!storage) {
    throw new RedubError(
      'clone-instruct enrollment needs object storage for a public sample URL.',
      'Set STORAGE_PROVIDER and its credentials, then retry --enroll.',
    );
  }
  const key = asrObjectKey(config.oss.prefix, project.name, `clone-${Date.now()}.wav`);
  const uploaded = await storage.upload(samplePath, key, {
    expiresSeconds: 3600,
    contentType: 'audio/wav',
  });
  const endpoints = resolveEndpoints(models.endpoints);
  const retry = {
    maxRetries: config.synthesize.maxRetries,
    baseMs: config.synthesize.backoffBaseMs,
    maxMs: config.synthesize.backoffMaxMs,
  };
  try {
    return await createClonedVoice({
      endpoint: endpoints.voiceCustomization,
      enrollmentModel: cloneInstruct.enrollment.model,
      targetModel: cloneInstruct.model,
      prefix: clonePrefixFor(speaker),
      url: uploaded.url,
      language: language?.trim() || cloneInstruct.enrollment.language,
      maxPromptAudioLength: cloneInstruct.enrollment.maxPromptAudioLength,
      enablePreprocess: cloneInstruct.enrollment.enablePreprocess,
      retry,
    });
  } finally {
    await storage.remove(uploaded.objectKey);
  }
}

async function patchSpeaker(
  project: Project,
  speaker: string,
  assignment: VoiceAssignment,
): Promise<void> {
  const empty = { defaultVoice: 'Ethan', assignments: [] as VoiceAssignment[] };
  const file = existsSync(project.speakersPath)
    ? SpeakersFileSchema.parse(JSON.parse(await readFile(project.speakersPath, 'utf8')))
    : empty;
  const idx = file.assignments.findIndex((a) => a.speaker === speaker);
  const prev = idx >= 0 ? file.assignments[idx]! : undefined;
  const merged: VoiceAssignment = {
    ...prev,
    ...assignment,
    description: assignment.description || prev?.description || '',
    notes: assignment.notes || prev?.notes || '',
    cloneSampleIds: assignment.cloneSampleIds ?? prev?.cloneSampleIds,
    cloneSampleManual: prev?.cloneSampleManual,
    speechSeconds: prev?.speechSeconds,
    usableSeconds: prev?.usableSeconds,
    speakingRate: prev?.speakingRate,
    rate: prev?.rate,
    rateManual: prev?.rateManual,
  };
  const assignments =
    idx >= 0
      ? file.assignments.map((a, i) => (i === idx ? merged : a))
      : [...file.assignments, merged];
  await mkdir(project.dir, { recursive: true });
  await writeFile(
    project.speakersPath,
    `${JSON.stringify({ ...file, assignments }, null, 2)}\n`,
    'utf8',
  );
  log.info('stored enrolled voice in speakers.json', { speaker, voice: assignment.voice });
}

async function reportUnreferencedVoices(): Promise<void> {
  const { config, models } = await loadConfig();
  const cloneInstruct = models.tts.cloneInstruct;
  if (!cloneInstruct) return;
  const endpoints = resolveEndpoints(models.endpoints);
  const retry = {
    maxRetries: config.synthesize.maxRetries,
    baseMs: config.synthesize.backoffBaseMs,
    maxMs: config.synthesize.backoffMaxMs,
  };
  const listed = await listEnrolledVoices({
    endpoint: endpoints.voiceCustomization,
    enrollmentModel: cloneInstruct.enrollment.model,
    retry,
  });
  const referenced = await referencedCloneVoiceIds();
  const unused = listed.filter((v) => !referenced.has(v.voiceId));
  if (unused.length === 0) {
    log.info('every enrolled clone-instruct voice is referenced in some speakers.json');
    return;
  }
  log.info('enrolled voices not referenced by any speakers.json', {
    count: unused.length,
    voices: unused.map((v) => v.voiceId),
  });
}

export async function referencedCloneVoiceIds(): Promise<Set<string>> {
  const ids = new Set<string>();
  const root = projectsRoot();
  if (!existsSync(root)) return ids;
  for (const name of await readdir(root)) {
    const path = join(root, name, 'speakers.json');
    if (!existsSync(path)) continue;
    try {
      const file = SpeakersFileSchema.parse(JSON.parse(await readFile(path, 'utf8')));
      for (const a of file.assignments) {
        if (a.voice) ids.add(a.voice);
      }
    } catch {
      // skip a project whose speakers.json is not readable
    }
  }
  return ids;
}

export function parseIdList(raw: string | undefined): number[] | undefined {
  if (!raw?.trim()) return undefined;
  const ids = raw.split(/[,\s]+/).filter(Boolean).map((s) => Number(s));
  if (ids.some((n) => !Number.isInteger(n) || n < 0)) {
    throw new RedubError(`--ids must be non-negative integers, not ${JSON.stringify(raw)}.`);
  }
  return ids;
}

async function enrollmentClient(): Promise<{
  endpoint: string;
  enrollmentModel: string;
  retry: { maxRetries: number; baseMs: number; maxMs: number };
}> {
  const { config, models } = await loadConfig();
  const cloneInstruct = models.tts.cloneInstruct;
  if (!cloneInstruct) {
    throw new RedubError('config/models.json is missing tts.cloneInstruct.');
  }
  const endpoints = resolveEndpoints(models.endpoints);
  return {
    endpoint: endpoints.voiceCustomization,
    enrollmentModel: cloneInstruct.enrollment.model,
    retry: {
      maxRetries: config.synthesize.maxRetries,
      baseMs: config.synthesize.backoffBaseMs,
      maxMs: config.synthesize.backoffMaxMs,
    },
  };
}

export async function cloneQueryCommand(voiceId: string): Promise<void> {
  const client = await enrollmentClient();
  const details = await queryVoiceDetails({
    endpoint: client.endpoint,
    enrollmentModel: client.enrollmentModel,
    voiceId,
  });
  process.stdout.write(`${JSON.stringify(details.output, null, 2)}\n`);
}

export async function cloneDeleteCommand(voiceId: string): Promise<void> {
  const client = await enrollmentClient();
  await deleteEnrolledVoice({
    endpoint: client.endpoint,
    enrollmentModel: client.enrollmentModel,
    voiceId,
    retry: client.retry,
  });
  process.stdout.write(`Deleted ${voiceId}\n`);
}
