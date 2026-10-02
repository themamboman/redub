/**
 * Unattended plan-voices: pyannote voice groups when present, per-segment
 * gender from a speech classifier, _m / _f sub-speakers for mixed groups, and
 * distinct presets per sub-speaker. F0 is measured only as a logged reference.
 */

import { existsSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { medianHz, voicedF0sFromMono } from '../core/choral-audio.js';
import { resolveEmbedPython } from '../core/config.js';
import { readPcmF32Stereo } from '../core/ffmpeg.js';
import {
  assignGenderPresets,
  MIXED_MINORITY_SHARE,
  planByGender,
  type Gender,
  type GenderReading,
} from '../core/gender-plan.js';
import { log, RedubError } from '../core/log.js';
import { Project } from '../core/project.js';
import { runPython } from '../core/python.js';
import { majorityTurnSpeaker, type PyannoteTurn } from '../core/resegment.js';
import { speechSeconds, usableSeconds, type PlanSegment } from '../core/voice-plan.js';
import type { Config } from '../schema/config.js';
import { SegmentsFileSchema, type Segment } from '../schema/segments.js';
import { SpeakersFileSchema, type SpeakersFile, type VoiceAssignment } from './voices.js';

const MIN_CLASSIFY_SECONDS = 1.0;
const MIN_CONFIDENCE = 0.7;

interface GenderFile {
  model: string;
  minSeconds: number;
  minConfidence: number;
  segments: Array<{
    id: number;
    start: number;
    end: number;
    label: Gender | null;
    pFemale: number | null;
    reason?: string;
    windowFemaleShare?: number;
  }>;
}

function genderFileMatches(file: GenderFile, segments: readonly Segment[]): boolean {
  if (file.segments.length !== segments.length) return false;
  if (file.minSeconds !== MIN_CLASSIFY_SECONDS || file.minConfidence !== MIN_CONFIDENCE) return false;
  const byId = new Map(file.segments.map((s) => [s.id, s]));
  return segments.every((s) => {
    const g = byId.get(s.id);
    return g !== undefined && Math.abs(g.start - s.start) < 0.002 && Math.abs(g.end - s.end) < 0.002;
  });
}

async function classifyGender(
  project: Project,
  segments: readonly Segment[],
  config: Config,
  force: boolean,
): Promise<GenderFile> {
  const outPath = project.path('asr', 'gender.json');
  if (!force && existsSync(outPath)) {
    const cached = JSON.parse(await readFile(outPath, 'utf8')) as GenderFile;
    if (genderFileMatches(cached, segments)) {
      log.info('reusing per-segment gender labels', { path: outPath, model: cached.model });
      return cached;
    }
  }
  const python = resolveEmbedPython(config);
  if (!python) {
    throw new RedubError('Speaker-embedding venv is missing.', 'Build it with: .\\python\\setup_venv.ps1 -Embed');
  }
  const inputPath = project.path('asr', 'gender-input.json');
  await writeFile(
    inputPath,
    JSON.stringify(segments.map((s) => ({ id: s.id, start: s.start, end: s.end }))),
    'utf8',
  );
  log.stage('plan-voices', `classifying voice gender on ${segments.length} segment(s)`);
  await runPython(
    'gender_segments.py',
    [
      '--dialogue', project.dialoguePath,
      '--segments', inputPath,
      '--out', outPath,
      '--min-seconds', String(MIN_CLASSIFY_SECONDS),
      '--min-confidence', String(MIN_CONFIDENCE),
    ],
    {
      pythonPath: python,
      onEvent: (ev) => {
        if (ev.event === 'progress') log.progress(`gender ${String(ev.done)}/${String(ev.total)}`);
        else if (ev.event === 'info') log.info(String(ev.msg ?? 'gender'), ev);
      },
    },
  );
  log.progressDone();
  return JSON.parse(await readFile(outPath, 'utf8')) as GenderFile;
}

async function segmentF0(
  project: Project,
  seg: Segment,
  cfg: Config['ffmpeg'],
): Promise<number | undefined> {
  const pcm = await readPcmF32Stereo(project.dialoguePath, {
    start: seg.start,
    duration: seg.end - seg.start,
    cfg,
  });
  const n = Math.floor(pcm.samples.length / 2);
  const mono = new Float32Array(n);
  for (let i = 0; i < n; i++) mono[i] = 0.5 * (pcm.samples[2 * i]! + pcm.samples[2 * i + 1]!);
  const hz = medianHz(voicedF0sFromMono(mono, pcm.sampleRate));
  return hz === undefined ? undefined : Math.round(hz);
}

export interface UnattendedPlanOptions {
  force?: boolean;
  /** 'asr' ignores pyannote turns even when present. */
  groups?: 'auto' | 'asr';
  /** Write segments.<name>.json and speakers.<name>.json instead of the live files. */
  proposal?: string;
}

export async function planVoicesUnattended(
  project: Project,
  segments: Segment[],
  config: Config,
  opts: UnattendedPlanOptions = {},
): Promise<void> {
  let relabelled = segments;
  let source = 'asr diarization';
  if (opts.groups !== 'asr' && existsSync(project.pyannotePath)) {
    const turns = (JSON.parse(await readFile(project.pyannotePath, 'utf8')) as { turns?: PyannoteTurn[] })
      .turns ?? [];
    if (turns.length > 0) {
      source = 'pyannote';
      relabelled = segments.map((s) => ({
        ...s,
        speaker: majorityTurnSpeaker(s, turns) || s.speaker,
      }));
    }
  }
  if (source !== 'pyannote' && opts.groups !== 'asr') {
    log.warn('no pyannote turns; voice groups follow ASR diarization', {
      hint: `redub resegment ${project.name}`,
    });
  }

  const gender = await classifyGender(project, relabelled, config, opts.force ?? false);
  const readings: GenderReading[] = gender.segments.map((g) => ({
    id: g.id,
    label: g.label,
    pFemale: g.pFemale,
  }));
  const plan = planByGender(relabelled, readings);
  const voices = assignGenderPresets(plan.groups);

  const f0ById = new Map<number, number | undefined>();
  for (const seg of relabelled) {
    if (seg.kind !== 'speech' || seg.end - seg.start < MIN_CLASSIFY_SECONDS) continue;
    try {
      f0ById.set(seg.id, await segmentF0(project, seg, config.ffmpeg));
    } catch {
      f0ById.set(seg.id, undefined);
    }
  }

  for (const s of plan.speakers) {
    const f0s = relabelled
      .filter((seg) => seg.speaker === s.speaker)
      .map((seg) => f0ById.get(seg.id))
      .filter((v): v is number => v !== undefined);
    log.info('voice gender', {
      speaker: s.speaker,
      male: s.male,
      female: s.female,
      inherited: s.inherited,
      majority: s.majority,
      minorityShare: Math.round(s.minorityShare * 1000) / 1000,
      split: s.split,
      f0MedianHzReference: medianHz(f0s) ?? 0,
    });
  }

  const suffix = opts.proposal ? `.${opts.proposal}` : '';
  const segmentsOut = opts.proposal ? project.path(`segments${suffix}.json`) : project.segmentsPath;
  const speakersOut = opts.proposal ? project.path(`speakers${suffix}.json`) : project.speakersPath;
  const updated = SegmentsFileSchema.parse(
    relabelled.map((s) => ({ ...s, speaker: plan.segments.get(s.id)!.speaker })),
  );
  await writeFile(segmentsOut, `${JSON.stringify(updated, null, 2)}\n`, 'utf8');

  const planSegs: PlanSegment[] = updated.map((s) => ({
    id: s.id,
    start: s.start,
    end: s.end,
    speaker: s.speaker,
    kind: s.kind,
    notes: s.notes,
    nonverbal: s.kind === 'nonverbal' || s.kind === 'group',
  }));
  const existing = existsSync(project.speakersPath)
    ? SpeakersFileSchema.parse(JSON.parse(await readFile(project.speakersPath, 'utf8')))
    : undefined;
  const assignments: VoiceAssignment[] = plan.groups.map((g) => ({
    speaker: g.speaker,
    mode: 'preset',
    voice: voices.get(g.speaker)!,
    description: '',
    notes: `unattended ${g.gender} preset (${voices.get(g.speaker)}); ${source} group ${g.parent}; no cloning`,
    speechSeconds: speechSeconds(planSegs, g.speaker),
    usableSeconds: usableSeconds(planSegs, g.speaker),
  }));
  const file: SpeakersFile = { defaultVoice: existing?.defaultVoice ?? 'Ethan', assignments };
  await writeFile(speakersOut, `${JSON.stringify(file, null, 2)}\n`, 'utf8');

  const report = {
    classifier: gender.model,
    minSeconds: gender.minSeconds,
    minConfidence: gender.minConfidence,
    mixedMinorityShare: MIXED_MINORITY_SHARE,
    voiceGroups: source,
    speakers: plan.speakers,
    groups: plan.groups.map((g) => ({ ...g, voice: voices.get(g.speaker) })),
    segments: relabelled.map((s) => {
      const g = gender.segments.find((x) => x.id === s.id);
      const p = plan.segments.get(s.id)!;
      return {
        id: s.id,
        start: s.start,
        end: s.end,
        kind: s.kind,
        asrSpeaker: s.diarized_speaker ?? '',
        group: s.speaker,
        label: g?.label ?? null,
        pFemale: g?.pFemale ?? null,
        reason: g?.reason ?? '',
        windowFemaleShare: g?.windowFemaleShare,
        gender: p.gender,
        inherited: p.inherited,
        speaker: p.speaker,
        f0MedianHzReference: f0ById.get(s.id) ?? null,
      };
    }),
  };
  const reportPath = project.path('asr', `voice-gender${suffix}.json`);
  await writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');

  if (opts.proposal) {
    log.info('voice plan proposal written; live segments.json and speakers.json untouched', {
      segments: segmentsOut,
      speakers: speakersOut,
      report: reportPath,
    });
  } else {
    await project.markStage('plan-voices', {
      speakers: assignments.length,
      cloneInstruct: 0,
      voiceGroups: source,
      splitSpeakers: plan.speakers.filter((s) => s.split).length,
    });
    log.info('voice plan written', { path: speakersOut, report: reportPath });
  }
  process.stdout.write(
    `\nUnattended voice plan for ${project.name} (${source} groups, ${gender.model}):\n` +
      plan.groups
        .map((g) => `  ${g.speaker}: ${g.gender} ${voices.get(g.speaker)}  lines=${g.lines} seconds=${g.seconds}`)
        .join('\n') +
      `\n\nReport: ${reportPath}\n\n`,
  );
}
