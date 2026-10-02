/**
 * Rebuild per-line review samples and check long lines for internal speaker
 * change (windowed ECAPA + male/female F0). Does not import-review.
 *
 * Clusters are voice groups (a studio actor may cover several characters).
 */

import { existsSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { exportPerLineSamples, sampleGroups } from '../asr/speakers.js';
import { getToolchain } from '../core/binaries.js';
import {
  CHORAL_SAMPLE_RATE,
  medianHz,
  voicedF0sFromMono,
} from '../core/choral-audio.js';
import { loadConfig, resolveEmbedPython } from '../core/config.js';
import { readPcmF32Stereo } from '../core/ffmpeg.js';
import { log, RedubError } from '../core/log.js';
import { Project } from '../core/project.js';
import { runPython, setupVenvCommand } from '../core/python.js';
import {
  EMBED_DISTANCE_THRESHOLD,
  FEMALE_F0_MIN_HZ,
  F0_HOP_SECONDS,
  F0_MIN_VOICED,
  F0_WINDOW_SECONDS,
  LINE_DIAGNOSE_MIN_SECONDS,
  MALE_F0_MAX_HZ,
  f0GenderSplit,
  slidingWindows,
} from '../core/windows.js';
import { SegmentsFileSchema, type Segment } from '../schema/segments.js';

interface EmbedWindowFile {
  scanned?: Array<{ id: number; maxAdjacent: number; maxAt?: number; adjacentDistances?: number[] }>;
  flagged?: Array<{ id: number; maxAdjacent: number; maxAt?: number; adjacentDistances?: number[] }>;
  insufficientWindows?: Array<{ id: number }>;
}

export interface F0WindowFlag {
  id: number;
  speaker: string;
  diarized_speaker: string;
  maleWindows: number;
  femaleWindows: number;
  midWindows: number;
  mediansHz: number[];
}

export function scoreF0GenderWindows(
  samples: Float32Array,
  channels: number,
  sampleRate: number,
): { mediansHz: number[]; split: boolean } {
  const n = Math.floor(samples.length / Math.max(1, channels));
  const duration = n / sampleRate;
  const wins = slidingWindows(duration, F0_WINDOW_SECONDS, F0_HOP_SECONDS, F0_WINDOW_SECONDS);
  const mediansHz: number[] = [];
  for (const w of wins) {
    const i0 = Math.floor(w.start * sampleRate) * channels;
    const i1 = Math.min(samples.length, Math.floor(w.end * sampleRate) * channels);
    const slice = samples.subarray(i0, i1);
    const mono = new Float32Array(Math.floor(slice.length / channels));
    for (let i = 0; i < mono.length; i++) {
      if (channels >= 2) mono[i] = 0.5 * (slice[i * channels]! + slice[i * channels + 1]!);
      else mono[i] = slice[i]!;
    }
    const f0s = voicedF0sFromMono(mono, sampleRate);
    if (f0s.length < F0_MIN_VOICED) continue;
    const med = medianHz(f0s);
    if (med !== undefined) mediansHz.push(Math.round(med * 10) / 10);
  }
  return { mediansHz, split: f0GenderSplit(mediansHz) };
}

async function flagF0Splits(
  dialoguePath: string,
  segments: readonly Segment[],
  cfg: { ffmpegPath: string | null; ffprobePath: string | null },
): Promise<{ scanned: number; flagged: F0WindowFlag[] }> {
  const long = segments.filter((s) => s.end - s.start > LINE_DIAGNOSE_MIN_SECONDS);
  const flagged: F0WindowFlag[] = [];
  let scanned = 0;
  for (const [i, seg] of long.entries()) {
    try {
      const pcm = await readPcmF32Stereo(dialoguePath, {
        start: seg.start,
        duration: seg.end - seg.start,
        sampleRate: CHORAL_SAMPLE_RATE,
        cfg,
      });
      const { mediansHz, split } = scoreF0GenderWindows(pcm.samples, pcm.channels, pcm.sampleRate);
      scanned++;
      if (split) {
        flagged.push({
          id: seg.id,
          speaker: seg.speaker,
          diarized_speaker: seg.diarized_speaker || '',
          maleWindows: mediansHz.filter((f) => f < MALE_F0_MAX_HZ).length,
          femaleWindows: mediansHz.filter((f) => f > FEMALE_F0_MIN_HZ).length,
          midWindows: mediansHz.filter((f) => f >= MALE_F0_MAX_HZ && f <= FEMALE_F0_MIN_HZ).length,
          mediansHz,
        });
      }
    } catch (err) {
      log.warn('F0 window failed', { id: seg.id, error: (err as Error).message?.slice(0, 160) });
    }
    if ((i + 1) % 10 === 0) log.progress(`F0 windows ${i + 1}/${long.length}`);
  }
  log.progressDone();
  return { scanned, flagged };
}

export async function diarizeDiagnoseCommand(name: string): Promise<void> {
  const project = new Project(name);
  await project.readState();
  if (!existsSync(project.segmentsPath)) {
    throw new RedubError(`No segments.json.`, `Run: redub transcribe ${name}`);
  }
  if (!existsSync(project.dialoguePath)) {
    throw new RedubError(`No dialogue stem at ${project.dialoguePath}.`);
  }
  const { config } = await loadConfig();
  const python = resolveEmbedPython(config);
  if (!python) {
    throw new RedubError(
      'Speaker-embedding venv is missing.',
      `Build it with: ${setupVenvCommand('embed')}`,
    );
  }
  const segments = SegmentsFileSchema.parse(JSON.parse(await readFile(project.segmentsPath, 'utf8')));
  const groups = sampleGroups(segments);

  log.stage('diarize-diagnose', 'per-line samples + beep-combined groups');
  const samples = await exportPerLineSamples(
    project.dialoguePath,
    project.speakerSamplesDir,
    groups,
    config.ffmpeg,
  );

  log.stage('diarize-diagnose', 'ECAPA 1.5s windows');
  const tc = await getToolchain(config.ffmpeg);
  await runPython(
    'speaker_windows.py',
    [
      '--dialogue',
      project.dialoguePath,
      '--segments',
      project.segmentsPath,
      '--out',
      project.embedWindowsPath,
      '--ffmpeg',
      tc.ffmpeg.path,
    ],
    {
      pythonPath: python,
      onEvent: (ev) => {
        if (ev.event === 'progress') log.progress(`embed windows ${ev.done}/${ev.total}`);
        else if (ev.event === 'info') log.info(String(ev.msg ?? 'embed-windows'), ev);
      },
    },
  );
  log.progressDone();
  const embed = JSON.parse(await readFile(project.embedWindowsPath, 'utf8')) as EmbedWindowFile;

  log.stage('diarize-diagnose', 'F0 0.5s male/female windows');
  const f0 = await flagF0Splits(project.dialoguePath, segments, config.ffmpeg);

  const embedIds = (embed.flagged ?? []).map((r) => r.id).sort((a, b) => a - b);
  const f0Ids = f0.flagged.map((r) => r.id).sort((a, b) => a - b);
  const overlap = embedIds.filter((id) => f0Ids.includes(id));
  const longCount = segments.filter((s) => s.end - s.start > LINE_DIAGNOSE_MIN_SECONDS).length;

  const report = {
    note: 'Clusters are voice groups, not characters. This film was likely post-dubbed; one actor may cover several roles.',
    samples: {
      dir: project.speakerSamplesDir,
      groups: [...groups.keys()].sort(),
      groupCount: samples.groups,
      lineFiles: samples.lines,
    },
    embedWindows: {
      threshold: EMBED_DISTANCE_THRESHOLD,
      scanned: embed.scanned?.length ?? 0,
      flagged: embedIds.length,
      ids: embedIds,
      insufficientWindows: (embed.insufficientWindows ?? []).map((r) => r.id),
      details: embed.flagged ?? [],
    },
    f0Windows: {
      maleBelowHz: MALE_F0_MAX_HZ,
      femaleAboveHz: FEMALE_F0_MIN_HZ,
      longSegments: longCount,
      scanned: f0.scanned,
      flagged: f0Ids.length,
      ids: f0Ids,
      details: f0.flagged,
    },
    overlap: { count: overlap.length, ids: overlap },
  };
  await writeFile(project.diarizeDiagnosePath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');

  process.stdout.write(
    `\nDiarize-diagnose ${project.name} (voice groups, not characters)\n` +
      `samples: ${project.speakerSamplesDir}\\<group>\\<id>_<start>.wav and <group>.wav (300ms beep between lines)\n` +
      `groups: ${[...groups.keys()].sort().join(', ')}\n` +
      `ECAPA adjacent cosine > ${EMBED_DISTANCE_THRESHOLD}: ${embedIds.length}/${embed.scanned?.length ?? 0} scanned` +
      (embedIds.length ? `  ids ${embedIds.join(', ')}` : '') +
      `\n` +
      `F0 male (<${MALE_F0_MAX_HZ} Hz) and female (>${FEMALE_F0_MIN_HZ} Hz) in one line: ${f0Ids.length}/${f0.scanned} scanned` +
      (f0Ids.length ? `  ids ${f0Ids.join(', ')}` : '') +
      `\n` +
      `overlap: ${overlap.length}` +
      (overlap.length ? `  ids ${overlap.join(', ')}` : '') +
      `\n` +
      `report: ${project.diarizeDiagnosePath}\n` +
      `Did not import-review.\n\n`,
  );
}
