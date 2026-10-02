/**
 * `redub estimate` - wall-clock and API cost for a project, scaled from the
 * measured zu / zu2 / zu3 clips on this machine.
 *
 * Rates are wall-clock / source-duration (or per line) from those three
 * projects' state.json timestamps and stage stats. They are not a billed
 * invoice: ASR uses the published Singapore $0.000035/sec; LLM and TTS are
 * order-of-magnitude Model Studio list prices so a 98-minute film can be
 * budgeted before the run.
 */

import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { log, RedubError } from '../core/log.js';
import { Project } from '../core/project.js';
import { fmtDuration } from './init.js';

/** Measured on this machine from zu (43.7s), zu2 (94.2s), zu3 (44.6s). */
export const MEASURED = {
  /** Speech seconds / source seconds. */
  speechRatio: 0.636,
  /** ASR segments per second of speech. */
  segmentsPerSpeechSecond: 0.31,
  /** English TTS characters per second of source speech (≈2.6 wps × 5). */
  ttsCharsPerSpeechSecond: 13,
  /** Wall-clock / source duration. */
  extractRealtime: 0.2,
  separateRealtime: 0.74,
  transcribeRealtime: 2.04,
  /** Seconds per translated leftover-line (exchanges are similar). */
  translateSecondsPerLine: 8,
  synthesizeSecondsPerLine: 3.2,
  fitSecondsPerLine: 6.6,
  mixRealtime: 1.34,
  asrUsdPerSecond: 0.000035,
  llmUsdPerLine: 0.0004,
  ttsUsdPerChar: 0.000002,
};

export interface StageEstimate {
  stage: string;
  wallClockSeconds: number;
  apiUsd: number;
  notes: string;
}

export interface ProjectEstimate {
  durationSeconds: number;
  speechSeconds: number;
  segments: number;
  ttsCharacters: number;
  stages: StageEstimate[];
  totalWallClockSeconds: number;
  totalApiUsd: number;
}

export function estimateFromDuration(durationSeconds: number): ProjectEstimate {
  const d = Math.max(0, durationSeconds);
  const speechSeconds = Math.round(d * MEASURED.speechRatio);
  const segments = Math.max(1, Math.round(speechSeconds * MEASURED.segmentsPerSpeechSecond));
  const ttsCharacters = Math.round(speechSeconds * MEASURED.ttsCharsPerSpeechSecond);

  const stages: StageEstimate[] = [
    {
      stage: 'extract',
      wallClockSeconds: d * MEASURED.extractRealtime,
      apiUsd: 0,
      notes: 'local ffmpeg',
    },
    {
      stage: 'separate',
      wallClockSeconds: d * MEASURED.separateRealtime,
      apiUsd: 0,
      notes: 'MDX Voc_FT DirectML, measured ~0.74x realtime',
    },
    {
      stage: 'transcribe',
      wallClockSeconds: d * MEASURED.transcribeRealtime,
      apiUsd: speechSeconds * MEASURED.asrUsdPerSecond,
      notes: 'filetrans + diarization + group detect; ASR $0.000035/s billed speech',
    },
    {
      stage: 'review',
      wallClockSeconds: 0,
      apiUsd: 0,
      notes: 'human; unattended skips the stop',
    },
    {
      stage: 'plan-voices',
      wallClockSeconds: 20,
      apiUsd: 0,
      notes: 'local ranking; unattended uses gender-classified presets (no clone)',
    },
    {
      stage: 'translate',
      wallClockSeconds: segments * MEASURED.translateSecondsPerLine,
      apiUsd: segments * MEASURED.llmUsdPerLine,
      notes: 'LLM batches; rate from zu3 exchange/leftover timeouts',
    },
    {
      stage: 'synthesize',
      wallClockSeconds: segments * MEASURED.synthesizeSecondsPerLine,
      apiUsd: ttsCharacters * MEASURED.ttsUsdPerChar,
      notes: 'TTS HTTP/WS, concurrency 3, ~3.2s/line on zu3',
    },
    {
      stage: 'fit',
      wallClockSeconds: segments * MEASURED.fitSecondsPerLine,
      apiUsd: 0,
      notes: 'local rubberband/atempo; ~6.6s/line on zu3',
    },
    {
      stage: 'mix',
      wallClockSeconds: d * MEASURED.mixRealtime,
      apiUsd: 0,
      notes: '30s blocks, ≤16 inputs per ffmpeg graph',
    },
  ];

  return {
    durationSeconds: d,
    speechSeconds,
    segments,
    ttsCharacters,
    stages,
    totalWallClockSeconds: stages.reduce((s, x) => s + x.wallClockSeconds, 0),
    totalApiUsd: stages.reduce((s, x) => s + x.apiUsd, 0),
  };
}

export function formatEstimate(est: ProjectEstimate, name: string): string {
  const lines = [
    `Estimate for ${name}  duration=${fmtDuration(est.durationSeconds)}  (from zu/zu2/zu3 measured rates)`,
    `  expected segments  ${est.segments}`,
    `  speech seconds     ${est.speechSeconds}`,
    `  TTS characters     ${est.ttsCharacters}`,
    `  API cost total     $${est.totalApiUsd.toFixed(2)}`,
    `  wall-clock total   ${fmtDuration(est.totalWallClockSeconds)}`,
    '',
    '  stage          wall-clock    API $',
  ];
  for (const s of est.stages) {
    lines.push(
      `  ${s.stage.padEnd(14)} ${fmtDuration(s.wallClockSeconds).padStart(10)}    $${s.apiUsd.toFixed(3)}    ${s.notes}`,
    );
  }
  return lines.join('\n');
}

export async function estimateCommand(name: string): Promise<ProjectEstimate> {
  const project = new Project(name);
  const state = await project.readState();
  const durationSeconds = state.source.trim?.durationSeconds ?? state.source.durationSeconds;
  if (!(durationSeconds > 0)) {
    throw new RedubError('state.json has no source duration; re-run init.');
  }

  let est = estimateFromDuration(durationSeconds);
  if (existsSync(project.segmentsPath)) {
    try {
      const segs = JSON.parse(await readFile(project.segmentsPath, 'utf8')) as Array<{
        start: number;
        end: number;
      }>;
      const speech = segs.reduce((s, x) => s + Math.max(0, x.end - x.start), 0);
      est = estimateFromDuration(durationSeconds);
      est.segments = segs.length;
      est.speechSeconds = Math.round(speech);
      est.ttsCharacters = Math.round(est.speechSeconds * MEASURED.ttsCharsPerSpeechSecond);
      const translate = est.stages.find((s) => s.stage === 'translate');
      const synth = est.stages.find((s) => s.stage === 'synthesize');
      const fit = est.stages.find((s) => s.stage === 'fit');
      if (translate) {
        translate.wallClockSeconds = segs.length * MEASURED.translateSecondsPerLine;
        translate.apiUsd = segs.length * MEASURED.llmUsdPerLine;
      }
      if (synth) {
        synth.wallClockSeconds = segs.length * MEASURED.synthesizeSecondsPerLine;
        synth.apiUsd = est.ttsCharacters * MEASURED.ttsUsdPerChar;
      }
      if (fit) fit.wallClockSeconds = segs.length * MEASURED.fitSecondsPerLine;
      est.totalWallClockSeconds = est.stages.reduce((s, x) => s + x.wallClockSeconds, 0);
      est.totalApiUsd = est.stages.reduce((s, x) => s + x.apiUsd, 0);
    } catch {
      // keep duration-based estimate
    }
  }

  log.stage('estimate', `${name} ${fmtDuration(durationSeconds)}`);
  process.stdout.write(`\n${formatEstimate(est, name)}\n\n`);
  return est;
}
