/**
 * Synthetic 2-hour mix of 1500 short tones. Proves block/submix scaling and
 * mid-mix resume without a 1500-input filter graph. Not billed.
 */

import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { loadConfig } from '../core/config.js';
import { concatListEntry, duration, ffmpeg, meanVolumeDb } from '../core/ffmpeg.js';
import { log } from '../core/log.js';
import { MIX_MAX_LINE_INPUTS, renderMixBlocks, type MixLine } from './mix.js';

export const MIX_SCALE_DURATION = 7200;
export const MIX_SCALE_LINES = 1500;
export const MIX_SCALE_TONE_SECONDS = 0.2;
const SPACING = MIX_SCALE_DURATION / MIX_SCALE_LINES;

export function mixScaleStarts(count = MIX_SCALE_LINES, duration = MIX_SCALE_DURATION): number[] {
  const spacing = duration / count;
  return Array.from({ length: count }, (_, i) =>
    Math.max(0, i * spacing + (i % 2 === 0 ? 0.02 : -0.02)),
  );
}

export async function mixScaleProbeCommand(opts: {
  stopAfter?: number;
  cacheDir?: string;
  lines?: number;
  durationSeconds?: number;
} = {}): Promise<void> {
  const { config } = await loadConfig();
  const tmp = await mkdtemp(join(tmpdir(), 'redub-mix-scale-'));
  const cacheDir = opts.cacheDir ?? join(tmp, 'blocks');
  const durationSeconds = opts.durationSeconds ?? MIX_SCALE_DURATION;
  const lineCount = opts.lines ?? MIX_SCALE_LINES;
  const starts = mixScaleStarts(lineCount, durationSeconds);
  const rssStart = process.memoryUsage().rss;

  try {
    const bg = join(tmp, 'bg.flac');
    const tone = join(tmp, 'tone.wav');
    log.stage(
      'mix-scale-probe',
      `${lineCount} tones over ${durationSeconds}s, maxInputs=${MIX_MAX_LINE_INPUTS}`,
    );
    await ffmpeg(
      [
        '-y',
        '-f',
        'lavfi',
        '-i',
        `anullsrc=r=${config.audio.workSampleRate}:cl=stereo`,
        '-t',
        String(durationSeconds),
        '-c:a',
        'flac',
        bg,
      ],
      { cfg: config.ffmpeg },
    );
    await ffmpeg(
      [
        '-y',
        '-f',
        'lavfi',
        '-i',
        `sine=frequency=440:duration=${MIX_SCALE_TONE_SECONDS}`,
        '-ar',
        String(config.audio.workSampleRate),
        '-ac',
        '2',
        tone,
      ],
      { cfg: config.ffmpeg },
    );

    const lines: MixLine[] = starts.map((start, i) => ({
      id: i + 1,
      start,
      path: tone,
      duration: MIX_SCALE_TONE_SECONDS,
    }));

    const first = await renderMixBlocks({
      backgroundPath: bg,
      lines,
      totalSeconds: durationSeconds,
      blockSeconds: config.mix.renderBlockSeconds,
      sampleRate: config.audio.workSampleRate,
      cacheDir,
      stopAfter: opts.stopAfter,
      maxInputs: config.mix.maxInputsPerGraph ?? MIX_MAX_LINE_INPUTS,
    });

    let second = first;
    if (opts.stopAfter !== undefined) {
      log.info('simulating crash; resuming mix-scale-probe');
      second = await renderMixBlocks({
        backgroundPath: bg,
        lines,
        totalSeconds: durationSeconds,
        blockSeconds: config.mix.renderBlockSeconds,
        sampleRate: config.audio.workSampleRate,
        cacheDir,
        maxInputs: config.mix.maxInputsPerGraph ?? MIX_MAX_LINE_INPUTS,
      });
    }

    const concat = join(tmp, 'concat.wav');
    const listPath = join(tmp, 'concat.txt');
    await writeFile(listPath, second.blocks.map((p) => concatListEntry(p)).join('\n') + '\n', 'utf8');
    await ffmpeg(
      ['-y', '-f', 'concat', '-safe', '0', '-i', listPath, '-c', 'pcm_s16le', concat],
      { cfg: config.ffmpeg },
    );

    const checkIds = [0, 1, Math.floor(lineCount / 2), lineCount - 1];
    const placements: Array<{ id: number; expected: number; db: number; ok: boolean }> = [];
    for (const idx of checkIds) {
      const expected = starts[idx]!;
      const db = await meanVolumeDb(concat, {
        start: expected,
        duration: MIX_SCALE_TONE_SECONDS,
        cfg: config.ffmpeg,
      });
      placements.push({ id: idx + 1, expected, db, ok: db > -40 });
    }

    const rssPeak = Math.max(first.peakRssMb, second.peakRssMb, process.memoryUsage().rss / 1e6);
    const outDuration = await duration(concat, config.ffmpeg);
    log.info('mix-scale-probe complete', {
      duration: outDuration,
      rendered: second.rendered,
      skipped: second.skipped,
      peakRssMb: Math.round(rssPeak * 10) / 10,
      rssStartMb: Math.round(rssStart / 1e6),
      placementsOk: placements.filter((p) => p.ok).length,
    });
    process.stdout.write(
      `\nMix scale probe\n` +
        `  lines=${lineCount} duration=${outDuration.toFixed(1)}s\n` +
        `  blocks rendered=${second.rendered} cached=${second.skipped}\n` +
        `  peak RSS=${rssPeak.toFixed(0)} MB (limit ~6000 MB)\n` +
        `  placement checks: ${placements.map((p) => `id ${p.id} ${p.expected.toFixed(3)}s ${p.db.toFixed(1)}dB ${p.ok ? 'ok' : 'MISS'}`).join('; ')}\n\n`,
    );
  } finally {
    if (!opts.cacheDir) await rm(tmp, { recursive: true, force: true });
  }
}
