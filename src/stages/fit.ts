/**
 * Stage 9: fit - time-compress each TTS take into its original dialogue slot.
 *
 * Policy lives in `planFit` (pure, unit-tested). This stage just runs ffmpeg:
 * rubberband when the build has it, otherwise atempo, and always resamples to
 * the working rate so mix can treat every take as the same format.
 */

import { existsSync } from 'node:fs';
import { mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { z } from 'zod';
import { loadConfig } from '../core/config.js';
import { duration, ffmpeg, hasRubberband } from '../core/ffmpeg.js';
import { gapBeforeNext, planFit, type FitPlan, type FitMethod } from '../core/fit.js';
import { isGroupSynth, isPassThrough } from '../core/group.js';
import { clusterCallResponseExchanges } from '../core/review-split.js';
import { withProjectLock } from '../core/lock.js';
import { log, RedubError } from '../core/log.js';
import { recordFailure } from '../core/failures.js';
import { Project, shouldSkip } from '../core/project.js';
import { countWords, targetWordCount } from '../core/speaking-rate.js';
import { loadTranslatedWithFreshSpeakers } from '../core/translated.js';
import { removeOrphanTakes } from '../core/takes.js';
import { lineWavPath, synthesizeUnlocked } from './synthesize.js';
import { rewriteLineTranslation } from './translate.js';
import { assignmentForSpeaker, SpeakersFileSchema, wordsPerSecondFor } from './voices.js';
import type { TranslatedSegment } from '../schema/segments.js';

export const FitRowSchema = z.object({
  id: z.number().int(),
  slotSeconds: z.number(),
  ttsSeconds: z.number(),
  gapSeconds: z.number().optional(),
  tempo: z.number(),
  overflowSeconds: z.number(),
  action: z.enum(['copy', 'spill', 'compress', 'overflow']),
  method: z.enum(['fits', 'spill', 'tempo', 'shorten', 'unfixed']).default('fits'),
  filter: z.string(),
});

export const FitReportSchema = z.array(FitRowSchema);
export type FitRow = z.infer<typeof FitRowSchema>;

export function fittedWavPath(project: Project, id: number): string {
  return join(project.fittedDir, `${id}.wav`);
}

export async function fitOne(
  project: Project,
  line: TranslatedSegment,
  opts: {
    sampleRate: number;
    tailToleranceSeconds: number;
    compressMaxRatio: number;
    useRubberband: boolean;
    cfg?: { ffmpegPath: string | null; ffprobePath: string | null };
    gapSeconds?: number;
  },
): Promise<FitRow> {
  const src = lineWavPath(project, line.id);
  if (!existsSync(src)) {
    throw new RedubError(
      `No TTS take for line ${line.id} at ${src}.`,
      `Run: redub synthesize ${project.name}`,
    );
  }

  const ttsSeconds = await duration(src, opts.cfg);
  const slotSeconds = Math.max(0.05, line.end - line.start);
  const gapSeconds = Math.max(0, opts.gapSeconds ?? 0);
  const plan: FitPlan = planFit(ttsSeconds, slotSeconds, {
    tailToleranceSeconds: opts.tailToleranceSeconds,
    compressMaxRatio: opts.compressMaxRatio,
    gapSeconds,
  });

  const filters: string[] = [];
  if (plan.tempo > 1.001) {
    filters.push(
      opts.useRubberband
        ? `rubberband=tempo=${plan.tempo}`
        : `atempo=${plan.tempo}`,
    );
  }
  filters.push('aformat=sample_fmts=s16:channel_layouts=stereo');

  const dest = fittedWavPath(project, line.id);
  await ffmpeg(
    [
      '-y',
      '-i',
      src,
      '-af',
      filters.join(','),
      '-ar',
      String(opts.sampleRate),
      '-ac',
      '2',
      dest,
    ],
    { cfg: opts.cfg },
  );

  return {
    id: line.id,
    slotSeconds: Math.round(slotSeconds * 1000) / 1000,
    ttsSeconds: Math.round(ttsSeconds * 1000) / 1000,
    gapSeconds: Math.round(gapSeconds * 1000) / 1000,
    tempo: plan.tempo,
    overflowSeconds: plan.overflowSeconds,
    action: plan.action,
    method: plan.method,
    filter: filters[0] ?? 'copy',
  };
}

export async function fitCommand(
  name: string,
  opts: { force?: boolean; ids?: number[] },
): Promise<void> {
  const project = new Project(name);
  await project.readState();

  if (
    !opts.force &&
    !opts.ids &&
    (await shouldSkip(project, 'fit', [project.fitReportPath], false))
  ) {
    log.info('fit already done, skipping', { hint: 'pass --force to redo' });
    return;
  }

  await withProjectLock(project.lockPath, 'fit', async () => {
    await runFit(project, opts);
  });
}

async function runFit(
  project: Project,
  opts: { force?: boolean; ids?: number[] },
): Promise<void> {
  const { config } = await loadConfig();
  if (!existsSync(project.translatedPath)) {
    throw new RedubError(`No translated.json.`, `Run: redub translate ${project.name}`);
  }
  const translated = await loadTranslatedWithFreshSpeakers(project);
  const lines = opts.ids
    ? translated.filter((l) => opts.ids!.includes(l.id))
    : translated.filter(
        (l) => l.text_en.trim().length > 0 && !isPassThrough(l),
      );

  await mkdir(project.fittedDir, { recursive: true });
  if (!opts.ids) {
    await removeOrphanTakes(project.fittedDir, new Set(lines.map((l) => l.id)), 'fitted');
  }
  const useRubberband =
    config.fit.preferRubberband && (await hasRubberband(config.ffmpeg));
  if (config.fit.preferRubberband && !useRubberband) {
    log.warn('ffmpeg has no rubberband filter; fitting with atempo (pitch will shift)');
  }

  log.stage('fit', `${lines.length} line(s)`);
  const speakers = existsSync(project.speakersPath)
    ? SpeakersFileSchema.parse(JSON.parse(await readFile(project.speakersPath, 'utf8')))
    : undefined;
  let working = [...translated];
  const exchangeIds = new Set(
    clusterCallResponseExchanges(working).flatMap((ex) => ex.map((s) => s.id)),
  );
  const rows: FitRow[] = [];
  const shortened: number[] = [];
  for (let i = 0; i < lines.length; i++) {
    log.progress(`fitting ${i + 1}/${lines.length}`);
    let current = working.find((l) => l.id === lines[i]!.id) ?? lines[i]!;
    const dest = fittedWavPath(project, current.id);
    const src = lineWavPath(project, current.id);
    if (
      !opts.force &&
      existsSync(dest) &&
      existsSync(src) &&
      (await stat(dest)).mtimeMs >= (await stat(src)).mtimeMs
    ) {
      const ttsSeconds = await duration(src, config.ffmpeg);
      const fittedSeconds = await duration(dest, config.ffmpeg);
      rows.push({
        id: current.id,
        slotSeconds: Math.max(0.05, current.end - current.start),
        ttsSeconds,
        gapSeconds: gapBeforeNext(current, working),
        tempo: 1,
        overflowSeconds: Math.max(0, fittedSeconds - (current.end - current.start)),
        action: 'copy',
        method: 'fits',
        filter: 'cached',
      });
      await writeFile(project.fitReportPath, `${JSON.stringify(rows, null, 2)}\n`, 'utf8');
      continue;
    }
    const gapSeconds = gapBeforeNext(current, working);
    const fitOpts = {
      sampleRate: config.audio.workSampleRate,
      tailToleranceSeconds: config.fit.tailToleranceSeconds,
      compressMaxRatio: config.fit.compressMaxRatio,
      useRubberband,
      cfg: config.ffmpeg,
      gapSeconds,
    };
    let row: FitRow;
    try {
      row = await fitOne(project, current, fitOpts);
    } catch (err) {
      await recordFailure(project, 'fit', current.id, err);
      continue;
    }
    let method: FitMethod = row.method;
    let tries = 0;
    const skipShorten = isGroupSynth(current) || exchangeIds.has(current.id);
    while (row.action === 'overflow' && tries < config.fit.reshortenAttempts && !skipShorten) {
      tries++;
      const wps = wordsPerSecondFor(
        speakers ? assignmentForSpeaker(speakers, current.speaker) : undefined,
        config.translate.wordsPerSecond,
      );
      const currentWords = countWords(current.text_en);
      const spillBudget = row.slotSeconds + Math.max(0, gapSeconds - 0.05);
      const target = Math.max(
        1,
        Math.min(
          currentWords - 1,
          targetWordCount(spillBudget * config.fit.compressMaxRatio, wps),
        ),
      );
      if (target >= currentWords) break;
      log.warn('take overran after spill and max tempo; retrying with a shorter translation', {
        id: current.id,
        overflowSeconds: row.overflowSeconds,
        targetWords: target,
        gapSeconds,
      });
      try {
        current = await rewriteLineTranslation(project, current, {
          reason:
            `The TTS take overran the slot plus the gap before the next line by ${row.overflowSeconds.toFixed(2)} seconds after max tempo. ` +
            `Write a shorter spoken line of at most ${target} English words. Keep required names verbatim.`,
          targetWords: target,
        });
      } catch (err) {
        log.warn('shorten retry failed; keeping the overflowing take', {
          id: current.id,
          error: (err as Error).message,
        });
        break;
      }
      working = working.map((l) => (l.id === current.id ? current : l));
      await writeFile(project.translatedPath, `${JSON.stringify(working, null, 2)}\n`, 'utf8');
      try {
        await synthesizeUnlocked(project, { force: true, ids: [current.id] });
        row = await fitOne(project, current, fitOpts);
      } catch (err) {
        await recordFailure(project, 'fit', current.id, err);
        break;
      }
      shortened.push(current.id);
      if (row.action !== 'overflow') method = 'shorten';
    }
    row = { ...row, method };
    log.info('fit line', {
      id: row.id,
      method: row.method,
      action: row.action,
      gapSeconds: row.gapSeconds,
      ttsSeconds: row.ttsSeconds,
      slotSeconds: row.slotSeconds,
      tempo: row.tempo,
      overflowSeconds: row.overflowSeconds,
    });
    rows.push(row);
    await writeFile(project.fitReportPath, `${JSON.stringify(rows, null, 2)}\n`, 'utf8');
  }
  log.progressDone();

  let report = rows;
  if (opts.ids && existsSync(project.fitReportPath)) {
    const prev = FitReportSchema.parse(JSON.parse(await readFile(project.fitReportPath, 'utf8')));
    const byId = new Map(prev.map((r) => [r.id, r]));
    for (const row of rows) byId.set(row.id, row);
    report = [...byId.values()].sort((a, b) => a.id - b.id);
  }

  await writeFile(project.fitReportPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');
  if (!opts.ids) {
    const overflow = report.filter((r) => r.action === 'overflow').length;
    await project.markStage('fit', {
      lines: report.length,
      compressed: report.filter((r) => r.action === 'compress').length,
      spilled: report.filter((r) => r.action === 'spill').length,
      shortened: report.filter((r) => r.method === 'shorten').length,
      overflow,
    });
    if (overflow > 0) {
      log.warn('some takes still overran their slot after max compression', {
        count: overflow,
        ids: report.filter((r) => r.action === 'overflow').map((r) => r.id),
        shortened: shortened.join(',') || 'none',
        report: project.fitReportPath,
      });
    }
  }
  log.info('fit complete', { lines: report.length });
  if (!opts.ids) process.stdout.write(`\nNext: redub mix ${project.name}\n\n`);
}
