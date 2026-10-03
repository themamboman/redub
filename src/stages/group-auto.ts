/**
 * Apply the unattended kind=group rule (core/group-auto.ts) to a project.
 *
 * Used inside `redub run --unattended` just before the review CSV is imported,
 * and as `redub group-auto` on a project that has already been dubbed, where it
 * also clears the stale English for replaced lines so `translate --missing`
 * redoes only those.
 */

import { existsSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { loadConfig } from '../core/config.js';
import { parseCsv, toCsv } from '../core/csv.js';
import {
  mergeAutoGroupRows,
  type AutoGroupDecision,
  type CsvRow,
  type GroupAutoThresholds,
} from '../core/group-auto.js';
import type { GroupScoreRow } from '../core/group-detect.js';
import { log } from '../core/log.js';
import { Project } from '../core/project.js';
import { TranslatedFileSchema } from '../schema/segments.js';
import { REVIEW_COLUMNS, currentReviewCsvText, importReviewCommand } from './review.js';

export async function autoGroupThresholds(): Promise<GroupAutoThresholds | undefined> {
  const { config } = await loadConfig();
  const auto = config.groupDetect.autoApply;
  return auto.enabled ? auto : undefined;
}

/** Decide replacements for review rows; logs every row it would change. */
export async function decideAutoGroupRows(
  project: Project,
  reviewRows: CsvRow[],
  t: GroupAutoThresholds,
): Promise<{ rows: CsvRow[]; decisions: AutoGroupDecision[] }> {
  if (!existsSync(project.groupScoresPath)) {
    log.info('group auto-apply skipped: no group scores', { path: project.groupScoresPath });
    return { rows: reviewRows, decisions: [] };
  }
  const scores = JSON.parse(await readFile(project.groupScoresPath, 'utf8')) as GroupScoreRow[];
  const splitRows = existsSync(project.splitsCsvPath)
    ? parseCsv(await readFile(project.splitsCsvPath, 'utf8'))
    : [];
  const result = mergeAutoGroupRows(reviewRows, splitRows, scores, t);
  for (const d of result.decisions) {
    log.info('group auto-apply', {
      id: d.parentId,
      score: d.score,
      audioPoints: d.audioPoints,
      split: d.split,
      rows: d.rows.map((r) => `${r.id}:${r.kind}`).join(' '),
    });
  }
  if (result.decisions.length === 0) {
    log.info('group auto-apply: no row met the thresholds', { ...t });
  }
  return result;
}

/** Rewrite the review CSV on disk with auto-applied group rows. */
export async function applyAutoGroupToReviewCsv(
  project: Project,
  t: GroupAutoThresholds,
): Promise<AutoGroupDecision[]> {
  if (!existsSync(project.reviewCsvPath)) return [];
  const rows = parseCsv(await readFile(project.reviewCsvPath, 'utf8'));
  const { rows: next, decisions } = await decideAutoGroupRows(project, rows, t);
  if (decisions.length > 0) await writeRows(project.reviewCsvPath, next);
  return decisions;
}

export async function groupAutoCommand(name: string, opts: { dryRun?: boolean } = {}): Promise<void> {
  const project = new Project(name);
  await project.readState();
  const t = await autoGroupThresholds();
  if (!t) {
    process.stdout.write('\ngroupDetect.autoApply.enabled is false in config.json; nothing to do.\n\n');
    return;
  }

  // Start from segments.json, not a possibly stale review CSV, so the import
  // changes nothing except the auto-applied rows.
  const rows = parseCsv(await currentReviewCsvText(project));
  const { rows: next, decisions } = await decideAutoGroupRows(project, rows, t);
  if (decisions.length === 0) {
    process.stdout.write('\nNo row met the auto-apply thresholds. Nothing changed.\n\n');
    return;
  }
  for (const d of decisions) {
    process.stdout.write(
      `\n${d.parentId}  score=${d.score} audio=${d.audioPoints}  ${d.split ? 'split into' : 'kind=group'}:\n` +
        d.rows
          .map((r) => `  ${String(r.id).padEnd(6)} ${String(r.kind).padEnd(7)} ${r.text_original}`)
          .join('\n') +
        '\n',
    );
  }
  if (opts.dryRun) {
    process.stdout.write('\nDry run: nothing written.\n\n');
    return;
  }

  await writeRows(project.reviewCsvPath, next);
  await importReviewCommand(name);
  const replaced = await dropTranslations(project, decisions.map((d) => d.parentId));

  const segments = JSON.parse(await readFile(project.segmentsPath, 'utf8')) as Array<{
    id: number;
    start: number;
  }>;
  const ids = decisions
    .flatMap((d) => d.rows.map((r) => Number(r.start)))
    .map((start) => segments.find((s) => Math.abs(s.start - start) < 0.0005)?.id)
    .filter((id): id is number => id !== undefined);
  const list = [...new Set(ids)].sort((a, b) => a - b).join(',');
  process.stdout.write(
    `\nCleared English for ${replaced} replaced line(s). Redo only the new lines:\n` +
      `  redub translate ${name} --missing\n` +
      `  redub synthesize ${name} --ids ${list}\n` +
      `  redub fit ${name} --ids ${list}\n` +
      `  redub mix ${name} --force --output <file>.mkv\n\n`,
  );
}

async function writeRows(path: string, rows: CsvRow[]): Promise<void> {
  const columns = [...REVIEW_COLUMNS] as string[];
  for (const row of rows) {
    for (const key of Object.keys(row)) if (!columns.includes(key)) columns.push(key);
  }
  await writeFile(path, toCsv(columns, rows.map((r) => columns.map((c) => r[c] ?? ''))), 'utf8');
}

async function dropTranslations(project: Project, ids: number[]): Promise<number> {
  if (!existsSync(project.translatedPath)) return 0;
  const translated = TranslatedFileSchema.parse(
    JSON.parse(await readFile(project.translatedPath, 'utf8')),
  );
  const drop = new Set(ids);
  const kept = translated.filter((line) => !drop.has(line.id));
  await writeFile(project.translatedPath, `${JSON.stringify(kept, null, 2)}\n`, 'utf8');
  return translated.length - kept.length;
}
