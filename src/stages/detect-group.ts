/**
 * Flag-only group detection on an existing project: audio + heuristics + LLM,
 * review CSV flags, and optional split-suggest rows for long flagged lines.
 */

import { existsSync } from 'node:fs';
import { readFile, unlink, writeFile } from 'node:fs/promises';
import { loadConfig } from '../core/config.js';
import { parseCsv, requireColumns, toCsv } from '../core/csv.js';
import { resolveEndpoints } from '../core/endpoints.js';
import {
  FLAG_MIN_SCORE,
  MIN_SPLIT_SUGGEST_SECONDS,
  assignExchangeRoles,
  combineGroupScore,
  formatLikelyGroupFlag,
  llmFlagGroupLines,
  measureChoralFeatures,
  scoreLikelyGroup,
  trimmedSpan,
  type GroupScoreRow,
} from '../core/group-detect.js';
import { emptyChoralFeatures } from '../core/choral-audio.js';
import type { BinaryConfig } from '../core/binaries.js';
import { looksLikeChant } from '../core/group.js';
import { log, RedubError } from '../core/log.js';
import { Project } from '../core/project.js';
import {
  suggestSplitChildren,
  type SuggestedChild,
  type WordTiming,
  type WordsEntry,
} from '../core/review-split.js';
import { SegmentsFileSchema, type Segment } from '../schema/segments.js';
import { REVIEW_COLUMNS } from './review.js';

export const SPLIT_SUGGEST_COLUMNS = ['parent_id', ...REVIEW_COLUMNS] as const;

export async function detectGroupCommand(
  name: string,
  opts: { skipLlm?: boolean; minScore?: number } = {},
): Promise<void> {
  const project = new Project(name);
  await project.readState();
  const { config } = await loadConfig();
  const minScore = opts.minScore ?? config.groupDetect.minScore ?? FLAG_MIN_SCORE;
  const rows = await applyGroupDetection(project, { ...opts, minScore });
  const flagged = rows.filter((r) => r.flag);
  log.info('group detection', {
    segments: rows.length,
    flagged: flagged.length,
    minScore,
  });
  process.stdout.write(
    `\nFlagged ${flagged.length}/${rows.length} (score>=${minScore}). Kind was not changed.\n` +
      `Set kind=group only for role=crowd; keep role=leader as speech.\n` +
      (existsSync(project.splitsCsvPath)
        ? `Suggested splits: ${project.splitsCsvPath}\n`
        : '') +
      `Scores: ${project.groupScoresPath}\n\n`,
  );
}

export async function applyGroupDetection(
  project: Project,
  opts: { skipLlm?: boolean; minScore?: number } = {},
): Promise<GroupScoreRow[]> {
  if (!existsSync(project.segmentsPath)) {
    throw new RedubError(`No segments.json at ${project.segmentsPath}.`);
  }
  const { config, models } = await loadConfig();
  const minScore = opts.minScore ?? config.groupDetect.minScore ?? FLAG_MIN_SCORE;
  const segments = SegmentsFileSchema.parse(JSON.parse(await readFile(project.segmentsPath, 'utf8')));
  const words = existsSync(project.wordsPath)
    ? (JSON.parse(await readFile(project.wordsPath, 'utf8')) as WordsEntry[]).flatMap((e) => e.words)
    : [];

  let llm = new Map<number, { match: boolean; reason: string }>();
  if (!opts.skipLlm) {
    const endpoints = resolveEndpoints(models.endpoints);
    llm = await llmFlagGroupLines({
      segments: segments.map((s) => ({
        id: s.id,
        speaker: s.speaker,
        text_original: s.text_original,
      })),
      endpoint: endpoints.compatibleMode,
      model: models.llm.model,
      temperature: models.llm.temperature,
      retry: {
        maxRetries: models.llm.maxRetries + 1,
        baseMs: config.synthesize.backoffBaseMs,
        maxMs: config.synthesize.backoffMaxMs,
      },
    });
  }

  const rows = await scoreLikelyGroup({
    segments,
    words,
    dialoguePath: existsSync(project.dialoguePath) ? project.dialoguePath : undefined,
    cfg: config.ffmpeg,
    llm,
    minScore,
  });

  const flagById = new Map(rows.map((r) => [r.id, r.flag]));
  const next: Segment[] = segments.map((s) => {
    const flag = flagById.get(s.id) ?? '';
    const keep =
      flag || (!(s.flag ?? '').startsWith('likely-group') ? (s.flag ?? '') : '');
    return { ...s, flag: keep };
  });
  await writeFile(project.segmentsPath, `${JSON.stringify(next, null, 2)}\n`, 'utf8');
  await writeFile(project.groupScoresPath, `${JSON.stringify(rows, null, 2)}\n`, 'utf8');
  await patchReviewCsvFlags(project, next);
  await writeSuggestedSplits(project, next, rows, config.ffmpeg);
  return rows;
}

async function patchReviewCsvFlags(project: Project, segments: Segment[]): Promise<void> {
  if (!existsSync(project.reviewCsvPath)) return;
  const rows = parseCsv(await readFile(project.reviewCsvPath, 'utf8'));
  requireColumns(rows, ['id'], project.reviewCsvPath);
  const byId = new Map(segments.map((s) => [String(s.id), s]));
  const header = Object.keys(rows[0] ?? {});
  const columns = header.includes('flag') ? header : [...REVIEW_COLUMNS];
  const rebuilt = rows.map((row) => {
    const seg = byId.get(String(row.id ?? '').trim());
    if (!seg) return row;
    return { ...row, flag: seg.flag ?? '' };
  });
  const csv = toCsv(
    columns,
    rebuilt.map((r) => columns.map((c) => r[c] ?? '')),
  );
  await writeFile(project.reviewCsvPath, csv, 'utf8');
}

async function writeSuggestedSplits(
  project: Project,
  segments: Segment[],
  scores: GroupScoreRow[],
  cfg: BinaryConfig,
): Promise<void> {
  const wordsEntries: WordsEntry[] = existsSync(project.wordsPath)
    ? (JSON.parse(await readFile(project.wordsPath, 'utf8')) as WordsEntry[])
    : [];
  const allWords = wordsEntries.flatMap((e) => e.words);
  const flaggedLong = scores.filter(
    (r) => r.flag && r.end - r.start >= MIN_SPLIT_SUGGEST_SECONDS - 0.001,
  );
  const blocks: Array<{ parentId: number; children: SuggestedChild[] }> = [];
  for (const row of flaggedLong) {
    const parent = segments.find((s) => s.id === row.id);
    if (!parent) continue;
    const fromParent = wordsEntries.find((e) => e.id === parent.id)?.words ?? [];
    const words: WordTiming[] =
      fromParent.length > 0
        ? fromParent
        : allWords.filter((w) => w.end > parent.start && w.start < parent.end);
    try {
      const children = await decorateSplitChildren(
        suggestSplitChildren(parent, words),
        project,
        cfg,
      );
      blocks.push({ parentId: parent.id, children });
    } catch (err) {
      log.info('split-suggest skipped', { id: parent.id, error: (err as Error).message });
    }
  }
  if (blocks.length === 0) {
    if (existsSync(project.splitsCsvPath)) {
      await unlink(project.splitsCsvPath);
    }
    return;
  }
  const dataRows: Array<Array<string | number>> = [];
  for (const block of blocks) {
    for (const child of block.children) {
      dataRows.push([
        block.parentId,
        child.csvId,
        child.start.toFixed(3),
        child.end.toFixed(3),
        child.speaker,
        child.kind,
        child.flag,
        child.mode,
        child.voices,
        child.text_original,
        child.notes,
        child.repeatOfCsvId ?? '',
      ]);
    }
  }
  await writeFile(project.splitsCsvPath, toCsv([...SPLIT_SUGGEST_COLUMNS], dataRows), 'utf8');
  log.info('wrote suggested splits for flagged long segments', {
    path: project.splitsCsvPath,
    parents: blocks.map((b) => b.parentId).join(','),
  });
}

async function decorateSplitChildren(
  children: SuggestedChild[],
  project: Project,
  cfg: BinaryConfig,
): Promise<SuggestedChild[]> {
  const dialoguePath = existsSync(project.dialoguePath) ? project.dialoguePath : undefined;
  const spans = children.map((child, i) => ({
    id: i,
    start: child.start,
    end: child.end,
    text_original: child.text_original,
    speaker: child.speaker,
  }));
  const audioById = new Map<number, ReturnType<typeof emptyChoralFeatures>>();
  const scored: Array<{ child: SuggestedChild; combined: ReturnType<typeof combineGroupScore> }> =
    [];
  for (let i = 0; i < children.length; i++) {
    const child = children[i]!;
    const structuralCrowd = child.kind === 'group' || looksLikeChant(child.text_original);
    let audio = emptyChoralFeatures();
    if (dialoguePath) {
      const inner = trimmedSpan(child) ?? { start: child.start, end: child.end };
      audio = await measureChoralFeatures(dialoguePath, inner, cfg);
    }
    audioById.set(i, audio);
    const combined = combineGroupScore({
      overlapping: false,
      chantLike: structuralCrowd,
      callResponseStructure: true,
      lowConfidenceLoud: false,
      audio,
    });
    scored.push({ child, combined });
  }
  const scoreById = new Map(scored.map((s, i) => [i, s.combined.score]));
  const roles = assignExchangeRoles(spans, audioById, scoreById, FLAG_MIN_SCORE);
  return scored.map((s, i) => {
    const role = roles.get(i) ?? (s.child.kind === 'group' ? 'crowd' : 'leader');
    const kind = role === 'crowd' ? 'group' : 'speech';
    return {
      ...s.child,
      kind,
      flag: formatLikelyGroupFlag(s.combined.score, s.combined.reasons, role),
      mode: kind === 'group' ? s.child.mode || 'group-synth' : '',
      voices: kind === 'group' ? s.child.voices : '',
    };
  });
}
