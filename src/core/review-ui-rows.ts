/**
 * Review-UI row helpers: pyannote voice groups, playhead splits, CSV dump.
 * Does not import-review or touch segments.json.
 */

import { toCsv } from './csv.js';
import { RedubError } from './log.js';
import { childCsvId, parseReviewId } from './review-split.js';
import { joinWordTexts, wordsInSpan, type WordStamp } from './resegment.js';

export const MIX_PAD_SECONDS = 0.5;
export const MIN_MANUAL_SPLIT_SECONDS = 0.05;

export const REVIEW_UI_COLUMNS = [
  'id',
  'start',
  'end',
  'speaker',
  'kind',
  'flag',
  'mode',
  'voices',
  'text_original',
  'notes',
  'repeat_of',
] as const;

export interface ReviewUiRow {
  id: string;
  parent_id: number;
  start: number;
  end: number;
  text_original: string;
  text_parent: string;
  text_source: 'filetrans-words' | 'qwen-audio-sync';
  pyannote_speaker: string;
  speaker: string;
  ecapa_cluster: string;
  diarized_speaker: string;
  kind: string;
  flag: string;
  notes: string;
  mode: string;
  voices: string;
  split: boolean;
  repeat_of?: string;
}

export function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}

/** Proposed speaker is the pyannote label; ECAPA cluster stays as reference. */
export function applyPyannoteVoiceGroups<T extends ReviewUiRow>(rows: readonly T[]): T[] {
  return rows.map((row) => {
    const fromSpeaker = /^cluster_\d+$/.test(row.speaker) ? row.speaker : '';
    return {
      ...row,
      ecapa_cluster: row.ecapa_cluster || fromSpeaker,
      speaker: row.pyannote_speaker || row.speaker,
    };
  });
}

export function speakerPalette(rows: readonly Pick<ReviewUiRow, 'speaker'>[]): string[] {
  const set = new Set<string>();
  for (const row of rows) {
    const s = row.speaker.trim();
    if (s) set.add(s);
  }
  const py = [...set].filter((s) => /^SPEAKER_\d+$/.test(s)).sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  const rest = [...set].filter((s) => !/^SPEAKER_\d+$/.test(s)).sort((a, b) => a.localeCompare(b));
  return [...py, ...rest];
}

function cloneRow(row: ReviewUiRow): ReviewUiRow {
  return { ...row };
}

function reletterParent(rows: ReviewUiRow[], parentId: number): ReviewUiRow[] {
  const kids = rows
    .map((r, i) => ({ r, i }))
    .filter(({ r }) => r.parent_id === parentId)
    .sort((a, b) => a.r.start - b.r.start || a.r.end - b.r.end);
  if (kids.length === 1 && !kids[0]!.r.split) {
    const only = kids[0]!.r;
    only.id = String(parentId);
    only.split = false;
    return rows;
  }
  kids.forEach((k, n) => {
    k.r.id = childCsvId(parentId, n);
    k.r.split = true;
    k.r.parent_id = parentId;
  });
  return rows;
}

function textForSpan(
  row: ReviewUiRow,
  start: number,
  end: number,
  last: boolean,
  words: readonly WordStamp[],
): string {
  if (words.length > 0) {
    const piece = joinWordTexts(wordsInSpan(words, start, end, last));
    if (piece) return piece;
  }
  const dur = Math.max(1e-6, row.end - row.start);
  const ratio = (end - start) / dur;
  const src = row.text_original || row.text_parent;
  if (src.length < 2) return src;
  if (last) {
    const leftLen = Math.min(src.length - 1, Math.max(1, Math.round(src.length * (1 - ratio))));
    return src.slice(leftLen);
  }
  const cut = Math.min(src.length - 1, Math.max(1, Math.round(src.length * ((end - row.start) / dur))));
  return src.slice(0, cut);
}

/**
 * Split the row at `time` (absolute timeline seconds) into two children of
 * the same parent, then re-letter 60a/60b/….
 */
export function splitRowAtTime(
  rows: readonly ReviewUiRow[],
  csvId: string,
  time: number,
  wordsByParent: ReadonlyMap<number, readonly WordStamp[]>,
): ReviewUiRow[] {
  const idx = rows.findIndex((r) => r.id === csvId);
  if (idx < 0) throw new RedubError(`No review row ${csvId}.`);
  const row = rows[idx]!;
  const t = round3(time);
  if (t < row.start + MIN_MANUAL_SPLIT_SECONDS || t > row.end - MIN_MANUAL_SPLIT_SECONDS) {
    throw new RedubError(
      `Split time ${t.toFixed(3)} is not inside ${csvId} (${row.start.toFixed(3)}–${row.end.toFixed(3)}).`,
      'Play the line and split while the playhead is inside it.',
    );
  }
  const words = wordsByParent.get(row.parent_id) ?? [];
  const left: ReviewUiRow = {
    ...cloneRow(row),
    start: row.start,
    end: t,
    text_original: textForSpan(row, row.start, t, false, words),
    text_parent: row.text_parent || row.text_original,
    split: true,
  };
  const right: ReviewUiRow = {
    ...cloneRow(row),
    start: t,
    end: row.end,
    text_original: textForSpan(row, t, row.end, true, words),
    text_parent: row.text_parent || row.text_original,
    split: true,
  };
  const next = [...rows.slice(0, idx), left, right, ...rows.slice(idx + 1)];
  return reletterParent(next, row.parent_id);
}

export function reviewUiRowsToCsv(rows: readonly ReviewUiRow[]): string {
  const timed = [...rows].sort((a, b) => a.start - b.start || a.id.localeCompare(b.id));
  return toCsv(
    [...REVIEW_UI_COLUMNS],
    timed.map((r) => [
      r.id,
      r.start.toFixed(3),
      r.end.toFixed(3),
      r.speaker,
      r.kind,
      r.flag ?? '',
      r.kind === 'group' ? (r.mode ?? '') : '',
      r.kind === 'group' ? (r.voices ?? '') : '',
      r.text_original,
      r.notes ?? '',
      r.repeat_of ?? '',
    ]),
  );
}

export function parseReviewUiParentId(csvId: string): number {
  return parseReviewId(csvId).parent;
}
