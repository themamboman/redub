/**
 * Unattended kind=group decisions from detect-group output.
 *
 * Detection alone never sets kind. This applies it only where the evidence is
 * strong: a role=crowd row whose score clears a high bar AND that carries audio
 * evidence of several simultaneous voices. Text cues alone (repetition plus
 * call-and-response) reach 60 on ordinary single-speaker lines, so the audio
 * requirement is what separates a real chant from a stammer. Inside a qualifying
 * row, split-suggest children become group-synth only when they score high
 * themselves; the rest stay speech on the original speaker.
 *
 * Calibrated on one chant (the Zu cult vow, seen in both zu3 and zufilm). Treat
 * the thresholds as provisional until a second independent chant exists.
 */

import { parseLikelyGroupFlag, type GroupScoreRow } from './group-detect.js';

export interface GroupAutoThresholds {
  minParentScore: number;
  minAudioPoints: number;
  minChildScore: number;
}

export const DEFAULT_GROUP_AUTO: GroupAutoThresholds = {
  minParentScore: 75,
  minAudioPoints: 20,
  minChildScore: 90,
};

export type CsvRow = Record<string, string>;

export interface AutoGroupDecision {
  parentId: number;
  score: number;
  audioPoints: number;
  /** Replacement review rows: split children, or the parent itself when it had no split. */
  rows: CsvRow[];
  split: boolean;
}

export function qualifiesForAutoGroup(
  row: Pick<GroupScoreRow, 'score' | 'audioPoints' | 'flag' | 'role'>,
  t: GroupAutoThresholds = DEFAULT_GROUP_AUTO,
): boolean {
  const role = row.role ?? parseLikelyGroupFlag(row.flag ?? '')?.role;
  return role === 'crowd' && row.score >= t.minParentScore && row.audioPoints >= t.minAudioPoints;
}

/** Group-synth for crowd children that score high on their own; speech otherwise. */
export function decideAutoChildren(
  children: CsvRow[],
  t: GroupAutoThresholds = DEFAULT_GROUP_AUTO,
): CsvRow[] {
  const decided = children.map((child): CsvRow => {
    const parsed = parseLikelyGroupFlag(child.flag ?? '');
    const crowd = parsed?.role === 'crowd' && parsed.score >= t.minChildScore;
    return crowd
      ? { ...child, kind: 'group', mode: 'group-synth' }
      : { ...child, kind: 'speech', mode: '', voices: '' };
  });
  // Repeats of a refrain must sound like the same crowd.
  const voices = decided.find((c) => c.kind === 'group' && (c.voices ?? '').trim())?.voices ?? '';
  return decided.map((c) =>
    c.kind === 'group' && !(c.voices ?? '').trim() ? { ...c, voices } : c,
  );
}

/**
 * Replace qualifying parent rows in the review CSV with their decided children.
 * A qualifying parent without split-suggest rows (shorter than the split
 * minimum) becomes a single group-synth row.
 */
export function mergeAutoGroupRows(
  reviewRows: CsvRow[],
  splitRows: CsvRow[],
  scores: GroupScoreRow[],
  t: GroupAutoThresholds = DEFAULT_GROUP_AUTO,
): { rows: CsvRow[]; decisions: AutoGroupDecision[] } {
  const qualifying = new Map(
    scores.filter((s) => qualifiesForAutoGroup(s, t)).map((s) => [s.id, s]),
  );
  const childrenByParent = new Map<number, CsvRow[]>();
  for (const row of splitRows) {
    const parentId = Number(row.parent_id);
    if (!qualifying.has(parentId)) continue;
    const { parent_id: _drop, ...rest } = row;
    const list = childrenByParent.get(parentId) ?? [];
    list.push(rest);
    childrenByParent.set(parentId, list);
  }

  const out: CsvRow[] = [];
  const decisions: AutoGroupDecision[] = [];
  for (const row of reviewRows) {
    const id = String(row.id ?? '').trim();
    const score = /^\d+$/.test(id) ? qualifying.get(Number(id)) : undefined;
    // After a split is imported the first child keeps the parent id, so only a
    // row that still spans the scored segment is the original parent.
    if (!score || !sameSpan(row, score)) {
      out.push(row);
      continue;
    }
    const children = childrenByParent.get(score.id);
    const replacement = children?.length
      ? decideAutoChildren(children, t).map((c) => ({ ...row, ...c }))
      : [{ ...row, kind: 'group', mode: 'group-synth' }];
    out.push(...replacement);
    decisions.push({
      parentId: score.id,
      score: score.score,
      audioPoints: score.audioPoints,
      rows: replacement,
      split: Boolean(children?.length),
    });
  }
  return { rows: out, decisions };
}

function sameSpan(row: CsvRow, score: Pick<GroupScoreRow, 'start' | 'end'>): boolean {
  return (
    Math.abs(Number(row.start) - score.start) < 0.01 && Math.abs(Number(row.end) - score.end) < 0.01
  );
}
