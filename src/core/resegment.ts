/** Split ASR segments at pyannote speaker-change points. */

import { childCsvId } from './review-split.js';

export const MIN_PORTION_SECONDS = 0.7;

export interface PyannoteTurn {
  start: number;
  end: number;
  speaker: string;
}

export interface WordStamp {
  start: number;
  end: number;
  text: string;
}

export interface SplitPortion {
  start: number;
  end: number;
  speaker: string;
}

export function clipTurnsToSpan(
  span: { start: number; end: number },
  turns: readonly PyannoteTurn[],
): SplitPortion[] {
  const out: SplitPortion[] = [];
  for (const t of turns) {
    const start = Math.max(span.start, t.start);
    const end = Math.min(span.end, t.end);
    if (end - start > 1e-3) out.push({ start, end, speaker: t.speaker });
  }
  return out.sort((a, b) => a.start - b.start || a.end - b.end);
}

function mergeAdjacent(portions: SplitPortion[]): SplitPortion[] {
  if (portions.length === 0) return [];
  const out: SplitPortion[] = [{ ...portions[0]! }];
  for (let i = 1; i < portions.length; i++) {
    const prev = out[out.length - 1]!;
    const cur = portions[i]!;
    if (cur.speaker === prev.speaker && cur.start <= prev.end + 0.05) {
      prev.end = Math.max(prev.end, cur.end);
    } else {
      out.push({ ...cur });
    }
  }
  return out;
}

function mergeShortPortions(portions: SplitPortion[], minSeconds: number): SplitPortion[] {
  if (portions.length <= 1) return portions.map((p) => ({ ...p }));
  const out = portions.map((p) => ({ ...p }));
  let changed = true;
  while (changed) {
    changed = false;
    const i = out.findIndex((p) => p.end - p.start < minSeconds);
    if (i < 0) break;
    if (out.length === 1) break;
    if (i === 0) {
      out[1]!.start = out[0]!.start;
      out.splice(0, 1);
    } else {
      out[i - 1]!.end = out[i]!.end;
      if (i + 1 < out.length && out[i - 1]!.speaker === out[i + 1]!.speaker) {
        out[i - 1]!.end = out[i + 1]!.end;
        out.splice(i, 2);
      } else {
        out.splice(i, 1);
      }
    }
    changed = true;
  }
  return mergeAdjacent(out);
}

function coverSpan(span: { start: number; end: number }, portions: SplitPortion[]): SplitPortion[] {
  if (portions.length === 0) return [];
  const out = portions.map((p) => ({ ...p }));
  out[0]!.start = span.start;
  out[out.length - 1]!.end = span.end;
  for (let i = 1; i < out.length; i++) {
    const mid = (out[i - 1]!.end + out[i]!.start) / 2;
    out[i - 1]!.end = mid;
    out[i]!.start = mid;
  }
  return out;
}

/** Parent ids that pyannote would split at this minimum portion. */
export function splitParentIds(
  segments: ReadonlyArray<{ id: number; start: number; end: number; text_original: string }>,
  turns: readonly PyannoteTurn[],
  wordsById: ReadonlyMap<number, readonly WordStamp[]>,
  minPortion: number,
): number[] {
  return segments
    .filter((s) => childrenForSegment(s, turns, wordsById.get(s.id) ?? [], minPortion).length >= 2)
    .map((s) => s.id);
}

/** Portions to emit as children, or [] when the parent should stay whole. */
export function splitPortions(
  span: { start: number; end: number },
  turns: readonly PyannoteTurn[],
  minPortion = MIN_PORTION_SECONDS,
): SplitPortion[] {
  const covered = coverSpan(span, mergeShortPortions(mergeAdjacent(clipTurnsToSpan(span, turns)), minPortion));
  const speakers = new Set(covered.map((p) => p.speaker));
  if (covered.length < 2 || speakers.size < 2) return [];
  if (!covered.every((p) => p.end - p.start >= minPortion - 1e-6)) return [];
  return covered;
}

export function joinWordTexts(words: readonly WordStamp[]): string {
  return words.map((w) => w.text).join('');
}

export function wordsInSpan(words: readonly WordStamp[], start: number, end: number, last: boolean): WordStamp[] {
  return words.filter((w) => {
    const mid = (w.start + w.end) / 2;
    if (last) return mid >= start && mid <= end + 1e-6;
    return mid >= start && mid < end;
  });
}

export function majorityTurnSpeaker(
  span: { start: number; end: number },
  turns: readonly PyannoteTurn[],
): string {
  const clipped = clipTurnsToSpan(span, turns);
  if (clipped.length > 0) {
    let best = clipped[0]!;
    for (const p of clipped) {
      if (p.end - p.start > best.end - best.start) best = p;
    }
    return best.speaker;
  }
  if (turns.length === 0) return '';
  const mid = (span.start + span.end) / 2;
  let nearest = turns[0]!;
  let bestDist = Infinity;
  for (const t of turns) {
    const dist = mid < t.start ? t.start - mid : mid > t.end ? mid - t.end : 0;
    if (dist < bestDist) {
      bestDist = dist;
      nearest = t;
    }
  }
  return nearest.speaker;
}

export interface ResegmentChild {
  id: string;
  parent_id: number;
  start: number;
  end: number;
  text_original: string;
  pyannote_speaker: string;
}

export function childrenForSegment(
  parent: { id: number; start: number; end: number; text_original: string },
  turns: readonly PyannoteTurn[],
  words: readonly WordStamp[],
  minPortion = MIN_PORTION_SECONDS,
): ResegmentChild[] {
  const portions = splitPortions(parent, turns, minPortion);
  if (portions.length < 2) return [];
  return portions.map((p, i) => {
    const last = i === portions.length - 1;
    const piece = wordsInSpan(words, p.start, p.end, last);
    return {
      id: childCsvId(parent.id, i),
      parent_id: parent.id,
      start: Math.round(p.start * 1000) / 1000,
      end: Math.round(p.end * 1000) / 1000,
      text_original: joinWordTexts(piece) || parent.text_original,
      pyannote_speaker: p.speaker,
    };
  });
}
