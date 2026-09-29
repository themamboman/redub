/**
 * Review-CSV child splits (8a, 8b, 8c) and call-and-response suggestions.
 *
 * Child labels exist only in the CSV. import-review replaces the parent
 * segment with integer-id children, first child reusing the parent id.
 */

import { csvField } from './csv.js';
import { RedubError } from './log.js';
import { normalizeGroupText, textsMatchForChant, looksLikeChant } from './group.js';
import type { Segment } from '../schema/segments.js';

export const GROUP_SYNTH_MALE_VOICES = ['Ethan', 'Kai', 'Moon'] as const;
export const MIN_SPLIT_PAUSE_SECONDS = 0.1;

export interface ReviewId {
  raw: string;
  parent: number;
  suffix?: string;
}

export interface WordTiming {
  start: number;
  end: number;
  text: string;
}

export interface ChildWindow {
  csvId: string;
  start: number;
  end: number;
  text_original: string;
}

export interface SuggestedChild {
  csvId: string;
  start: number;
  end: number;
  speaker: string;
  kind: 'speech' | 'group';
  flag: string;
  mode: string;
  voices: string;
  text_original: string;
  notes: string;
  repeatOfCsvId?: string;
}

export function parseReviewId(raw: string): ReviewId {
  const t = (raw ?? '').trim();
  const child = /^(\d+)([a-z])$/i.exec(t);
  if (child) {
    return { raw: t, parent: Number(child[1]), suffix: child[2]!.toLowerCase() };
  }
  const n = Number(t);
  if (!Number.isInteger(n) || n < 0) {
    throw new RedubError(
      `Review CSV id ${JSON.stringify(raw)} is not a segment id or a child label like 8a.`,
    );
  }
  return { raw: t, parent: n };
}

export function childCsvId(parentId: number, index: number): string {
  if (index < 0 || index > 25) {
    throw new RedubError(`Too many child splits of segment ${parentId}.`);
  }
  return `${parentId}${String.fromCharCode(97 + index)}`;
}

/**
 * Children must sit inside the parent, last at least 2, and not overlap.
 * Touching at a boundary (end == next.start) is allowed.
 */
export function validateChildWindows(
  parent: { id: number; start: number; end: number },
  children: Array<{ csvId: string; start: number; end: number }>,
): void {
  if (children.length < 2) {
    throw new RedubError(
      `Split of segment ${parent.id} needs at least two child rows (8a, 8b, …).`,
    );
  }
  const sorted = [...children].sort((a, b) => a.start - b.start || a.end - b.end);
  for (const c of sorted) {
    if (!(c.end > c.start)) {
      throw new RedubError(`Child ${c.csvId}: end must be greater than start.`);
    }
    if (c.start < parent.start - 0.001 || c.end > parent.end + 0.001) {
      throw new RedubError(
        `Child ${c.csvId} (${c.start.toFixed(3)}–${c.end.toFixed(3)}) is outside parent ${parent.id} (${parent.start.toFixed(3)}–${parent.end.toFixed(3)}).`,
      );
    }
  }
  for (let i = 1; i < sorted.length; i++) {
    const prev = sorted[i - 1]!;
    const cur = sorted[i]!;
    if (cur.start < prev.end - 0.001) {
      throw new RedubError(
        `Child ${cur.csvId} overlaps ${prev.csvId} (${prev.end.toFixed(3)} vs ${cur.start.toFixed(3)}).`,
      );
    }
  }
}

/** First child reuses the parent id; the rest take the next unused integers. */
export function assignChildIds(parentId: number, childCount: number, existingIds: number[]): number[] {
  const used = new Set(existingIds);
  used.delete(parentId);
  const ids = [parentId];
  let n = (existingIds.length ? Math.max(...existingIds) : parentId) + 1;
  while (ids.length < childCount) {
    if (!used.has(n) && n !== parentId) {
      ids.push(n);
      used.add(n);
    }
    n++;
  }
  return ids;
}

export function chunkWordsByPause(words: WordTiming[], minPause = MIN_SPLIT_PAUSE_SECONDS): WordTiming[][] {
  const sorted = [...words].filter((w) => w.end > w.start).sort((a, b) => a.start - b.start);
  if (sorted.length === 0) return [];
  const chunks: WordTiming[][] = [];
  let current: WordTiming[] = [sorted[0]!];
  for (let i = 1; i < sorted.length; i++) {
    const prev = current[current.length - 1]!;
    const w = sorted[i]!;
    if (w.start - prev.end >= minPause) {
      chunks.push(current);
      current = [w];
    } else {
      current.push(w);
    }
  }
  chunks.push(current);
  return chunks;
}

function joinWords(words: WordTiming[]): string {
  return words.map((w) => w.text).join('').replace(/\s+/g, '');
}

function spanOf(words: WordTiming[]): { start: number; end: number } {
  return { start: words[0]!.start, end: words[words.length - 1]!.end };
}

/** Prefer a chant-like ending (杀杀) over a longer stem+chant (者杀杀). */
export function repeatedEnding(texts: string[]): string | undefined {
  const norms = texts.map(normalizeGroupText).filter(Boolean);
  let bestChant = '';
  let bestOther = '';
  for (let len = 2; len <= 8; len++) {
    const counts = new Map<string, number>();
    for (const n of norms) {
      if (n.length < len + 1) continue;
      const suf = n.slice(-len);
      counts.set(suf, (counts.get(suf) ?? 0) + 1);
    }
    for (const [suf, c] of counts) {
      if (c < 2) continue;
      if (looksLikeChant(suf)) {
        if (suf.length >= bestChant.length) bestChant = suf;
      } else if (suf.length >= bestOther.length) {
        bestOther = suf;
      }
    }
  }
  return bestChant || bestOther || undefined;
}

function splitWordsAtSuffix(words: WordTiming[], suffixNorm: string): { leader: WordTiming[]; group: WordTiming[] } | undefined {
  if (words.length < 2) return undefined;
  for (let i = words.length - 1; i >= 1; i--) {
    const group = words.slice(i);
    if (normalizeGroupText(joinWords(group)) === suffixNorm) {
      return { leader: words.slice(0, i), group };
    }
  }
  return undefined;
}

/**
 * Pause-split, then peel a repeated chant suffix (leader then group) off chunks
 * that share it. Consecutive matching full chunks become group repeats.
 */
export function suggestSplitChildren(
  parent: { id: number; start: number; end: number; speaker: string; text_original: string },
  words: WordTiming[],
  opts: { minPause?: number; groupVoices?: string } = {},
): SuggestedChild[] {
  const inRange = words.filter((w) => w.end > parent.start && w.start < parent.end);
  const chunks = chunkWordsByPause(inRange, opts.minPause ?? MIN_SPLIT_PAUSE_SECONDS);
  if (chunks.length < 2 && !repeatedEnding(chunks.map(joinWords))) {
    throw new RedubError(
      `No pause or repeated phrase to split segment ${parent.id}. Check asr/words.json timings.`,
    );
  }

  const suffix = repeatedEnding(chunks.map(joinWords));
  const pieces: WordTiming[][] = [];
  for (const chunk of chunks) {
    const split = suffix ? splitWordsAtSuffix(chunk, suffix) : undefined;
    if (split && split.leader.length && split.group.length) {
      pieces.push(split.leader, split.group);
    } else {
      pieces.push(chunk);
    }
  }

  if (pieces.length < 2) {
    throw new RedubError(`Segment ${parent.id} did not yield two child windows.`);
  }

  const voices = opts.groupVoices ?? GROUP_SYNTH_MALE_VOICES.join(',');
  const out: SuggestedChild[] = [];
  for (let i = 0; i < pieces.length; i++) {
    const wordsPiece = pieces[i]!;
    const { start, end } = spanOf(wordsPiece);
    const text = joinWords(wordsPiece);
    const prev = out[out.length - 1];
    const repeatsLeader =
      Boolean(prev) &&
      prev!.kind === 'speech' &&
      textsMatchForChant(prev!.text_original, text);
    const isGroup = repeatsLeader || (Boolean(suffix) && normalizeGroupText(text) === suffix);
    const csvId = childCsvId(parent.id, i);
    const earlierGroup = isGroup
      ? out.find((s) => s.kind === 'group' && textsMatchForChant(s.text_original, text))
      : undefined;
    out.push({
      csvId,
      start: round3(Math.max(parent.start, start)),
      end: round3(Math.min(parent.end, end)),
      speaker: parent.speaker,
      kind: isGroup ? 'group' : 'speech',
      flag: isGroup ? 'likely-group role=crowd' : 'likely-group role=leader',
      mode: isGroup ? 'group-synth' : '',
      voices: isGroup ? voices : '',
      text_original: text,
      notes: '',
      repeatOfCsvId: repeatsLeader ? prev!.csvId : earlierGroup?.csvId,
    });
  }
  return out;
}

export function formatSuggestedCsvRows(
  children: SuggestedChild[],
  columns: readonly string[],
): string[] {
  return children.map((c) => {
    const rec: Record<string, string> = {
      id: c.csvId,
      start: c.start.toFixed(3),
      end: c.end.toFixed(3),
      speaker: c.speaker,
      kind: c.kind,
      flag: c.flag,
      mode: c.mode,
      voices: c.voices,
      text_original: c.text_original,
      notes: c.notes,
      repeat_of: c.repeatOfCsvId ?? '',
    };
    return columns.map((col) => csvField(rec[col] ?? '')).join(',');
  });
}

export interface ReviewDraft {
  csvId: string;
  start: number;
  end: number;
  speaker: string;
  text_original: string;
  notes: string;
  kind: 'speech' | 'nonverbal' | 'group';
  flag: string;
  mode: string;
  voices: string;
  repeatOfRaw: string;
}

export interface AssembledReview {
  segments: Segment[];
  splitParents: number[];
  idMap: Map<string, number>;
}

/**
 * Merge standalone rows with 8a/8b children. Children replace the parent,
 * inherit diarized_speaker, and get integer ids (first child keeps parent id).
 */
export function assembleReviewedSegments(current: Segment[], drafts: ReviewDraft[]): AssembledReview {
  const currentById = new Map(current.map((s) => [s.id, s]));
  const children = new Map<number, ReviewDraft[]>();
  const standalone: ReviewDraft[] = [];

  for (const draft of drafts) {
    const parsed = parseReviewId(draft.csvId);
    if (parsed.suffix) {
      const list = children.get(parsed.parent) ?? [];
      list.push(draft);
      children.set(parsed.parent, list);
    } else {
      standalone.push(draft);
    }
  }

  for (const [parentId, list] of children) {
    const parent = currentById.get(parentId);
    if (!parent) {
      throw new RedubError(`Review CSV has child rows of unknown segment ${parentId}.`);
    }
    if (standalone.some((d) => parseReviewId(d.csvId).parent === parentId && !parseReviewId(d.csvId).suffix)) {
      throw new RedubError(
        `Segment ${parentId} has both a parent row and child rows (8a, 8b, …). Keep only the children.`,
      );
    }
    validateChildWindows(
      parent,
      list.map((d) => ({ csvId: d.csvId, start: d.start, end: d.end })),
    );
  }

  const replaced = new Set(children.keys());
  const standaloneIds = new Set(standalone.map((d) => parseReviewId(d.csvId).parent));
  for (const seg of current) {
    if (!standaloneIds.has(seg.id) && !replaced.has(seg.id)) {
      throw new RedubError(
        `Review CSV is missing segment id ${seg.id}.`,
        'Do not delete rows. Split with 8a/8b children, or leave text empty to drop a line.',
      );
    }
  }

  const existingIds = current.map((s) => s.id);
  const idMap = new Map<string, number>();
  const draftByNewId = new Map<number, ReviewDraft>();
  const built = new Map<number, Segment[]>();

  for (const [parentId, list] of children) {
    const parent = currentById.get(parentId)!;
    const sorted = [...list].sort((a, b) => a.start - b.start || a.end - b.end);
    const ids = assignChildIds(parentId, sorted.length, existingIds);
    existingIds.push(...ids.filter((id) => id !== parentId));
    const segs: Segment[] = [];
    sorted.forEach((draft, i) => {
      const id = ids[i]!;
      idMap.set(draft.csvId.toLowerCase(), id);
      idMap.set(String(id), id);
      draftByNewId.set(id, draft);
      segs.push(segmentFromDraft(draft, id, parent.diarized_speaker || parent.speaker, parent));
    });
    built.set(parentId, segs);
  }

  for (const draft of standalone) {
    const parsed = parseReviewId(draft.csvId);
    idMap.set(draft.csvId.toLowerCase(), parsed.parent);
    idMap.set(String(parsed.parent), parsed.parent);
    const prev = currentById.get(parsed.parent);
    if (!prev) {
      throw new RedubError(`Review CSV has unknown segment id ${draft.csvId}.`);
    }
    draftByNewId.set(parsed.parent, draft);
    built.set(parsed.parent, [
      segmentFromDraft(draft, parsed.parent, prev.diarized_speaker || prev.speaker, prev),
    ]);
  }

  const segments: Segment[] = [];
  for (const seg of current) {
    const replacement = built.get(seg.id);
    if (!replacement) continue;
    segments.push(...replacement);
  }

  const resolved = segments.map((s) => {
    const raw = (draftByNewId.get(s.id)?.repeatOfRaw ?? '').trim();
    if (!raw) return s;
    const mapped = idMap.get(raw.toLowerCase());
    if (mapped === undefined) {
      throw new RedubError(`repeat_of=${JSON.stringify(raw)} on id ${s.id} does not match a row.`);
    }
    return { ...s, repeat_of: mapped };
  });

  const timed = resolved.sort((a, b) => a.start - b.start || a.id - b.id);
  return { segments: fillRepeatOfInExchanges(timed), splitParents: [...replaced], idMap };
}

/** Consecutive speech/group rows closer than this are one call-and-response exchange. */
export const EXCHANGE_MAX_GAP_SECONDS = 0.4;

function isExchangeSeed(seg: Segment): boolean {
  if (seg.kind === 'group') return true;
  if (seg.repeat_of !== undefined) return true;
  return (seg.flag ?? '').includes('call-response');
}

/**
 * Cluster split children / call-and-response rows that sit in one time window
 * so translate can send them as a single utterance.
 */
export function clusterCallResponseExchanges(segments: Segment[]): Segment[][] {
  const sorted = [...segments].sort((a, b) => a.start - b.start || a.id - b.id);
  const used = new Set<number>();
  const exchanges: Segment[][] = [];

  for (let i = 0; i < sorted.length; i++) {
    const seed = sorted[i]!;
    if (used.has(seed.id) || seed.kind === 'nonverbal' || !isExchangeSeed(seed)) continue;
    let lo = i;
    let hi = i;
    while (lo > 0) {
      const prev = sorted[lo - 1]!;
      const cur = sorted[lo]!;
      if (prev.kind === 'nonverbal') break;
      if (cur.start - prev.end > EXCHANGE_MAX_GAP_SECONDS + 0.001) break;
      lo--;
    }
    while (hi < sorted.length - 1) {
      const cur = sorted[hi]!;
      const next = sorted[hi + 1]!;
      if (next.kind === 'nonverbal') break;
      if (next.start - cur.end > EXCHANGE_MAX_GAP_SECONDS + 0.001) break;
      hi++;
    }
    const cluster = sorted.slice(lo, hi + 1).filter((s) => s.kind !== 'nonverbal');
    if (cluster.length < 2) continue;
    for (const s of cluster) used.add(s.id);
    exchanges.push(cluster);
  }
  return exchanges;
}

/**
 * Group rows reuse an earlier matching group (or the immediately preceding
 * leader) in the same exchange.
 */
export function fillRepeatOfInExchanges(segments: Segment[]): Segment[] {
  const byId = new Map(segments.map((s) => [s.id, { ...s }]));
  const timed = [...segments].sort((a, b) => a.start - b.start || a.id - b.id);
  for (const ex of clusterCallResponseExchanges(timed)) {
    for (let i = 0; i < ex.length; i++) {
      const cur = byId.get(ex[i]!.id)!;
      if (cur.kind !== 'group' || cur.repeat_of !== undefined) continue;
      const earlierGroup = ex.slice(0, i).find(
        (s) => s.kind === 'group' && textsMatchForChant(s.text_original, cur.text_original),
      );
      if (earlierGroup) {
        byId.set(cur.id, { ...cur, repeat_of: earlierGroup.id });
        continue;
      }
      const prev = i > 0 ? byId.get(ex[i - 1]!.id) : undefined;
      if (prev?.kind === 'speech' && textsMatchForChant(prev.text_original, cur.text_original)) {
        byId.set(cur.id, { ...cur, repeat_of: prev.id });
      }
    }
  }
  return timed.map((s) => byId.get(s.id)!);
}

function segmentFromDraft(
  draft: ReviewDraft,
  id: number,
  diarized: string,
  prev: Segment,
): Segment {
  return {
    id,
    start: draft.start,
    end: draft.end,
    speaker: draft.speaker || prev.speaker,
    diarized_speaker: diarized,
    text_original: draft.text_original,
    notes: draft.notes,
    kind: draft.kind,
    flag: draft.flag,
    mode: draft.kind === 'group' ? draft.mode : '',
    voices: draft.kind === 'group' ? draft.voices : '',
  };
}

export function distributeWords(
  parentWords: WordTiming[],
  children: Array<{ id: number; start: number; end: number }>,
): Array<{ id: number; words: WordTiming[] }> {
  return children.map((c) => ({
    id: c.id,
    words: parentWords.filter((w) => w.start >= c.start - 0.001 && w.start < c.end - 0.001),
  }));
}

export interface WordsEntry {
  id: number;
  words: WordTiming[];
}

/** Re-key words.json onto child ids after a parent is split. */
export function redistributeWordsFile(
  existing: WordsEntry[],
  previous: Array<{ id: number; start: number; end: number }>,
  next: Array<{ id: number; start: number; end: number }>,
  splitParents: number[],
): WordsEntry[] {
  const prevById = new Map(previous.map((s) => [s.id, s]));
  const kept = new Map<number, WordTiming[]>();
  for (const entry of existing) kept.set(entry.id, entry.words);
  const allWords = existing.flatMap((e) => e.words);

  for (const parentId of splitParents) {
    const parent = prevById.get(parentId);
    if (!parent) continue;
    const children = next
      .filter((s) => s.start >= parent.start - 0.001 && s.end <= parent.end + 0.001)
      .sort((a, b) => a.start - b.start || a.id - b.id);
    const pool =
      (kept.get(parentId) ?? []).length > 0
        ? kept.get(parentId)!
        : allWords.filter((w) => w.start >= parent.start - 0.001 && w.start < parent.end + 0.001);
    kept.delete(parentId);
    for (const { id, words } of distributeWords(pool, children)) {
      kept.set(id, words);
    }
  }

  const nextIds = new Set(next.map((s) => s.id));
  return [...kept.entries()]
    .filter(([id]) => nextIds.has(id))
    .sort((a, b) => a[0] - b[0])
    .map(([id, words]) => ({ id, words }));
}

function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}
