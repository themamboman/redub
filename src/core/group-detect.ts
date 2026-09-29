/**
 * Flag-only group/chant detection: audio + transcript heuristics + optional LLM.
 * Never sets kind=group. Writes a score and reasons onto the review CSV flag.
 */

import { z } from 'zod';
import { analyzeChoralPcm, emptyChoralFeatures, type ChoralAudioFeatures } from './choral-audio.js';
import type { BinaryConfig } from './binaries.js';
import { readPcmF32Stereo } from './ffmpeg.js';
import { chatJson } from './llm.js';
import { log } from './log.js';
import { parseKind } from './nonverbal.js';
import type { RetryOptions } from './pool.js';
import {
  flagOverlappingRepeatedText,
  isHighEnergy,
  looksLikeChant,
  meanWordConfidence,
  measureSpanEnergyDb,
  normalizeGroupText,
  textsMatchForChant,
  type GroupSpan,
} from './group.js';
import { EXCHANGE_MAX_GAP_SECONDS } from './review-split.js';

export const FLAG_MIN_SCORE = 45;
export const MIN_SPLIT_SUGGEST_SECONDS = 3;
export const EDGE_TRIM_SECONDS = 0.15;
export const LIKELY_GROUP_PREFIX = 'likely-group';
export const AUDIO_MULTIPLICITY_REASONS = ['multi-f0', 'f0-spread', 'stereo-width'] as const;
export const STRONG_MULTIF0 = 0.6;
export type GroupRole = 'crowd' | 'leader';

export interface GroupScoreRow {
  id: number;
  start: number;
  end: number;
  text: string;
  score: number;
  audioPoints: number;
  textPoints: number;
  reasons: string[];
  role?: GroupRole;
  flag: string;
  audio: ChoralAudioFeatures;
  audioFull?: ChoralAudioFeatures;
  audioTrimmed?: ChoralAudioFeatures;
  llmReason?: string;
}

export function formatLikelyGroupFlag(
  score: number,
  reasons: string[],
  role?: GroupRole,
): string {
  const clean = reasons.map((r) => r.replace(/[=\s,]+/g, '-')).filter(Boolean);
  const reasonStr = clean.join(',') || 'none';
  const rolePart = role ? ` role=${role}` : '';
  return `${LIKELY_GROUP_PREFIX} score=${Math.round(score)}${rolePart} reasons=${reasonStr}`;
}

export function parseLikelyGroupFlag(
  flag: string,
): { score: number; reasons: string[]; role?: GroupRole } | undefined {
  const m =
    /^likely-group(?:\s+score=(\d+))?(?:\s+role=(crowd|leader))?(?:\s+reasons=(\S+))?/.exec(
      flag.trim(),
    );
  if (!m) return undefined;
  const score = m[1] ? Number(m[1]) : 0;
  const role = m[2] === 'crowd' || m[2] === 'leader' ? m[2] : undefined;
  const reasons = (m[3] ?? '').split(',').filter(Boolean);
  return { score, reasons, role };
}

/** Drop 150ms at each end so crowd bleed / reverb tails do not score as this line. */
export function trimmedSpan(
  span: { start: number; end: number },
  trimSeconds = EDGE_TRIM_SECONDS,
): { start: number; end: number } | undefined {
  const dur = span.end - span.start;
  const minKeep = 0.08;
  if (dur <= minKeep + 0.02) return undefined;
  const maxTrim = Math.min(trimSeconds, (dur - minKeep) / 2);
  if (maxTrim < 0.02) return undefined;
  return { start: round3(span.start + maxTrim), end: round3(span.end - maxTrim) };
}

function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}

export function hasAudioMultiplicity(reasons: string[]): boolean {
  return reasons.some((r) => (AUDIO_MULTIPLICITY_REASONS as readonly string[]).includes(r));
}

/** Outside an exchange: crowd only from multiplicity or overlapping ASR text. */
export function assignGroupRole(opts: {
  reasons: string[];
  score: number;
  minScore?: number;
}): GroupRole | undefined {
  if (opts.score < (opts.minScore ?? FLAG_MIN_SCORE)) return undefined;
  if (hasAudioMultiplicity(opts.reasons) || opts.reasons.includes('overlapping-text')) {
    return 'crowd';
  }
  return undefined;
}

export function callResponseClusters(segments: GroupSpan[]): GroupSpan[][] {
  const speech = segments
    .filter((s) => parseKind(s.kind) !== 'nonverbal')
    .slice()
    .sort((a, b) => a.start - b.start || a.id - b.id);
  const clusters: GroupSpan[][] = [];
  let i = 0;
  while (i < speech.length) {
    const cluster = [speech[i]!];
    let j = i + 1;
    while (j < speech.length) {
      const prev = cluster[cluster.length - 1]!;
      const next = speech[j]!;
      if (next.start - prev.end <= EXCHANGE_MAX_GAP_SECONDS + 0.001) {
        cluster.push(next);
        j += 1;
      } else break;
    }
    if (cluster.length >= 2 && clusterHasCrowdRefrain(cluster)) clusters.push(cluster);
    i = j;
  }
  return clusters;
}

export function flagCallResponseStructure(segments: GroupSpan[]): Set<number> {
  const out = new Set<number>();
  for (const cluster of callResponseClusters(segments)) {
    for (const s of cluster) out.add(s.id);
  }
  return out;
}

function clusterHasCrowdRefrain(cluster: GroupSpan[]): boolean {
  return exchangeRefrainNorms(cluster).length > 0;
}

export function exchangeRefrainNorms(cluster: GroupSpan[]): string[] {
  const norms = cluster.map((s) => normalizeGroupText(s.text_original)).filter(Boolean);
  const counts = new Map<string, number>();
  for (const n of norms) counts.set(n, (counts.get(n) ?? 0) + 1);
  const repeated = [...counts.entries()]
    .filter(([, c]) => c >= 2)
    .map(([n]) => n)
    .sort((a, b) => a.length - b.length);
  if (repeated.length > 0) return repeated;
  return cluster
    .filter((s) => looksLikeChant(s.text_original))
    .map((s) => normalizeGroupText(s.text_original))
    .filter(Boolean);
}

export function textMatchesExchangeRefrain(text: string, refrains: string[]): boolean {
  const n = normalizeGroupText(text);
  if (!n) return false;
  return refrains.some((r) => n === r || textsMatchForChant(text, r));
}

/**
 * Inside a call-and-response: refrain text is crowd; other rows are leaders
 * unless multiplicity is stronger than the crowd rows in that exchange.
 */
export function assignExchangeRoles(
  cluster: GroupSpan[],
  audioById: Map<number, ChoralAudioFeatures>,
  scoreById: Map<number, number>,
  minScore = FLAG_MIN_SCORE,
): Map<number, GroupRole> {
  const out = new Map<number, GroupRole>();
  const refrains = exchangeRefrainNorms(cluster);
  const crowdSpreads = cluster
    .filter((s) => textMatchesExchangeRefrain(s.text_original, refrains))
    .map((s) => audioById.get(s.id)?.f0SpreadSemitones)
    .filter((n): n is number => typeof n === 'number' && n > 0);
  const crowdMinSpread =
    crowdSpreads.length > 0 ? Math.min(...crowdSpreads) : Number.POSITIVE_INFINITY;
  for (const s of cluster) {
    if ((scoreById.get(s.id) ?? 0) < minScore) continue;
    if (textMatchesExchangeRefrain(s.text_original, refrains)) {
      out.set(s.id, 'crowd');
      continue;
    }
    const audio = audioById.get(s.id);
    const strong =
      audio !== undefined &&
      Number.isFinite(crowdMinSpread) &&
      audio.f0SpreadSemitones > crowdMinSpread &&
      audio.multiF0Ratio > STRONG_MULTIF0;
    out.set(s.id, strong ? 'crowd' : 'leader');
  }
  return out;
}

export function audioScore(features: ChoralAudioFeatures): { points: number; reasons: string[] } {
  const reasons: string[] = [];
  let points = 0;
  const multi = features.multiF0Ratio;
  const spread = features.f0SpreadSemitones;
  if (multi >= 0.7 && spread >= 5.5) {
    points += 18;
    reasons.push('multi-f0');
  } else if (multi >= 0.5 && spread >= 5) {
    points += 10;
    reasons.push('multi-f0');
  }
  if (spread >= 6) {
    points += 10;
    reasons.push('f0-spread');
  } else if (spread >= 5) {
    points += 5;
    reasons.push('f0-spread');
  }
  if (features.stereoDecorrelation >= 0.35) {
    points += 8 * clamp01(features.stereoDecorrelation / 0.6);
    reasons.push('stereo-width');
  }
  if (features.onsetBlur >= 0.8) {
    points += 8 * features.onsetBlur;
    reasons.push('onset-blur');
  }
  if (features.spectralFlatness >= 0.4) {
    points += 6 * clamp01(features.spectralFlatness / 0.55);
    reasons.push('spectral-smear');
  }
  return { points: Math.min(40, points), reasons };
}

export function combineGroupScore(parts: {
  overlapping: boolean;
  chantLike: boolean;
  lowConfidenceLoud: boolean;
  callResponseStructure?: boolean;
  audio: ChoralAudioFeatures;
  llm?: { match: boolean; reason: string };
}): { score: number; reasons: string[]; audioPoints: number; textPoints: number } {
  const reasons: string[] = [];
  let textPoints = 0;
  if (parts.overlapping) {
    textPoints += 35;
    reasons.push('overlapping-text');
  }
  if (parts.chantLike) {
    textPoints += 25;
    reasons.push('chant-like');
  }
  if (parts.callResponseStructure) {
    textPoints += 35;
    reasons.push('call-response-structure');
  }
  if (parts.lowConfidenceLoud) {
    textPoints += 15;
    reasons.push('low-confidence-high-energy');
  }
  if (parts.llm?.match) {
    textPoints += 35;
    const token = `llm-${slug(parts.llm.reason)}`;
    reasons.push(token);
  }
  const audio = audioScore(parts.audio);
  reasons.push(...audio.reasons);
  const audioPoints = Math.round(audio.points);
  const score = Math.min(100, Math.round(textPoints + audio.points));
  return { score, reasons: [...new Set(reasons)], audioPoints, textPoints };
}

function slug(s: string): string {
  const t = s
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')
    .slice(0, 24);
  return t || 'pattern';
}

function clamp01(n: number): number {
  return Math.min(1, Math.max(0, n));
}

function median(values: number[]): number {
  if (values.length === 0) return Number.NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1]! + sorted[mid]!) / 2 : sorted[mid]!;
}

const LlmFlagsSchema = z.object({
  lines: z.array(
    z.object({
      id: z.number().int(),
      group: z.boolean(),
      reason: z.string().default(''),
    }),
  ),
});

export const LLM_GROUP_BATCH = 40;
export const LLM_GROUP_OVERLAP = 5;
export const LLM_GROUP_TIMEOUT_MS = 60_000;

export function overlappingBatches<T>(items: readonly T[], size: number, overlap: number): T[][] {
  if (items.length === 0) return [];
  const step = Math.max(1, size - overlap);
  const out: T[][] = [];
  for (let i = 0; i < items.length; i += step) {
    out.push(items.slice(i, i + size) as T[]);
    if (i + size >= items.length) break;
  }
  return out;
}

export async function llmFlagGroupLines(opts: {
  segments: Array<{ id: number; speaker: string; text_original: string }>;
  endpoint: string;
  model: string;
  temperature: number;
  retry: RetryOptions;
}): Promise<Map<number, { match: boolean; reason: string }>> {
  const out = new Map<number, { match: boolean; reason: string }>();
  const speech = opts.segments.filter((s) => s.text_original.trim());
  if (speech.length === 0) return out;
  const batches = overlappingBatches(speech, LLM_GROUP_BATCH, LLM_GROUP_OVERLAP);
  for (const [bi, batch] of batches.entries()) {
    log.progress(`group-detect LLM batch ${bi + 1}/${batches.length} (${batch.length} lines)`);
    try {
      const raw = await chatJson({
        endpoint: opts.endpoint,
        model: opts.model,
        temperature: opts.temperature,
        retry: opts.retry,
        timeoutMs: LLM_GROUP_TIMEOUT_MS,
        system: [
          'You flag film transcript lines that are GROUP speech, not ordinary dialogue.',
          'GROUP means: an oath or slogan, a chant, a "we/our" declaration spoken as a body, or call-and-response (leader phrase plus crowd repeat).',
          'In call-and-response, flag BOTH the leader clause (e.g. 替天行道者 / 我魔教教规) AND the crowd refrain (e.g. 杀杀). Do not flag only the refrain.',
          'Do NOT flag a single character talking, even if they say 我哋/我们/we, unless the line is clearly an oath, slogan, or chant.',
          'Return ONLY JSON {"lines":[{"id":0,"group":true,"reason":"oath"}]}.',
          'reason is a short token: oath, slogan, chant, we-declaration, call-and-response, or empty when group=false.',
          'Include every id from the user list.',
        ].join(' '),
        user: JSON.stringify({
          lines: batch.map((s) => ({
            id: s.id,
            speaker: s.speaker,
            text: s.text_original,
          })),
        }),
      });
      const parsed = LlmFlagsSchema.safeParse(raw);
      if (!parsed.success) {
        log.warn('group-detect LLM returned unexpected JSON; ignoring this batch', { batch: bi + 1 });
        continue;
      }
      for (const line of parsed.data.lines) {
        const prev = out.get(line.id);
        if (prev?.match && !line.group) continue;
        out.set(line.id, { match: line.group, reason: line.reason.trim() || prev?.reason || '' });
      }
    } catch (err) {
      log.warn('group-detect LLM batch failed; scoring continues without it', {
        batch: bi + 1,
        error: (err as Error).message,
      });
    }
  }
  log.progressDone();
  return out;
}

export async function measureChoralFeatures(
  dialoguePath: string,
  span: { start: number; end: number },
  cfg?: BinaryConfig,
): Promise<ChoralAudioFeatures> {
  try {
    const pcm = await readPcmF32Stereo(dialoguePath, {
      start: span.start,
      duration: Math.max(0.08, span.end - span.start),
      cfg,
    });
    return analyzeChoralPcm(pcm.samples, pcm.channels, pcm.sampleRate);
  } catch (err) {
    log.warn('choral audio extract failed', { error: (err as Error).message, start: span.start });
    return emptyChoralFeatures();
  }
}

export async function scoreLikelyGroup(opts: {
  segments: GroupSpan[];
  words: Array<{ start: number; end: number; confidence?: number }>;
  dialoguePath?: string;
  cfg?: BinaryConfig;
  lowConfidence?: number;
  minScore?: number;
  llm?: Map<number, { match: boolean; reason: string }>;
}): Promise<GroupScoreRow[]> {
  const overlapping = new Set(flagOverlappingRepeatedText(opts.segments).map((f) => f.id));
  const clusters = callResponseClusters(opts.segments);
  const callResponse = new Set(clusters.flatMap((c) => c.map((s) => s.id)));
  const minScore = opts.minScore ?? FLAG_MIN_SCORE;
  const speech = opts.segments.filter((s) => parseKind(s.kind) !== 'nonverbal');
  const energies = new Map<number, number>();
  const audioFull = new Map<number, ChoralAudioFeatures>();
  const audioTrimmed = new Map<number, ChoralAudioFeatures>();
  if (opts.dialoguePath) {
    for (const s of speech) {
      const db = await measureSpanEnergyDb(opts.dialoguePath, s, opts.cfg);
      if (db !== undefined) energies.set(s.id, db);
      const full = await measureChoralFeatures(opts.dialoguePath, s, opts.cfg);
      audioFull.set(s.id, full);
      const inner = trimmedSpan(s);
      if (inner) {
        audioTrimmed.set(s.id, await measureChoralFeatures(opts.dialoguePath, inner, opts.cfg));
      }
    }
  }
  const medianDb = median([...energies.values()]);
  const low = opts.lowConfidence ?? 0.75;
  const rows: GroupScoreRow[] = [];

  for (const s of opts.segments) {
    if (parseKind(s.kind) === 'nonverbal') {
      rows.push({
        id: s.id,
        start: s.start,
        end: s.end,
        text: s.text_original,
        score: 0,
        audioPoints: 0,
        textPoints: 0,
        reasons: [],
        flag: '',
        audio: emptyChoralFeatures(),
      });
      continue;
    }
    const conf = meanWordConfidence(opts.words, s.start, s.end);
    const speaker = s.diarized_speaker || s.speaker;
    const unsure = speaker === 'UNKNOWN' || speaker === '' || (conf !== undefined && conf < low);
    const energy = energies.get(s.id);
    const loud = energy !== undefined && isHighEnergy(energy, medianDb);
    const llm = opts.llm?.get(s.id);
    const full = audioFull.get(s.id);
    const trimmed = audioTrimmed.get(s.id);
    const used = trimmed ?? full ?? emptyChoralFeatures();
    const combined = combineGroupScore({
      overlapping: overlapping.has(s.id),
      chantLike: looksLikeChant(s.text_original),
      callResponseStructure: callResponse.has(s.id),
      lowConfidenceLoud: unsure && loud,
      audio: used,
      llm,
    });
    const inExchange = callResponse.has(s.id);
    const role = inExchange
      ? undefined
      : assignGroupRole({
          reasons: combined.reasons,
          score: combined.score,
          minScore,
        });
    const flag =
      combined.score >= minScore
        ? formatLikelyGroupFlag(combined.score, combined.reasons, role)
        : '';
    rows.push({
      id: s.id,
      start: s.start,
      end: s.end,
      text: s.text_original,
      score: combined.score,
      audioPoints: combined.audioPoints,
      textPoints: combined.textPoints,
      reasons: combined.reasons,
      role,
      flag,
      audio: used,
      audioFull: full,
      audioTrimmed: trimmed,
      llmReason: llm?.match ? llm.reason : undefined,
    });
  }
  const byId = new Map(rows.map((r) => [r.id, r]));
  const audioById = new Map(rows.map((r) => [r.id, r.audio]));
  const scoreById = new Map(rows.map((r) => [r.id, r.score]));
  for (const cluster of clusters) {
    const roles = assignExchangeRoles(cluster, audioById, scoreById, minScore);
    for (const [id, role] of roles) {
      const row = byId.get(id);
      if (!row || row.score < minScore) continue;
      row.role = role;
      row.flag = formatLikelyGroupFlag(row.score, row.reasons, role);
    }
  }
  return rows;
}

/** Back-compat wrapper used by transcribe: flag strings only. */
export async function detectLikelyGroup(opts: {
  segments: GroupSpan[];
  words: Array<{ start: number; end: number; confidence?: number }>;
  dialoguePath?: string;
  cfg?: BinaryConfig;
  lowConfidence?: number;
  llm?: Map<number, { match: boolean; reason: string }>;
  minScore?: number;
}): Promise<Array<{ id: number; flag: string }>> {
  const rows = await scoreLikelyGroup(opts);
  return rows.filter((r) => r.flag).map((r) => ({ id: r.id, flag: r.flag }));
}
