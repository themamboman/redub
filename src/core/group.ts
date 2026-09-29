/**
 * Group / chant segments: several people speaking the same line at once.
 *
 * Detection only writes a review-CSV flag. Kind stays speech until a human
 * sets kind=group. Default mix handling is dialogue-stem pass-through, same as
 * nonverbal. mode=group-synth synthesizes the English line on 3–5 voices.
 */

import type { BinaryConfig } from './binaries.js';
import { meanVolumeDb } from './ffmpeg.js';
import { parseKind } from './nonverbal.js';

export const GROUP_SYNTH_FALLBACK_VOICES = ['Ethan', 'Serena', 'Kai', 'Cherry', 'Moon'] as const;
export const GROUP_SYNTH_MIN_VOICES = 3;
export const GROUP_SYNTH_MAX_VOICES = 5;
export const GROUP_SYNTH_DEFAULT_VOICES = 4;

const PUNCT = /[\s.,!?~…·。！？、，；：""''「」『』（）()[\]【】—–\-_*]+/g;

export type GroupMode = '' | 'group-synth';

export interface GroupSpan {
  id: number;
  start: number;
  end: number;
  text_original: string;
  speaker: string;
  diarized_speaker?: string;
  kind?: string;
}

export interface GroupFlag {
  id: number;
  flag: string;
}

export interface GroupLayer {
  voice: string;
  delayMs: number;
  tempo: number;
}

export function parseGroupMode(raw: string | undefined, kindRaw?: string): GroupMode {
  const v = (raw ?? '').trim().toLowerCase();
  if (v === 'group-synth' || v === 'groupsynth' || v === 'synth') return 'group-synth';
  const kind = (kindRaw ?? '').trim().toLowerCase();
  if (kind === 'group-synth' || kind === 'groupsynth') return 'group-synth';
  return '';
}

export function parseVoiceList(raw: string | undefined): string[] {
  if (!raw?.trim()) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of raw.split(/[,;|]/)) {
    const v = part.trim();
    if (!v) continue;
    const key = v.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(v);
    if (out.length >= GROUP_SYNTH_MAX_VOICES) break;
  }
  return out;
}

export function formatVoiceList(voices: string[]): string {
  return voices.join(',');
}

/** True when mix should keep the original dialogue stem. */
export function isPassThrough(seg: {
  kind?: string;
  mode?: string;
  nonverbal?: boolean;
}): boolean {
  if (seg.nonverbal === true || seg.kind === 'nonverbal') return true;
  if (seg.kind === 'group' && parseGroupMode(seg.mode) !== 'group-synth') return true;
  return false;
}

export function isGroupKind(seg: { kind?: string }): boolean {
  return seg.kind === 'group';
}

export function isGroupSynth(seg: { kind?: string; mode?: string }): boolean {
  return seg.kind === 'group' && parseGroupMode(seg.mode) === 'group-synth';
}

export function normalizeGroupText(text: string): string {
  return text.normalize('NFKC').replace(PUNCT, '').toLowerCase();
}

export function textsMatchForChant(a: string, b: string): boolean {
  const na = normalizeGroupText(a);
  const nb = normalizeGroupText(b);
  if (!na || !nb) return false;
  if (na === nb) return true;
  const shorter = na.length <= nb.length ? na : nb;
  const longer = na.length <= nb.length ? nb : na;
  if (shorter.length < 2) return false;
  if (longer.includes(shorter)) return shorter.length / longer.length >= 0.5;
  const setA = new Set(na);
  const setB = new Set(nb);
  let inter = 0;
  for (const ch of setA) if (setB.has(ch)) inter++;
  const union = new Set([...setA, ...setB]).size;
  return union > 0 && inter / union >= 0.7 && Math.min(na.length, nb.length) >= 2;
}

export function looksLikeChant(text: string): boolean {
  const n = normalizeGroupText(text);
  if (n.length < 2) return false;
  if (/^(.{1,6})\1+$/.test(n)) return true;
  for (let len = 1; len <= 3; len++) {
    const counts = new Map<string, number>();
    for (let i = 0; i + len <= n.length; i++) {
      const tok = n.slice(i, i + len);
      counts.set(tok, (counts.get(tok) ?? 0) + 1);
    }
    for (const [tok, c] of counts) {
      if (c >= 4 && (tok.length * c) / n.length >= 0.18) return true;
    }
  }
  return false;
}

export function overlapSeconds(a: GroupSpan, b: GroupSpan): number {
  return Math.min(a.end, b.end) - Math.max(a.start, b.start);
}

/**
 * Flag segments whose ASR text is repeated by a different diarized speaker in
 * the same window. Does not change kind.
 */
export function flagOverlappingRepeatedText(
  segments: GroupSpan[],
  minOverlap = 0.12,
): GroupFlag[] {
  const byId = new Map<number, string>();
  for (let i = 0; i < segments.length; i++) {
    const a = segments[i]!;
    if (parseKind(a.kind) === 'nonverbal') continue;
    for (let j = i + 1; j < segments.length; j++) {
      const b = segments[j]!;
      if (parseKind(b.kind) === 'nonverbal') continue;
      const speakerA = a.diarized_speaker || a.speaker;
      const speakerB = b.diarized_speaker || b.speaker;
      if (speakerA === speakerB) continue;
      if (overlapSeconds(a, b) < minOverlap) continue;
      if (!textsMatchForChant(a.text_original, b.text_original)) continue;
      byId.set(a.id, 'likely-group overlapping-text');
      byId.set(b.id, 'likely-group overlapping-text');
    }
  }
  return [...byId.entries()].map(([id, flag]) => ({ id, flag }));
}

export function meanWordConfidence(
  words: Array<{ start: number; end: number; confidence?: number }>,
  start: number,
  end: number,
): number | undefined {
  const hit = words.filter((w) => w.end > start && w.start < end && typeof w.confidence === 'number');
  if (hit.length === 0) return undefined;
  const sum = hit.reduce((s, w) => s + (w.confidence ?? 0), 0);
  return sum / hit.length;
}

export function isHighEnergy(db: number, medianDb: number): boolean {
  if (!Number.isFinite(db)) return false;
  if (db >= -18) return true;
  return Number.isFinite(medianDb) && db >= medianDb + 3;
}

/**
 * Voices for a group-synth line: CSV list if present, else instruct-flash
 * presets, always clamped to 3–5.
 */
export function resolveGroupVoices(listed: string[] | string | undefined): string[] {
  const fromCsv = Array.isArray(listed) ? listed : parseVoiceList(listed);
  const out = [...fromCsv];
  const target =
    out.length >= GROUP_SYNTH_MIN_VOICES
      ? Math.min(GROUP_SYNTH_MAX_VOICES, out.length)
      : GROUP_SYNTH_DEFAULT_VOICES;
  for (const fallback of GROUP_SYNTH_FALLBACK_VOICES) {
    if (out.length >= target) break;
    if (!out.some((v) => v.toLowerCase() === fallback.toLowerCase())) out.push(fallback);
  }
  while (out.length < GROUP_SYNTH_MIN_VOICES) {
    out.push(GROUP_SYNTH_FALLBACK_VOICES[out.length % GROUP_SYNTH_FALLBACK_VOICES.length]!);
  }
  return out.slice(0, Math.min(GROUP_SYNTH_MAX_VOICES, Math.max(target, GROUP_SYNTH_MIN_VOICES)));
}

/** Deterministic 20–60 ms delays and ±2% tempo jitter. Starts stay aligned via adelay after atempo. */
export function groupSynthLayout(segmentId: number, voices: string[]): GroupLayer[] {
  return voices.map((voice, i) => ({
    voice,
    delayMs: 20 + ((segmentId * 13 + i * 17) % 41),
    tempo: round3(1 + ((((segmentId * 7 + i * 11) % 5) - 2) * 0.01)),
  }));
}

function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}

export async function measureSpanEnergyDb(
  file: string,
  span: { start: number; end: number },
  cfg?: BinaryConfig,
): Promise<number | undefined> {
  try {
    return await meanVolumeDb(file, {
      start: span.start,
      duration: Math.max(0.05, span.end - span.start),
      cfg,
    });
  } catch {
    return undefined;
  }
}
