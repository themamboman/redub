/**
 * Inline hotwords for ASR, built from config/glossary.json.
 *
 * Proper nouns are exactly what a general ASR model gets wrong, and in a film
 * they are the words that matter most: a mistranscribed character name
 * propagates through translation into every line that mentions them. Biasing
 * recognition toward the names you already know is cheap insurance.
 *
 * Only the source-language side of the glossary is usable. The English side is
 * the *output* of translation, so it has no business biasing a Cantonese
 * transcript; sending it would bias toward words that are not in the audio.
 *
 * Two spellings of the same idea are accepted, because the glossary is keyed
 * either way in practice:
 *
 *   "丁引": "Ting Yan"                        - key is the source spelling
 *   "Ting Yan": { "zh": "丁引" }              - key is romanized, zh is explicit
 */

import { log } from '../core/log.js';
import type { Glossary } from '../schema/config.js';

/** Weight range documented for inline hotwords, with 50 reserved as "super". */
const MIN_WEIGHT = 1;
const MAX_WEIGHT = 5;
const SUPER_WEIGHT = 50;
const MAX_SUPER_WORDS = 50;

/** Names benefit most from biasing, so they get a stronger default weight. */
const DEFAULT_WEIGHTS = { characters: 4, places: 3, techniques: 3, terms: 2 } as const;

type GlossarySection = keyof typeof DEFAULT_WEIGHTS;

/** Any CJK ideograph, plus the fullwidth punctuation that comes with them. */
const HAS_CJK = /[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]/;

interface SourceTerm {
  zh: string;
  weight?: number;
}

/**
 * Extract the source spelling for one glossary entry, from either the key or an
 * explicit `zh` field. Entries with neither are English-only and unusable here.
 */
function readTerm(key: string, value: unknown): SourceTerm | undefined {
  let weight: number | undefined;

  if (value !== null && typeof value === 'object') {
    const rec = value as Record<string, unknown>;
    if (typeof rec.weight === 'number') weight = rec.weight;
    const zh = typeof rec.zh === 'string' ? rec.zh.trim() : '';
    if (zh) return { zh, weight };
  }

  // Fall back to the key, which is the source spelling in the common form.
  const trimmed = key.trim();
  if (trimmed && HAS_CJK.test(trimmed)) return { zh: trimmed, weight };
  return undefined;
}

function clampWeight(weight: number, fallback: number): number {
  if (!Number.isFinite(weight)) return fallback;
  // 50 is a distinct documented value, not the top of the 1-5 range.
  if (weight === SUPER_WEIGHT) return SUPER_WEIGHT;
  return Math.min(MAX_WEIGHT, Math.max(MIN_WEIGHT, Math.round(weight)));
}

/**
 * Build the `vocabulary` parameter: a flat map of source-language word to weight.
 *
 * Returns undefined when nothing usable is in the glossary, so the caller can
 * omit the parameter entirely rather than sending an empty object.
 */
export function buildVocabulary(glossary: Glossary): Record<string, number> | undefined {
  const vocabulary: Record<string, number> = {};
  let superCount = 0;

  for (const section of Object.keys(DEFAULT_WEIGHTS) as GlossarySection[]) {
    const entries = (glossary as unknown as Record<string, unknown>)[section];
    if (entries === null || typeof entries !== 'object') continue;

    for (const [key, value] of Object.entries(entries as Record<string, unknown>)) {
      const entry = readTerm(key, value);
      if (!entry) continue;

      const weight = clampWeight(entry.weight ?? DEFAULT_WEIGHTS[section], DEFAULT_WEIGHTS[section]);
      if (weight === SUPER_WEIGHT) {
        if (superCount >= MAX_SUPER_WORDS) {
          log.warn('too many super hotwords, demoting one', {
            word: key,
            limit: MAX_SUPER_WORDS,
          });
          vocabulary[entry.zh] = MAX_WEIGHT;
          continue;
        }
        superCount++;
      }
      // Last one wins if two glossary entries share a source spelling; they are
      // the same sound, so there is nothing to disambiguate.
      vocabulary[entry.zh] = weight;
    }
  }

  const count = Object.keys(vocabulary).length;
  if (count === 0) return undefined;

  log.info('biasing ASR with glossary hotwords', { words: count, superWords: superCount });
  return vocabulary;
}

/**
 * Count glossary entries with no source spelling, for a nudge in the stage
 * output. English-only entries silently do nothing for ASR, and that is worth
 * saying out loud rather than leaving to be discovered.
 */
export function countMissingSourceSpellings(glossary: Glossary): number {
  let missing = 0;
  for (const section of Object.keys(DEFAULT_WEIGHTS) as GlossarySection[]) {
    const entries = (glossary as unknown as Record<string, unknown>)[section];
    if (entries === null || typeof entries !== 'object') continue;
    for (const [key, value] of Object.entries(entries as Record<string, unknown>)) {
      if (!readTerm(key, value)) missing++;
    }
  }
  return missing;
}
