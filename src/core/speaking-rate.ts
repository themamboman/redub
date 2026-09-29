/**
 * English speaking-rate helpers: word and syllable counts from dubbed text,
 * used to size translations to a cloned (often slower) voice.
 */

const SYLLABLE_STRIP = /(?:[^laeiouy]es|ed|[^laeiouy]e)$/i;

export function countWords(text: string): number {
  return text
    .trim()
    .split(/\s+/)
    .filter((w) => /[A-Za-z0-9]/.test(w)).length;
}

/** Rough English syllable count: vowel groups after stripping silent endings. */
export function countSyllables(text: string): number {
  const words = text
    .toLowerCase()
    .replace(/[^a-z\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
  if (words.length === 0) return 0;
  let n = 0;
  for (const word of words) {
    const core = word.replace(SYLLABLE_STRIP, '').replace(/^y/, '');
    const groups = core.match(/[aeiouy]{1,2}/g);
    n += groups && groups.length > 0 ? groups.length : 1;
  }
  return n;
}

export interface SpeakingRate {
  wordsPerSecond: number;
  syllablesPerSecond: number;
  takeSeconds: number;
  lineCount: number;
}

export function speakingRateFromTakes(
  takes: Array<{ text: string; seconds: number }>,
): SpeakingRate | undefined {
  let words = 0;
  let syllables = 0;
  let seconds = 0;
  let lineCount = 0;
  for (const take of takes) {
    if (take.seconds < 0.2 || !take.text.trim()) continue;
    words += countWords(take.text);
    syllables += countSyllables(take.text);
    seconds += take.seconds;
    lineCount++;
  }
  if (lineCount === 0 || seconds < 0.4) return undefined;
  return {
    wordsPerSecond: Math.round((words / seconds) * 100) / 100,
    syllablesPerSecond: Math.round((syllables / seconds) * 100) / 100,
    takeSeconds: Math.round(seconds * 1000) / 1000,
    lineCount,
  };
}

export function targetWordCount(slotSeconds: number, wordsPerSecond: number): number {
  const n = Math.floor(slotSeconds * wordsPerSecond);
  return Math.max(1, n);
}

/** Conversational English target used to set clone-instruct WebSocket `rate`. */
export const TARGET_WORDS_PER_SECOND = 2.6;
export const TTS_RATE_MIN = 0.5;
export const TTS_RATE_MAX = 2.0;

/**
 * WebSocket SpeechSynthesizer `rate` in [0.5, 2.0]. `measuredWps` is from takes
 * already synthesized at `currentRate` (1 if unset).
 */
export function ttsRateTowardTarget(
  measuredWps: number,
  currentRate = 1,
  target = TARGET_WORDS_PER_SECOND,
): number {
  const current = Number.isFinite(currentRate) && currentRate > 0 ? currentRate : 1;
  if (!(measuredWps > 0.3) || !(target > 0)) return round3(clamp(current, TTS_RATE_MIN, TTS_RATE_MAX));
  return round3(clamp(current * (target / measuredWps), TTS_RATE_MIN, TTS_RATE_MAX));
}

function clamp(n: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, n));
}

function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}
