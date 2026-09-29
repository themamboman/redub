/**
 * Turning ASR sentences into dubbing slots.
 *
 * ASR sentence boundaries are tuned for reading, not for speaking, so they need
 * reshaping before they can drive TTS:
 *
 *  - Fragments shorter than `minSegmentSeconds` are usually one clause split in
 *    two. Left alone they become clipped one-word deliveries, and they also
 *    waste an API call each.
 *  - Sentences longer than `maxSegmentSeconds` are usually several sentences the
 *    model failed to split. A single TTS line that long cannot be time-fitted,
 *    so it is split at the longest internal pause.
 *
 * Both operations only ever move boundaries; no audio time is created or lost,
 * and a merged segment always spans exactly its inputs. Everything here is pure
 * so the behaviour is testable without touching an API.
 */

import type { RawSentence } from '../asr/types.js';
import { classifyKind } from './nonverbal.js';
import type { Segment } from '../schema/segments.js';

export interface SegmentOptions {
  minSegmentSeconds: number;
  maxSegmentSeconds: number;
  mergeGapSeconds: number;
}

/** Join two texts, using a space only where the script needs one. */
export function joinText(a: string, b: string): string {
  const left = a.trimEnd();
  const right = b.trimStart();
  if (!left) return right;
  if (!right) return left;
  // CJK does not use inter-word spaces; a space here would show up in the
  // source text the translator sees and read as a pause that is not there.
  const needsSpace = !/[\u3000-\u9fff\uff00-\uffef]$/.test(left) && !/^[\u3000-\u9fff\uff00-\uffef]/.test(right);
  return needsSpace ? `${left} ${right}` : `${left}${right}`;
}

/**
 * Merge adjacent fragments that belong to one utterance.
 *
 * Two sentences merge when the earlier one is shorter than `minSegmentSeconds`,
 * the gap between them is at most `mergeGapSeconds`, the result stays within
 * `maxSegmentSeconds`, and they carry the same speaker. Crossing a speaker
 * change is never allowed: putting two voices in one slot cannot be dubbed.
 */
export function mergeShortSentences(
  sentences: readonly RawSentence[],
  opts: SegmentOptions,
): RawSentence[] {
  const out: RawSentence[] = [];

  for (const next of sentences) {
    const prev = out[out.length - 1];
    if (!prev) {
      out.push({ ...next });
      continue;
    }

    const gap = next.start - prev.end;
    const prevShort = prev.end - prev.start < opts.minSegmentSeconds;
    const nextShort = next.end - next.start < opts.minSegmentSeconds;
    const combined = next.end - prev.start;

    const sameSpeaker = prev.speakerId === next.speakerId;
    const closeEnough = gap <= opts.mergeGapSeconds;
    const fits = combined <= opts.maxSegmentSeconds;

    if (sameSpeaker && closeEnough && fits && (prevShort || nextShort)) {
      out[out.length - 1] = {
        start: prev.start,
        end: next.end,
        text: joinText(prev.text, next.text),
        speakerId: prev.speakerId,
      };
      continue;
    }

    out.push({ ...next });
  }

  return out;
}

/**
 * Split an over-long sentence at its internal pauses.
 *
 * Word timings give real pauses to cut at, which is far better than cutting on
 * a character count: the break lands where the actor breathed. Without word
 * timings the sentence is left intact and flagged, because guessing a midpoint
 * would cut a word in half.
 */
export function splitLongSentence(
  sentence: RawSentence,
  wordTimings: ReadonlyArray<{ start: number; end: number; text: string }>,
  maxSeconds: number,
): RawSentence[] {
  const total = sentence.end - sentence.start;
  if (total <= maxSeconds) return [{ ...sentence }];
  if (wordTimings.length < 2) return [{ ...sentence }];

  // Aim for the fewest equal-ish pieces that all fit, so a 25 s line becomes
  // roughly 3 x 8 s rather than 12 s + 12 s + 1 s.
  const pieces = Math.ceil(total / maxSeconds);
  const targetLength = total / pieces;

  const gaps = wordTimings
    .slice(1)
    .map((w, i) => ({
      at: i + 1,
      time: w.start,
      gap: w.start - (wordTimings[i] as { end: number }).end,
    }))
    .filter((g) => g.gap > 0);

  const cutIndices: number[] = [];
  for (let piece = 1; piece < pieces; piece++) {
    const ideal = sentence.start + targetLength * piece;
    // Prefer a long pause near the ideal point: score by pause length, penalised
    // by how far it drags the boundary away from even spacing.
    let best: { at: number; score: number } | undefined;
    for (const g of gaps) {
      if (cutIndices.includes(g.at)) continue;
      const drift = Math.abs(g.time - ideal);
      if (drift > targetLength * 0.6) continue;
      const score = g.gap - drift * 0.5;
      if (!best || score > best.score) best = { at: g.at, score };
    }
    if (best) cutIndices.push(best.at);
  }

  if (cutIndices.length === 0) return [{ ...sentence }];
  cutIndices.sort((a, b) => a - b);

  const bounds = [0, ...cutIndices, wordTimings.length];
  const out: RawSentence[] = [];
  for (let i = 0; i < bounds.length - 1; i++) {
    const slice = wordTimings.slice(bounds[i], bounds[i + 1]);
    if (slice.length === 0) continue;
    const first = slice[0] as { start: number };
    const last = slice[slice.length - 1] as { end: number };
    out.push({
      start: i === 0 ? sentence.start : first.start,
      end: i === bounds.length - 2 ? sentence.end : last.end,
      // Verbatim, for the same reason as joinWords: these are word tokens that
      // already carry their own spacing.
      text: joinWords(slice),
      speakerId: sentence.speakerId,
    });
  }

  return out.filter((s) => s.end > s.start && s.text.length > 0);
}

/**
 * Join ASR word tokens back into text.
 *
 * Concatenated verbatim, never with an inserted separator, because the tokens
 * already carry their own spacing: the API emits `"Instead"`, `" of"`, `" dead"`
 * with leading spaces, and splits words into subword pieces with none at all
 * (`"F"`, `"asc"`, `"inating"`). Inserting spaces yields "F asc inating" and
 * "they ' ve"; concatenating yields "Fascinating" and "they've".
 *
 * Runs of whitespace are then collapsed, since standalone `" "` tokens exist.
 */
export function joinWords(
  words: readonly { text: string; punctuation?: string }[],
): string {
  return words
    .map((w) => `${w.text}${w.punctuation ?? ''}`)
    .join('')
    .replace(/[ \t]{2,}/g, ' ')
    .trim();
}

/** Ends an utterance in Latin or CJK punctuation. */
const SENTENCE_END = /[.!?。！？…]/;
/** Weaker breaks, usable when a pause coincides with them. */
const CLAUSE_END = /[,;:、，；：]/;

export interface WordTiming {
  start: number;
  end: number;
  text: string;
  punctuation?: string;
}

/**
 * Group word timings into utterances.
 *
 * Needed because the synchronous ASR model returns the entire request as ONE
 * "sentence" spanning the whole audio, with real per-word timings underneath.
 * Taking that at face value produces a single unusable segment per chunk, so the
 * utterance boundaries have to be recovered here.
 *
 * A break is made at sentence-ending punctuation, at any pause long enough to be
 * a real beat, and at a clause boundary that happens to coincide with a shorter
 * pause. The pause rule matters as much as the punctuation one: ASR punctuation
 * is a prediction and is frequently absent in fast dialogue, where the silence
 * between speakers is the more reliable signal.
 */
export function sentencesFromWords(
  words: readonly WordTiming[],
  opts: SegmentOptions & {
    /** A gap this long ends an utterance regardless of punctuation. */
    pauseSeconds?: number;
    /** A gap this long ends an utterance if punctuation agrees. */
    clausePauseSeconds?: number;
    speakerId?: number;
  },
): Array<RawSentence & { words: WordTiming[] }> {
  const pause = opts.pauseSeconds ?? 0.6;
  const clausePause = opts.clausePauseSeconds ?? 0.3;

  const out: Array<RawSentence & { words: WordTiming[] }> = [];
  let current: WordTiming[] = [];

  const flush = (): void => {
    if (current.length === 0) return;
    const first = current[0] as WordTiming;
    const last = current[current.length - 1] as WordTiming;
    const text = joinWords(current);
    if (text) {
      out.push({
        start: first.start,
        end: last.end,
        text,
        speakerId: opts.speakerId,
        words: current,
      });
    }
    current = [];
  };

  for (let i = 0; i < words.length; i++) {
    const word = words[i] as WordTiming;
    const isBlank = word.text.trim() === '' && (word.punctuation ?? '') === '';

    // Blank tokens carry no content but they DO carry spacing: the API emits a
    // standalone " " between "of" and "a". Dropping them yields "ofa", so they
    // are kept mid-utterance and only skipped when one would open an utterance,
    // where it would contribute a leading space and a wrong start time.
    if (isBlank && current.length === 0) continue;

    current.push(word);

    const next = words[i + 1];
    if (!next) break;

    const gap = next.start - word.end;
    const punct = word.punctuation ?? '';
    const spanSoFar = word.end - (current[0] as WordTiming).start;

    const hardStop = SENTENCE_END.test(punct);
    const softStop = CLAUSE_END.test(punct) && gap >= clausePause;
    const longPause = gap >= pause;
    // Never let an utterance grow past what stage 9 could time-fit.
    const tooLong = spanSoFar >= opts.maxSegmentSeconds;

    if (hardStop || softStop || longPause || tooLong) flush();
  }
  flush();

  return out;
}

/**
 * Stable label for a diarized speaker index, or UNKNOWN when the provider did
 * not diarize. The index is kept verbatim so a label always maps back to the
 * `speaker_id` in the archived transcript.
 */
export function speakerLabel(speakerId: number | undefined): string {
  return speakerId === undefined ? 'UNKNOWN' : `speaker_${speakerId}`;
}

/** Assign ids and convert to the on-disk segment shape. */
export function toSegments(sentences: readonly RawSentence[]): Segment[] {
  return sentences.map((s, i) => {
    const start = Math.round(s.start * 1000) / 1000;
    const end = Math.round(s.end * 1000) / 1000;
    return {
      id: i,
      start,
      end,
      text_original: s.text,
      speaker: speakerLabel(s.speakerId),
      diarized_speaker: speakerLabel(s.speakerId),
      notes: '',
      kind: classifyKind(s.text, end - start),
      flag: '',
      mode: '',
      voices: '',
    };
  });
}

export interface ShapeStats {
  input: number;
  merged: number;
  split: number;
  output: number;
  /** Segments still longer than the maximum because they had no usable pause. */
  overlong: number;
}

/**
 * Full reshaping pass: split what is too long, then merge what is too short.
 *
 * Split runs first because splitting can produce a short tail that merging
 * should then be free to absorb. Doing it the other way round would let a merge
 * build a segment that the splitter immediately takes apart again.
 */
export function shapeSentences(
  sentences: readonly RawSentence[],
  wordsBySentence: ReadonlyArray<ReadonlyArray<{ start: number; end: number; text: string }>>,
  opts: SegmentOptions,
): { sentences: RawSentence[]; stats: ShapeStats } {
  const afterSplit: RawSentence[] = [];
  let splitCount = 0;

  sentences.forEach((s, i) => {
    const pieces = splitLongSentence(s, wordsBySentence[i] ?? [], opts.maxSegmentSeconds);
    if (pieces.length > 1) splitCount += pieces.length - 1;
    afterSplit.push(...pieces);
  });

  const merged = mergeShortSentences(afterSplit, opts);
  const overlong = merged.filter((s) => s.end - s.start > opts.maxSegmentSeconds).length;

  return {
    sentences: merged,
    stats: {
      input: sentences.length,
      merged: afterSplit.length - merged.length,
      split: splitCount,
      output: merged.length,
      overlong,
    },
  };
}
