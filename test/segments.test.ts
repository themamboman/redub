import { describe, expect, it } from 'vitest';
import type { RawSentence } from '../src/asr/types.js';
import {
  joinText,
  joinWords,
  mergeShortSentences,
  sentencesFromWords,
  shapeSentences,
  speakerLabel,
  splitLongSentence,
  toSegments,
  type SegmentOptions,
  type WordTiming,
} from '../src/core/segments.js';
import { docToSentences } from '../src/asr/filetrans.js';
import { TranscriptionDocSchema } from '../src/asr/types.js';

const opts: SegmentOptions = {
  minSegmentSeconds: 1.2,
  maxSegmentSeconds: 12,
  mergeGapSeconds: 0.35,
};

function s(start: number, end: number, text: string, speakerId?: number): RawSentence {
  return { start, end, text, speakerId };
}

/**
 * Evenly spaced word timings, for exercising the splitter.
 *
 * Tokens carry a leading space from the second onward, which is how the API
 * actually emits them.
 */
function words(
  start: number,
  end: number,
  count: number,
  gapAt: number[] = [],
): Array<{ start: number; end: number; text: string }> {
  const span = (end - start) / count;
  return Array.from({ length: count }, (_, i) => {
    const wordStart = start + i * span;
    // A "gap" word ends early, leaving a pause before the next one starts.
    const shrink = gapAt.includes(i) ? span * 0.6 : span * 0.05;
    return { start: wordStart, end: wordStart + span - shrink, text: i === 0 ? `w${i}` : ` w${i}` };
  });
}

describe('joinText', () => {
  it('inserts a space between latin words', () => {
    expect(joinText('hello', 'world')).toBe('hello world');
  });

  it('does not insert a space between CJK characters', () => {
    // A space here would reach the translator as a pause that is not in the audio.
    expect(joinText('你食咗', '飯未呀')).toBe('你食咗飯未呀');
  });

  it('does not double an existing space', () => {
    expect(joinText('hello ', ' world')).toBe('hello world');
  });

  it('handles an empty side', () => {
    expect(joinText('', 'world')).toBe('world');
    expect(joinText('hello', '')).toBe('hello');
  });
});

describe('joinWords', () => {
  // Tokens taken verbatim from a real qwen-audio-3.0-asr-flash response.
  it('reassembles subword pieces without inserting spaces', () => {
    const tokens = [
      { text: 'F', punctuation: '' },
      { text: 'asc', punctuation: '' },
      { text: 'inating', punctuation: '.' },
    ];
    expect(joinWords(tokens)).toBe('Fascinating.');
  });

  it('preserves the leading spaces the tokens already carry', () => {
    const tokens = [
      { text: 'Instead', punctuation: '' },
      { text: ' of', punctuation: '' },
      { text: ' a', punctuation: '' },
      { text: ' dead', punctuation: '' },
      { text: ' moon', punctuation: ',' },
    ];
    expect(joinWords(tokens)).toBe('Instead of a dead moon,');
  });

  it('collapses standalone whitespace tokens', () => {
    const tokens = [
      { text: 'a', punctuation: '' },
      { text: ' ', punctuation: '' },
      { text: ' b', punctuation: '' },
    ];
    expect(joinWords(tokens)).toBe('a b');
  });

  it('keeps contractions intact', () => {
    const tokens = [
      { text: 'they', punctuation: '' },
      { text: "'", punctuation: '' },
      { text: 've', punctuation: '' },
    ];
    expect(joinWords(tokens)).toBe("they've");
  });

  it('joins CJK tokens with no spacing', () => {
    const tokens = [
      { text: '你食咗', punctuation: '' },
      { text: '飯未呀', punctuation: '？' },
    ];
    expect(joinWords(tokens)).toBe('你食咗飯未呀？');
  });
});

describe('sentencesFromWords', () => {
  function w(start: number, end: number, text: string, punctuation = ''): WordTiming {
    return { start, end, text, punctuation };
  }

  it('breaks at sentence-ending punctuation', () => {
    // The sync model returns one blob "sentence" per request, so utterance
    // boundaries have to be recovered from the words.
    const out = sentencesFromWords(
      [w(0, 0.5, 'Hello'), w(0.5, 1, ' world', '.'), w(1.1, 1.6, 'Next'), w(1.6, 2, ' one', '.')],
      opts,
    );
    expect(out).toHaveLength(2);
    expect(out[0]).toMatchObject({ start: 0, end: 1, text: 'Hello world.' });
    expect(out[1]).toMatchObject({ start: 1.1, end: 2, text: 'Next one.' });
  });

  it('breaks at a long pause even without punctuation', () => {
    // ASR punctuation is a prediction and often missing in fast dialogue, where
    // the silence is the more reliable signal.
    const out = sentencesFromWords(
      [w(0, 0.5, 'one'), w(0.5, 1, ' two'), w(3, 3.5, 'three')],
      { ...opts, pauseSeconds: 0.6 },
    );
    expect(out).toHaveLength(2);
    expect(out[1]!.text).toBe('three');
  });

  it('does not break at a short pause without punctuation', () => {
    const out = sentencesFromWords(
      [w(0, 0.5, 'one'), w(0.6, 1, ' two'), w(1.1, 1.5, ' three')],
      { ...opts, pauseSeconds: 0.6 },
    );
    expect(out).toHaveLength(1);
  });

  it('breaks at a clause boundary only when a pause agrees', () => {
    const withPause = sentencesFromWords(
      [w(0, 0.5, 'one', ','), w(1, 1.5, 'two')],
      { ...opts, clausePauseSeconds: 0.3, pauseSeconds: 5 },
    );
    expect(withPause).toHaveLength(2);

    const withoutPause = sentencesFromWords(
      [w(0, 0.5, 'one', ','), w(0.55, 1, ' two')],
      { ...opts, clausePauseSeconds: 0.3, pauseSeconds: 5 },
    );
    expect(withoutPause).toHaveLength(1);
  });

  it('never lets an utterance exceed maxSegmentSeconds', () => {
    const many = Array.from({ length: 60 }, (_, i) => w(i * 0.5, i * 0.5 + 0.45, ` w${i}`));
    const out = sentencesFromWords(many, { ...opts, maxSegmentSeconds: 6, pauseSeconds: 99 });
    for (const seg of out) {
      expect(seg.end - seg.start).toBeLessThanOrEqual(6.5);
    }
    expect(out.length).toBeGreaterThan(1);
  });

  it('carries the word timings through for the fit stage', () => {
    const out = sentencesFromWords([w(0, 0.5, 'a'), w(0.5, 1, ' b', '.')], opts);
    expect(out[0]!.words).toHaveLength(2);
  });

  it('does not let a whitespace token open an utterance', () => {
    const out = sentencesFromWords([w(0, 0.1, ' '), w(0.2, 0.7, 'real', '.')], opts);
    expect(out).toHaveLength(1);
    expect(out[0]!.text).toBe('real.');
    // The blank token must not become the start time.
    expect(out[0]!.start).toBe(0.2);
  });

  it('keeps a mid-utterance whitespace token, which carries real spacing', () => {
    // Verbatim from the API: a standalone " " sits between "of" and "a".
    // Dropping it produces "ofa".
    const out = sentencesFromWords(
      [
        w(0, 0.3, 'Instead'),
        w(0.3, 0.5, ' of'),
        w(0.5, 0.6, ' '),
        w(0.6, 0.7, 'a'),
        w(0.7, 1.0, ' dead'),
        w(1.0, 1.3, ' moon', '.'),
      ],
      opts,
    );
    expect(out).toHaveLength(1);
    expect(out[0]!.text).toBe('Instead of a dead moon.');
  });

  it('returns nothing for no words', () => {
    expect(sentencesFromWords([], opts)).toEqual([]);
  });

  it('produces non-overlapping utterances in order', () => {
    const out = sentencesFromWords(
      [
        w(0, 0.5, 'a', '.'),
        w(1, 1.5, 'b', '.'),
        w(2, 2.5, 'c', '.'),
      ],
      opts,
    );
    for (let i = 1; i < out.length; i++) {
      expect(out[i]!.start).toBeGreaterThanOrEqual(out[i - 1]!.end);
    }
  });
});

describe('mergeShortSentences', () => {
  it('merges a short fragment into its neighbour', () => {
    const out = mergeShortSentences([s(0, 0.6, '阿爸'), s(0.8, 2.5, '你去邊呀')], opts);
    expect(out).toHaveLength(1);
    expect(out[0]).toMatchObject({ start: 0, end: 2.5, text: '阿爸你去邊呀' });
  });

  it('leaves two long sentences alone', () => {
    const out = mergeShortSentences([s(0, 3, 'one'), s(3.1, 6, 'two')], opts);
    expect(out).toHaveLength(2);
  });

  it('does not merge across a gap longer than mergeGapSeconds', () => {
    const out = mergeShortSentences([s(0, 0.5, 'a'), s(2, 3.5, 'b')], opts);
    expect(out).toHaveLength(2);
  });

  it('never merges across a speaker change', () => {
    // Two voices in one slot cannot be dubbed, whatever the timing looks like.
    const out = mergeShortSentences([s(0, 0.5, 'a', 0), s(0.6, 2, 'b', 1)], opts);
    expect(out).toHaveLength(2);
    expect(out.map((x) => x.speakerId)).toEqual([0, 1]);
  });

  it('stops merging before exceeding maxSegmentSeconds', () => {
    const out = mergeShortSentences(
      [s(0, 0.5, 'a'), s(0.6, 1.0, 'b'), s(1.1, 13, 'c')],
      opts,
    );
    // a+b merge; c would push the span past 12 s, so it stays separate.
    expect(out).toHaveLength(2);
    expect(out[0]).toMatchObject({ start: 0, end: 1.0 });
    expect(out[1]).toMatchObject({ start: 1.1, end: 13 });
  });

  it('chains several fragments into one line', () => {
    const out = mergeShortSentences(
      [s(0, 0.4, 'a'), s(0.5, 0.9, 'b'), s(1.0, 1.4, 'c')],
      opts,
    );
    expect(out).toHaveLength(1);
    expect(out[0]).toMatchObject({ start: 0, end: 1.4, text: 'a b c' });
  });

  it('preserves total coverage and ordering', () => {
    const input = [s(0, 0.5, 'a'), s(0.6, 2.0, 'b'), s(5, 7, 'c')];
    const out = mergeShortSentences(input, opts);
    expect(out[0]?.start).toBe(0);
    expect(out[out.length - 1]?.end).toBe(7);
    for (let i = 1; i < out.length; i++) {
      expect(out[i]!.start).toBeGreaterThanOrEqual(out[i - 1]!.end);
    }
  });
});

describe('splitLongSentence', () => {
  it('leaves a sentence that already fits', () => {
    const out = splitLongSentence(s(0, 5, 'short'), words(0, 5, 10), 12);
    expect(out).toHaveLength(1);
  });

  it('splits an over-long sentence into pieces that fit', () => {
    const w = words(0, 24, 24, [7, 15]);
    const out = splitLongSentence(s(0, 24, 'long'), w, 12);
    expect(out.length).toBeGreaterThan(1);
    for (const piece of out) {
      expect(piece.end - piece.start).toBeLessThanOrEqual(12.001);
    }
  });

  it('cuts at a pause rather than mid-word', () => {
    // One clear pause after word 11, at the midpoint of a 24 s line.
    const w = words(0, 24, 24, [11]);
    const out = splitLongSentence(s(0, 24, 'long'), w, 12);
    expect(out).toHaveLength(2);
    // The boundary must coincide with the pause, not the arithmetic midpoint.
    expect(out[0]!.end).toBeCloseTo(w[11]!.end, 3);
    expect(out[1]!.start).toBeCloseTo(w[12]!.start, 3);
  });

  it('keeps the original outer bounds exactly', () => {
    const w = words(3, 27, 24, [11]);
    const out = splitLongSentence(s(3, 27, 'long'), w, 12);
    expect(out[0]!.start).toBe(3);
    expect(out[out.length - 1]!.end).toBe(27);
  });

  it('never loses or reorders words', () => {
    const w = words(0, 30, 30, [9, 19]);
    const out = splitLongSentence(s(0, 30, 'x'), w, 12);
    const rejoined = out.map((p) => p.text).join(' ');
    expect(rejoined.split(/\s+/)).toEqual(w.map((x) => x.text.trim()));
  });

  it('inherits the speaker on every piece', () => {
    const out = splitLongSentence(s(0, 24, 'long', 3), words(0, 24, 24, [11]), 12);
    expect(out.every((p) => p.speakerId === 3)).toBe(true);
  });

  it('gives up rather than guessing when there are no word timings', () => {
    // Cutting a sentence with no timing data would cut a word in half.
    const out = splitLongSentence(s(0, 30, 'long'), [], 12);
    expect(out).toHaveLength(1);
    expect(out[0]!.end - out[0]!.start).toBe(30);
  });
});

describe('shapeSentences', () => {
  it('splits first so a short tail can then be merged away', () => {
    const long = s(0, 24, 'long');
    const tail = s(24.1, 24.6, 'tail');
    const result = shapeSentences(
      [long, tail],
      [words(0, 24, 24, [11]), []],
      opts,
    );
    for (const seg of result.sentences) {
      expect(seg.end - seg.start).toBeLessThanOrEqual(12.001);
    }
    expect(result.stats.split).toBeGreaterThan(0);
  });

  it('counts segments it could not shorten', () => {
    const result = shapeSentences([s(0, 30, 'unsplittable')], [[]], opts);
    expect(result.stats.overlong).toBe(1);
  });

  it('reports consistent totals', () => {
    const input = [s(0, 0.5, 'a'), s(0.6, 2, 'b'), s(3, 5, 'c')];
    const result = shapeSentences(input, [[], [], []], opts);
    expect(result.stats.input).toBe(3);
    expect(result.stats.output).toBe(result.sentences.length);
  });
});

describe('toSegments and speakerLabel', () => {
  it('labels a diarized speaker and an undiarized one differently', () => {
    // The index is kept verbatim so a label maps back to the raw transcript.
    expect(speakerLabel(0)).toBe('speaker_0');
    expect(speakerLabel(7)).toBe('speaker_7');
    expect(speakerLabel(undefined)).toBe('UNKNOWN');
  });

  it('assigns sequential ids and rounds to milliseconds', () => {
    const out = toSegments([s(0.12345, 1.98765, 'a', 1), s(2, 3, 'b')]);
    expect(out[0]).toMatchObject({ id: 0, start: 0.123, end: 1.988, speaker: 'speaker_1', diarized_speaker: 'speaker_1' });
    expect(out[1]).toMatchObject({ id: 1, speaker: 'UNKNOWN', diarized_speaker: 'UNKNOWN' });
  });
});

describe('docToSentences', () => {
  // The exact document shape the file transcription API returns.
  const doc = TranscriptionDocSchema.parse({
    file_url: 'https://example.com/a.wav',
    properties: { channels: [0], original_duration_in_milliseconds: 5000 },
    transcripts: [
      {
        channel_id: 0,
        content_duration_in_milliseconds: 4800,
        text: 'Hello world.',
        sentences: [
          {
            begin_time: 100,
            end_time: 3820,
            text: 'Hello world.',
            sentence_id: 1,
            speaker_id: 0,
            words: [
              { begin_time: 100, end_time: 596, text: 'Hello', punctuation: '' },
              { begin_time: 596, end_time: 844, text: 'world', punctuation: '.' },
            ],
          },
        ],
      },
    ],
  });

  it('converts milliseconds to seconds', () => {
    const out = docToSentences(doc);
    expect(out[0]).toMatchObject({ start: 0.1, end: 3.82 });
    expect(out[0]!.words[0]).toMatchObject({ start: 0.1, end: 0.596 });
  });

  it('keeps the speaker index and appends word punctuation', () => {
    const out = docToSentences(doc);
    expect(out[0]!.speakerId).toBe(0);
    expect(out[0]!.words.map((w) => w.text)).toEqual(['Hello', 'world.']);
  });

  it('treats a quoted speaker_id as the same speaker as an unquoted one', () => {
    // Sibling models quote it; "0" becoming a different speaker from 0 would be
    // a very hard bug to spot.
    const quoted = TranscriptionDocSchema.parse({
      transcripts: [
        {
          channel_id: 0,
          sentences: [{ begin_time: 0, end_time: 1000, text: 'a', speaker_id: '0' }],
        },
      ],
    });
    expect(docToSentences(quoted)[0]!.speakerId).toBe(0);
  });

  it('drops empty and zero-length sentences', () => {
    const messy = TranscriptionDocSchema.parse({
      transcripts: [
        {
          channel_id: 0,
          sentences: [
            { begin_time: 0, end_time: 1000, text: '  ' },
            { begin_time: 2000, end_time: 2000, text: 'zero length' },
            { begin_time: 3000, end_time: 4000, text: 'keep me' },
          ],
        },
      ],
    });
    const out = docToSentences(messy);
    expect(out).toHaveLength(1);
    expect(out[0]!.text).toBe('keep me');
  });

  it('leaves speakerId undefined when diarization did not run', () => {
    const plain = TranscriptionDocSchema.parse({
      transcripts: [
        { channel_id: 0, sentences: [{ begin_time: 0, end_time: 1000, text: 'a' }] },
      ],
    });
    expect(docToSentences(plain)[0]!.speakerId).toBeUndefined();
    expect(toSegments(docToSentences(plain))[0]!.speaker).toBe('UNKNOWN');
  });

  it('returns nothing for a document with no transcripts', () => {
    expect(docToSentences(TranscriptionDocSchema.parse({}))).toEqual([]);
  });
});
