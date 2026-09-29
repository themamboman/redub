import { describe, expect, it } from 'vitest';
import {
  childrenForSegment,
  clipTurnsToSpan,
  majorityTurnSpeaker,
  splitPortions,
  wordsInSpan,
} from '../src/core/resegment.js';

const turns = [
  { start: 0, end: 2.0, speaker: 'SPEAKER_00' },
  { start: 2.0, end: 5.0, speaker: 'SPEAKER_01' },
  { start: 5.0, end: 8.0, speaker: 'SPEAKER_00' },
];

describe('splitPortions', () => {
  it('splits an ASR line that covers two pyannote speakers', () => {
    const parts = splitPortions({ start: 1.0, end: 4.5 }, turns);
    expect(parts).toHaveLength(2);
    expect(parts[0]?.speaker).toBe('SPEAKER_00');
    expect(parts[1]?.speaker).toBe('SPEAKER_01');
    expect(parts[0]!.end - parts[0]!.start).toBeGreaterThanOrEqual(0.7);
    expect(parts[1]!.end - parts[1]!.start).toBeGreaterThanOrEqual(0.7);
  });

  it('does not split when the second speaker is under 0.7s', () => {
    const short = [
      { start: 0, end: 3.5, speaker: 'SPEAKER_00' },
      { start: 3.5, end: 4.0, speaker: 'SPEAKER_01' },
    ];
    expect(splitPortions({ start: 0, end: 4 }, short)).toEqual([]);
  });

  it('does not split a single-speaker line', () => {
    expect(splitPortions({ start: 0.1, end: 1.8 }, turns)).toEqual([]);
  });
});

describe('childrenForSegment', () => {
  it('labels children 60a/60b and splits word text at the change point', () => {
    const parent = {
      id: 60,
      start: 1,
      end: 4.5,
      text_original: '你好世界再见',
    };
    const words = [
      { start: 1.0, end: 1.5, text: '你' },
      { start: 1.5, end: 2.0, text: '好' },
      { start: 2.2, end: 3.0, text: '世界' },
      { start: 3.2, end: 4.4, text: '再见' },
    ];
    const kids = childrenForSegment(parent, turns, words);
    expect(kids.map((k) => k.id)).toEqual(['60a', '60b']);
    expect(kids[0]?.parent_id).toBe(60);
    expect(kids[0]?.text_original).toBe('你好');
    expect(kids[1]?.text_original).toBe('世界再见');
    expect(kids[0]?.pyannote_speaker).toBe('SPEAKER_00');
    expect(kids[1]?.pyannote_speaker).toBe('SPEAKER_01');
  });
});

describe('helpers', () => {
  it('clips turns to the ASR span', () => {
    const clipped = clipTurnsToSpan({ start: 1.5, end: 2.5 }, turns);
    expect(clipped[0]?.start).toBe(1.5);
    expect(clipped[0]?.end).toBe(2.0);
    expect(clipped[1]?.start).toBe(2.0);
    expect(clipped[1]?.end).toBe(2.5);
  });

  it('picks the longest overlapping turn as majority', () => {
    expect(majorityTurnSpeaker({ start: 1.5, end: 4.8 }, turns)).toBe('SPEAKER_01');
  });

  it('falls back to the nearest turn when the span sits in a gap', () => {
    expect(majorityTurnSpeaker({ start: 8.05, end: 8.2 }, turns)).toBe('SPEAKER_00');
  });

  it('assigns a word on the cut by midpoint', () => {
    const words = [{ start: 1.9, end: 2.2, text: '跨' }];
    expect(wordsInSpan(words, 1, 2, false).map((w) => w.text)).toEqual([]);
    expect(wordsInSpan(words, 2, 4, true).map((w) => w.text)).toEqual(['跨']);
  });
});
