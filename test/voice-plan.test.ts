import { describe, expect, it } from 'vitest';
import { countSyllables, countWords, speakingRateFromTakes, targetWordCount, ttsRateTowardTarget } from '../src/core/speaking-rate.js';
import {
  inferPersona,
  isAgitated,
  overlappingIds,
  selectCloneSampleIds,
  shouldClone,
  usableSegments,
} from '../src/core/voice-plan.js';

describe('inferPersona', () => {
  it('treats man1 as young male and man3 as older male', () => {
    expect(inferPersona('man1')).toEqual({ sex: 'male', age: 'young' });
    expect(inferPersona('man3')).toEqual({ sex: 'male', age: 'older' });
    expect(inferPersona('woman')).toEqual({ sex: 'female', age: 'adult' });
  });
});

describe('usable clone speech', () => {
  const segs = [
    { id: 0, start: 0, end: 4, speaker: 'man1', kind: 'speech', notes: '' },
    { id: 1, start: 3.5, end: 6, speaker: 'woman', kind: 'speech', notes: '' },
    { id: 2, start: 7, end: 12, speaker: 'man1', kind: 'speech', notes: '' },
    { id: 3, start: 13, end: 14, speaker: 'man1', kind: 'nonverbal', notes: '' },
    { id: 4, start: 15, end: 18, speaker: 'man1', kind: 'speech', notes: 'shouting' },
  ];

  it('drops overlapping, nonverbal, and agitated lines', () => {
    expect([...overlappingIds(segs)].sort()).toEqual([0, 1]);
    const usable = usableSegments(segs, 'man1');
    expect(usable.map((s) => s.id)).toEqual([2]);
  });

  it('flags shouting in notes or delivery', () => {
    expect(isAgitated({ id: 1, start: 0, end: 1, speaker: 'a', delivery: 'whispering aside' })).toBe(true);
    expect(isAgitated({ id: 1, start: 0, end: 1, speaker: 'a', notes: 'urgent, hurried' })).toBe(false);
  });

  it('proposes clone at 10s of usable speech', () => {
    expect(shouldClone(9.9)).toBe(false);
    expect(shouldClone(10)).toBe(true);
  });

  it('prefers quieter background energy and does not repeat ids', () => {
    const usable = [
      { id: 2, start: 0, end: 3, speaker: 'man1' },
      { id: 7, start: 3, end: 9, speaker: 'man1' },
      { id: 4, start: 9, end: 13, speaker: 'man1' },
    ];
    const energy = new Map([
      [2, -12],
      [7, -28],
      [4, -20],
    ]);
    expect(selectCloneSampleIds(usable, energy, 10)).toEqual([7, 4]);
  });
});

describe('speaking rate', () => {
  it('counts English words and syllables', () => {
    expect(countWords('Ah, Siu Fa, Siu Fa.')).toBe(5);
    expect(countSyllables('Hello brother')).toBeGreaterThanOrEqual(4);
  });

  it('derives words per second from takes', () => {
    const rate = speakingRateFromTakes([{ text: 'one two three four five', seconds: 2 }]);
    expect(rate?.wordsPerSecond).toBe(2.5);
    expect(targetWordCount(3.12, 2.5)).toBe(7);
  });

  it('sets WebSocket rate toward 2.6 words/s without compounding', () => {
    expect(ttsRateTowardTarget(1.82)).toBe(1.429);
    expect(ttsRateTowardTarget(2.6, 1.429)).toBe(1.429);
    expect(ttsRateTowardTarget(0.4)).toBe(2);
    expect(ttsRateTowardTarget(0)).toBe(1);
  });
});
