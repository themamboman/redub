import { describe, expect, it } from 'vitest';
import {
  classifyKind,
  isNonverbalText,
  mergeSpans,
  parseKind,
  uncoveredSpans,
} from '../src/core/nonverbal.js';

describe('isNonverbalText', () => {
  it('flags CJK particles and laughter', () => {
    expect(isNonverbalText('啊', 0.4)).toBe(true);
    expect(isNonverbalText('呀！', 0.3)).toBe(true);
    expect(isNonverbalText('哈哈哈哈', 0.8)).toBe(true);
    expect(isNonverbalText('嘿', 0.2)).toBe(true);
    expect(isNonverbalText('喝！', 0.3)).toBe(true);
  });

  it('flags English interjections', () => {
    expect(isNonverbalText('ah!', 0.3)).toBe(true);
    expect(isNonverbalText('ugh', 0.4)).toBe(true);
    expect(isNonverbalText('hahaha', 0.7)).toBe(true);
    expect(isNonverbalText('kiai', 0.4)).toBe(true);
  });

  it('keeps real dialogue', () => {
    expect(isNonverbalText('你食咗飯未呀？', 1.8)).toBe(false);
    expect(isNonverbalText('Get back!', 0.9)).toBe(false);
    expect(isNonverbalText('啊，你看那边', 1.5)).toBe(false);
  });

  it('treats empty or punctuation-only as nonverbal', () => {
    expect(isNonverbalText('   ', 0.2)).toBe(true);
    expect(isNonverbalText('…', 0.2)).toBe(true);
  });
});

describe('classifyKind / parseKind', () => {
  it('round-trips review CSV overrides', () => {
    expect(parseKind('nonverbal')).toBe('nonverbal');
    expect(parseKind('non-verbal')).toBe('nonverbal');
    expect(parseKind('group')).toBe('group');
    expect(parseKind('')).toBe('speech');
  });

  it('classifies from text and duration', () => {
    expect(classifyKind('啊', 0.3)).toBe('nonverbal');
    expect(classifyKind('Stand down.', 1.2)).toBe('speech');
  });
});

describe('span helpers', () => {
  it('merges adjacent gaps', () => {
    expect(mergeSpans([{ start: 1, end: 1.2 }, { start: 1.22, end: 1.5 }], 0.15, 0.05)).toEqual([
      { start: 1, end: 1.5 },
    ]);
  });

  it('finds uncovered regions', () => {
    expect(uncoveredSpans(5, [{ start: 1, end: 2 }, { start: 3, end: 4 }])).toEqual([
      { start: 0, end: 1 },
      { start: 2, end: 3 },
      { start: 4, end: 5 },
    ]);
  });
});
