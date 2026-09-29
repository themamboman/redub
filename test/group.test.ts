import { describe, expect, it } from 'vitest';
import { parseKind } from '../src/core/nonverbal.js';
import {
  flagOverlappingRepeatedText,
  groupSynthLayout,
  isPassThrough,
  looksLikeChant,
  parseGroupMode,
  parseVoiceList,
  resolveGroupVoices,
  textsMatchForChant,
} from '../src/core/group.js';
import { isVoiceSampleExcluded, usableSegments } from '../src/core/voice-plan.js';

describe('group kind parsing', () => {
  it('accepts group and chant aliases without treating group-synth as speech', () => {
    expect(parseKind('group')).toBe('group');
    expect(parseKind('chant')).toBe('group');
    expect(parseKind('group-synth')).toBe('group');
    expect(parseGroupMode('group-synth')).toBe('group-synth');
    expect(parseGroupMode('', 'group-synth')).toBe('group-synth');
    expect(parseGroupMode('')).toBe('');
  });

  it('passes group through unless mode is group-synth', () => {
    expect(isPassThrough({ kind: 'group' })).toBe(true);
    expect(isPassThrough({ kind: 'group', mode: 'group-synth' })).toBe(false);
    expect(isPassThrough({ kind: 'nonverbal' })).toBe(true);
  });
});

describe('group detection', () => {
  it('flags the same ASR text on two overlapping speakers', () => {
    const flags = flagOverlappingRepeatedText([
      { id: 1, start: 1, end: 2, text_original: '加油加油', speaker: 'speaker_0' },
      { id: 2, start: 1.1, end: 2.1, text_original: '加油加油！', speaker: 'speaker_1' },
      { id: 3, start: 5, end: 6, text_original: '你好', speaker: 'speaker_0' },
    ]);
    expect(flags.map((f) => f.id).sort()).toEqual([1, 2]);
    expect(flags[0]!.flag).toMatch(/overlapping-text/);
  });

  it('does not flag different text that merely overlaps', () => {
    const flags = flagOverlappingRepeatedText([
      { id: 1, start: 1, end: 2, text_original: '走开', speaker: 'speaker_0' },
      { id: 2, start: 1.1, end: 2, text_original: '你看那边', speaker: 'speaker_1' },
    ]);
    expect(flags).toEqual([]);
  });

  it('recognizes chant-like repetition', () => {
    expect(looksLikeChant('加油加油')).toBe(true);
    expect(looksLikeChant('我魔教教规，替天行动者杀杀，走政府邪者杀杀，普度众生者杀杀，亦我魔教者杀杀。')).toBe(true);
    expect(textsMatchForChant('好！好！', '好好')).toBe(true);
    expect(looksLikeChant('小花一个人在这儿')).toBe(false);
  });
});

describe('group-synth voices', () => {
  it('pads a short list to 3–5 presets and clamps a long list', () => {
    expect(resolveGroupVoices('Ethan,Serena')).toHaveLength(4);
    expect(resolveGroupVoices(['Ethan', 'Serena', 'Kai'])).toEqual(['Ethan', 'Serena', 'Kai']);
    expect(resolveGroupVoices('A,B,C,D,E,F')).toHaveLength(5);
    expect(parseVoiceList('Ethan, Serena, Ethan')).toEqual(['Ethan', 'Serena']);
  });

  it('keeps delays in 20–60ms and tempos near 1', () => {
    const layout = groupSynthLayout(6, resolveGroupVoices(undefined));
    expect(layout.length).toBeGreaterThanOrEqual(3);
    expect(layout.length).toBeLessThanOrEqual(5);
    for (const layer of layout) {
      expect(layer.delayMs).toBeGreaterThanOrEqual(20);
      expect(layer.delayMs).toBeLessThanOrEqual(60);
      expect(layer.tempo).toBeGreaterThanOrEqual(0.98);
      expect(layer.tempo).toBeLessThanOrEqual(1.02);
    }
  });
});

describe('clone sample exclusion', () => {
  it('drops group lines from usable clone speech', () => {
    const segs = [
      { id: 0, start: 0, end: 4, speaker: 'man1', kind: 'speech', notes: '' },
      { id: 1, start: 8, end: 10, speaker: 'man1', kind: 'group', notes: '' },
    ];
    expect(isVoiceSampleExcluded(segs[1]!)).toBe(true);
    expect(usableSegments(segs, 'man1').map((s) => s.id)).toEqual([0]);
  });
});
