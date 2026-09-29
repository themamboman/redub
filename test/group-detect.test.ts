import { describe, expect, it } from 'vitest';
import {
  analyzeChoralPcm,
  interleaveStereo,
  tone,
} from '../src/core/choral-audio.js';
import {
  assignExchangeRoles,
  assignGroupRole,
  combineGroupScore,
  flagCallResponseStructure,
  formatLikelyGroupFlag,
  parseLikelyGroupFlag,
  trimmedSpan,
  FLAG_MIN_SCORE,
} from '../src/core/group-detect.js';
import { emptyChoralFeatures } from '../src/core/choral-audio.js';

describe('choral audio features', () => {
  it('sees one F0 on a pure tone and two on a stacked pair', () => {
    const solo = interleaveStereo(tone(220, 0.6), tone(220, 0.6));
    const choirL = mix(tone(180, 0.6, 16000, 0.25), tone(255, 0.6, 16000, 0.25));
    const choirR = mix(tone(190, 0.6, 16000, 0.25), tone(270, 0.6, 16000, 0.22));
    const choir = interleaveStereo(choirL, choirR);
    const a = analyzeChoralPcm(solo, 2);
    const b = analyzeChoralPcm(choir, 2);
    expect(a.multiF0Ratio).toBeLessThan(b.multiF0Ratio);
    expect(b.stereoDecorrelation).toBeGreaterThan(a.stereoDecorrelation);
  });

  it('uses a sliding F0 window so a pitch glide is narrower than stacked voices', () => {
    const glide = interleaveStereo(chirp(180, 320, 0.8), chirp(180, 320, 0.8));
    const choirL = mix(tone(180, 0.8, 16000, 0.25), tone(255, 0.8, 16000, 0.25));
    const choirR = mix(tone(190, 0.8, 16000, 0.25), tone(270, 0.8, 16000, 0.22));
    const choir = interleaveStereo(choirL, choirR);
    const g = analyzeChoralPcm(glide, 2);
    const c = analyzeChoralPcm(choir, 2);
    expect(g.f0SpreadSemitones).toBeLessThan(g.f0SpreadGlobalSemitones);
    expect(g.f0SpreadSemitones).toBeLessThan(c.f0SpreadSemitones);
  });
});

function mix(a: Float32Array, b: Float32Array): Float32Array {
  const n = Math.min(a.length, b.length);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = a[i]! + b[i]!;
  return out;
}

function chirp(f0: number, f1: number, seconds: number, sr = 16000, amp = 0.3): Float32Array {
  const n = Math.floor(seconds * sr);
  const out = new Float32Array(n);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const f = f0 + (f1 - f0) * (i / Math.max(1, n - 1));
    phase += (2 * Math.PI * f) / sr;
    out[i] = amp * Math.sin(phase);
  }
  return out;
}

describe('group score combine', () => {
  it('formats likely-group score, role, and reasons without changing kind', () => {
    const flag = formatLikelyGroupFlag(72, ['chant-like', 'multi-f0', 'llm-oath'], 'crowd');
    expect(flag).toBe('likely-group score=72 role=crowd reasons=chant-like,multi-f0,llm-oath');
    expect(parseLikelyGroupFlag(flag)).toEqual({
      score: 72,
      reasons: ['chant-like', 'multi-f0', 'llm-oath'],
      role: 'crowd',
    });
    expect(parseLikelyGroupFlag('likely-group score=40 reasons=chant-like')).toEqual({
      score: 40,
      reasons: ['chant-like'],
      role: undefined,
    });
  });

  it('flags a chant-like overlapping line above the cutoff', () => {
    const hit = combineGroupScore({
      overlapping: true,
      chantLike: true,
      lowConfidenceLoud: false,
      audio: { ...emptyChoralFeatures(), multiF0Ratio: 0.4, f0SpreadSemitones: 3 },
      llm: { match: true, reason: 'oath' },
    });
    expect(hit.score).toBeGreaterThanOrEqual(FLAG_MIN_SCORE);
    expect(hit.reasons).toContain('chant-like');
    expect(hit.reasons.some((r) => r.startsWith('llm-'))).toBe(true);
  });

  it('leaves ordinary dialogue below the cutoff', () => {
    const miss = combineGroupScore({
      overlapping: false,
      chantLike: false,
      lowConfidenceLoud: false,
      audio: emptyChoralFeatures(),
    });
    expect(miss.score).toBeLessThan(FLAG_MIN_SCORE);
  });

  it('does not flag chant-like text without audio or LLM support', () => {
    const miss = combineGroupScore({
      overlapping: false,
      chantLike: true,
      lowConfidenceLoud: false,
      audio: { ...emptyChoralFeatures(), multiF0Ratio: 0.2, f0SpreadSemitones: 3, onsetBlur: 0.55 },
    });
    expect(miss.score).toBeLessThan(FLAG_MIN_SCORE);
  });

  it('flags a tight leader-plus-refrain cluster as call-and-response', () => {
    const ids = flagCallResponseStructure([
      { id: 8, start: 32.51, end: 33.55, text_original: '我魔教教规，', speaker: 'speaker_3' },
      { id: 11, start: 33.75, end: 34.63, text_original: '替天行道者', speaker: 'speaker_3' },
      { id: 12, start: 34.63, end: 35.39, text_original: '杀杀，', speaker: 'speaker_3' },
    ]);
    expect([...ids].sort((a, b) => a - b)).toEqual([8, 11, 12]);
    const boosted = combineGroupScore({
      overlapping: false,
      chantLike: false,
      callResponseStructure: true,
      lowConfidenceLoud: false,
      audio: { ...emptyChoralFeatures(), onsetBlur: 0.9, spectralFlatness: 0.42 },
    });
    expect(boosted.score).toBeGreaterThanOrEqual(FLAG_MIN_SCORE);
  });

  it('does not treat adjacent ordinary lines as call-and-response', () => {
    const ids = flagCallResponseStructure([
      { id: 2, start: 13.37, end: 14.61, text_original: '啊，小花小花。', speaker: 'man1' },
      { id: 3, start: 14.85, end: 17.85, text_original: '他还只是个孩子，造孽呀。', speaker: 'woman' },
    ]);
    expect(ids.size).toBe(0);
  });

  it('scores stacked voices above a solo line', () => {
    const solo = combineGroupScore({
      overlapping: false,
      chantLike: false,
      lowConfidenceLoud: false,
      audio: {
        ...emptyChoralFeatures(),
        multiF0Ratio: 0.3,
        f0SpreadSemitones: 3.2,
        onsetBlur: 0.5,
        spectralFlatness: 0.25,
      },
    });
    const choir = combineGroupScore({
      overlapping: false,
      chantLike: true,
      lowConfidenceLoud: false,
      audio: {
        ...emptyChoralFeatures(),
        multiF0Ratio: 0.9,
        f0SpreadSemitones: 7.2,
        onsetBlur: 0.88,
        spectralFlatness: 0.47,
      },
    });
    expect(solo.score).toBeLessThan(FLAG_MIN_SCORE);
    expect(choir.score).toBeGreaterThanOrEqual(FLAG_MIN_SCORE);
  });

  it('assigns crowd outside an exchange when multiplicity fires', () => {
    expect(
      assignGroupRole({
        reasons: ['multi-f0', 'f0-spread'],
        score: 80,
      }),
    ).toBe('crowd');
    expect(
      assignGroupRole({
        reasons: ['onset-blur', 'spectral-smear'],
        score: 50,
      }),
    ).toBeUndefined();
  });

  it('assigns exchange roles from refrain text, not weak f0-spread on leaders', () => {
    const cluster = [
      { id: 8, start: 32.51, end: 33.55, text_original: '我魔教教规，', speaker: 'speaker_3' },
      { id: 11, start: 33.75, end: 34.63, text_original: '替天行道者', speaker: 'speaker_3' },
      { id: 12, start: 34.63, end: 35.39, text_original: '杀杀，', speaker: 'speaker_3' },
      { id: 17, start: 39.63, end: 40.75, text_original: '逆我魔教者', speaker: 'speaker_3' },
      { id: 18, start: 40.75, end: 41.83, text_original: '杀杀。', speaker: 'speaker_3' },
    ];
    const audio = new Map([
      [8, { ...emptyChoralFeatures(), f0SpreadSemitones: 3.3, multiF0Ratio: 0.5 }],
      [11, { ...emptyChoralFeatures(), f0SpreadSemitones: 3.4, multiF0Ratio: 0.3 }],
      [12, { ...emptyChoralFeatures(), f0SpreadSemitones: 6.5, multiF0Ratio: 0.86 }],
      [17, { ...emptyChoralFeatures(), f0SpreadSemitones: 5.15, multiF0Ratio: 0.44 }],
      [18, { ...emptyChoralFeatures(), f0SpreadSemitones: 8.0, multiF0Ratio: 0.98 }],
    ]);
    const scores = new Map([
      [8, 82],
      [11, 82],
      [12, 100],
      [17, 87],
      [18, 100],
    ]);
    const roles = assignExchangeRoles(cluster, audio, scores);
    expect(roles.get(12)).toBe('crowd');
    expect(roles.get(18)).toBe('crowd');
    expect(roles.get(8)).toBe('leader');
    expect(roles.get(11)).toBe('leader');
    expect(roles.get(17)).toBe('leader');
  });

  it('promotes a non-refrain row to crowd only when multiplicity beats the refrain', () => {
    const cluster = [
      { id: 1, start: 0, end: 1, text_original: '替天行道者', speaker: 'a' },
      { id: 2, start: 1, end: 1.8, text_original: '杀杀', speaker: 'a' },
      { id: 3, start: 1.8, end: 2.6, text_original: '杀杀', speaker: 'a' },
    ];
    const audio = new Map([
      [1, { ...emptyChoralFeatures(), f0SpreadSemitones: 8, multiF0Ratio: 0.85 }],
      [2, { ...emptyChoralFeatures(), f0SpreadSemitones: 6.5, multiF0Ratio: 0.86 }],
      [3, { ...emptyChoralFeatures(), f0SpreadSemitones: 7, multiF0Ratio: 0.9 }],
    ]);
    const scores = new Map([
      [1, 90],
      [2, 90],
      [3, 90],
    ]);
    expect(assignExchangeRoles(cluster, audio, scores).get(1)).toBe('crowd');
  });

  it('trims 150ms from each end of a long enough span', () => {
    expect(trimmedSpan({ start: 32.51, end: 33.55 })).toEqual({ start: 32.66, end: 33.4 });
  });
});
