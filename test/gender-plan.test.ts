import { describe, expect, it } from 'vitest';
import {
  assignGenderPresets,
  FEMALE_PRESETS,
  MALE_PRESETS,
  planByGender,
  type GenderReading,
  type GenderSegment,
} from '../src/core/gender-plan.js';

function seg(id: number, speaker: string, seconds = 2, kind = 'speech'): GenderSegment {
  return { id, speaker, start: id * 10, end: id * 10 + seconds, kind };
}

function read(id: number, label: GenderReading['label'], pFemale?: number): GenderReading {
  return { id, label, pFemale: pFemale ?? (label === 'female' ? 0.9 : label === 'male' ? 0.1 : null) };
}

describe('planByGender', () => {
  it('keeps a consistent speaker whole and lets unclassified lines inherit', () => {
    const segments = [seg(0, 'A'), seg(1, 'A'), seg(2, 'A'), seg(3, 'A', 0.5)];
    const plan = planByGender(segments, [read(0, 'female'), read(1, 'female'), read(2, 'female'), read(3, null)]);
    expect(plan.speakers[0]).toMatchObject({ speaker: 'A', female: 3, male: 0, inherited: 1, split: false });
    expect(plan.segments.get(3)).toEqual({ speaker: 'A', gender: 'female', inherited: true });
    expect(plan.groups.map((g) => g.speaker)).toEqual(['A']);
  });

  it('splits a speaker whose minority gender exceeds 15%', () => {
    const segments = [0, 1, 2, 3, 4, 5].map((i) => seg(i, 'S'));
    const readings = [read(0, 'male'), read(1, 'male'), read(2, 'male'), read(3, 'male'), read(4, 'female'), read(5, null)];
    const plan = planByGender(segments, readings);
    expect(plan.speakers[0]).toMatchObject({ majority: 'male', split: true });
    expect(plan.segments.get(4)?.speaker).toBe('S_f');
    expect(plan.segments.get(0)?.speaker).toBe('S_m');
    // id 5 sits 8 s after the female id 4, its nearest labelled neighbour.
    expect(plan.segments.get(5)).toEqual({ speaker: 'S_f', gender: 'female', inherited: true });
  });

  it('does not split at or below the threshold; unsure minority lines take the majority', () => {
    const segments = Array.from({ length: 20 }, (_, i) => seg(i, 'S'));
    const readings = segments.map((s) => (s.id < 3 ? read(s.id, 'female', 0.75) : read(s.id, 'male', 0.25)));
    const plan = planByGender(segments, readings);
    expect(plan.speakers[0]!.minorityShare).toBeCloseTo(0.15);
    expect(plan.speakers[0]!.split).toBe(false);
    expect(plan.segments.get(0)).toMatchObject({ speaker: 'S', gender: 'male', inherited: false });
    expect(plan.groups.map((g) => g.speaker)).toEqual(['S']);
  });

  it('moves a confident minority line in an unsplit group to a sub-speaker', () => {
    const segments = Array.from({ length: 20 }, (_, i) => seg(i, 'S'));
    const readings = segments.map((s) => (s.id === 7 ? read(7, 'female', 0.95) : read(s.id, 'male', 0.05)));
    const plan = planByGender(segments, readings);
    expect(plan.speakers[0]!.split).toBe(false);
    expect(plan.segments.get(7)).toEqual({ speaker: 'S_f', gender: 'female', inherited: false });
    expect(plan.segments.get(6)).toMatchObject({ speaker: 'S', gender: 'male' });
    expect(plan.groups.find((g) => g.speaker === 'S_f')).toMatchObject({ parent: 'S', gender: 'female', lines: 1 });
  });

  it('falls back to the majority when no labelled line is within 10 s', () => {
    const segments = [seg(0, 'S'), seg(1, 'S'), seg(2, 'S'), { id: 3, speaker: 'S', start: 24, end: 24.5 }, seg(9, 'S')];
    const readings = [read(0, 'male'), read(1, 'male'), read(2, 'male'), read(3, null), read(9, 'female')];
    const near = planByGender(segments, readings);
    expect(near.segments.get(3)).toMatchObject({ gender: 'male', inherited: true });

    const far = [seg(0, 'T'), seg(1, 'T'), { id: 5, speaker: 'T', start: 50, end: 50.5 }];
    const plan = planByGender(far, [read(0, 'female'), read(1, 'female'), read(5, null)]);
    expect(plan.segments.get(5)).toEqual({ speaker: 'T', gender: 'female', inherited: true });
  });

  it('ignores labels on nonverbal lines when counting', () => {
    const segments = [seg(0, 'N'), seg(1, 'N', 2, 'nonverbal'), seg(2, 'N', 2, 'nonverbal')];
    const plan = planByGender(segments, [read(0, 'male'), read(1, 'female'), read(2, 'female')]);
    expect(plan.speakers[0]).toMatchObject({ male: 1, female: 0, split: false });
    expect(plan.segments.get(1)).toMatchObject({ speaker: 'N', gender: 'male', inherited: true });
  });
});

describe('assignGenderPresets', () => {
  it('gives distinct voices by gender, largest first, cycling when exhausted', () => {
    const groups = [
      { speaker: 'small_m', parent: 'small', gender: 'male' as const, lines: 1, seconds: 5 },
      { speaker: 'big_m', parent: 'big', gender: 'male' as const, lines: 9, seconds: 500 },
      { speaker: 'big_f', parent: 'big', gender: 'female' as const, lines: 3, seconds: 90 },
      ...Array.from({ length: MALE_PRESETS.length }, (_, i) => ({
        speaker: `extra${i}`,
        parent: `extra${i}`,
        gender: 'male' as const,
        lines: 1,
        seconds: 1,
      })),
    ];
    const voices = assignGenderPresets(groups);
    expect(voices.get('big_m')).toBe(MALE_PRESETS[0]);
    expect(voices.get('small_m')).toBe(MALE_PRESETS[1]);
    expect(voices.get('big_f')).toBe(FEMALE_PRESETS[0]);
    const males = [...voices.entries()].filter(([k]) => k !== 'big_f').map(([, v]) => v);
    expect(new Set(males.slice(0, MALE_PRESETS.length)).size).toBe(MALE_PRESETS.length);
    expect(males.every((v) => (MALE_PRESETS as readonly string[]).includes(v))).toBe(true);
  });
});
