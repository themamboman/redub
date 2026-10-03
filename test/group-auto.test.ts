import { describe, expect, it } from 'vitest';
import { emptyChoralFeatures } from '../src/core/choral-audio.js';
import {
  decideAutoChildren,
  mergeAutoGroupRows,
  qualifiesForAutoGroup,
  type CsvRow,
} from '../src/core/group-auto.js';
import type { GroupScoreRow } from '../src/core/group-detect.js';

function score(id: number, value: number, audioPoints: number, role: string): GroupScoreRow {
  return {
    id,
    start: id,
    end: id + 9,
    text: '',
    score: value,
    audioPoints,
    textPoints: value - audioPoints,
    reasons: [],
    flag: `likely-group score=${value} role=${role} reasons=chant-like`,
    audio: emptyChoralFeatures(),
  };
}

function child(id: string, value: number, role: string, voices = '', repeatOf = ''): CsvRow {
  return {
    parent_id: id.replace(/[a-z]$/, ''),
    id,
    start: '0',
    end: '1',
    speaker: 'speaker_0',
    kind: role === 'crowd' ? 'group' : 'speech',
    flag: `likely-group score=${value} role=${role} reasons=call-response-structure`,
    mode: role === 'crowd' ? 'group-synth' : '',
    voices,
    text_original: role === 'crowd' ? '杀杀' : '替天行道者',
    notes: '',
    repeat_of: repeatOf,
  };
}

function reviewRow(id: number): CsvRow {
  return {
    id: String(id),
    start: String(id),
    end: String(id + 9),
    speaker: 'speaker_0',
    kind: 'speech',
    flag: '',
    mode: '',
    voices: '',
    text_original: `line ${id}`,
    notes: '',
    repeat_of: '',
  };
}

describe('qualifiesForAutoGroup', () => {
  it('accepts the zufilm cult chant (87, 27 audio points, crowd)', () => {
    expect(qualifiesForAutoGroup(score(130, 87, 27, 'crowd'))).toBe(true);
  });

  it('rejects text-only 60s, which were all single speakers in zufilm', () => {
    expect(qualifiesForAutoGroup(score(90, 60, 0, 'crowd'))).toBe(false);
  });

  it('rejects a high text score with no audio evidence', () => {
    expect(qualifiesForAutoGroup(score(5, 95, 0, 'crowd'))).toBe(false);
  });

  it('rejects leaders however strong', () => {
    expect(qualifiesForAutoGroup(score(6, 99, 40, 'leader'))).toBe(false);
  });

  it('reads role from the score row when present', () => {
    expect(qualifiesForAutoGroup({ ...score(7, 80, 25, 'leader'), role: 'crowd' })).toBe(true);
  });
});

describe('decideAutoChildren', () => {
  it('keeps leaders as speech and only high-scoring crowd children as group-synth', () => {
    const out = decideAutoChildren([
      child('130a', 47, 'leader'),
      child('130c', 96, 'crowd', 'Ethan,Kai,Moon'),
      child('90b', 67, 'crowd', 'Ethan,Kai,Moon'),
    ]);
    expect(out.map((c) => [c.id, c.kind, c.mode])).toEqual([
      ['130a', 'speech', ''],
      ['130c', 'group', 'group-synth'],
      ['90b', 'speech', ''],
    ]);
    expect(out[2]!.voices).toBe('');
  });

  it('gives refrain repeats the same voices as the first crowd row', () => {
    const out = decideAutoChildren([
      child('130c', 96, 'crowd', 'Ethan,Kai,Moon'),
      child('130e', 100, 'crowd', '', '130c'),
    ]);
    expect(out[1]!.voices).toBe('Ethan,Kai,Moon');
    expect(out[1]!.repeat_of).toBe('130c');
  });
});

describe('mergeAutoGroupRows', () => {
  const scores = [score(14, 60, 0, 'crowd'), score(130, 87, 27, 'crowd')];
  const splits = [
    child('14a', 35, 'leader'),
    child('14b', 67, 'crowd'),
    child('130a', 47, 'leader'),
    child('130c', 96, 'crowd', 'Ethan,Kai,Moon'),
    child('130e', 100, 'crowd', '', '130c'),
  ];

  it('replaces only the qualifying parent with its children', () => {
    const { rows, decisions } = mergeAutoGroupRows(
      [reviewRow(14), reviewRow(129), reviewRow(130), reviewRow(131)],
      splits,
      scores,
    );
    expect(rows.map((r) => r.id)).toEqual(['14', '129', '130a', '130c', '130e', '131']);
    expect(rows.find((r) => r.id === '14')!.kind).toBe('speech');
    expect(rows.every((r) => !('parent_id' in r))).toBe(true);
    expect(decisions).toHaveLength(1);
    expect(decisions[0]).toMatchObject({ parentId: 130, split: true });
    expect(decisions[0]!.rows.filter((r) => r.kind === 'group').map((r) => r.id)).toEqual([
      '130c',
      '130e',
    ]);
  });

  it('turns a qualifying parent without split rows into one group-synth row', () => {
    const { rows, decisions } = mergeAutoGroupRows(
      [reviewRow(200)],
      [],
      [score(200, 90, 30, 'crowd')],
    );
    expect(rows).toEqual([{ ...reviewRow(200), kind: 'group', mode: 'group-synth' }]);
    expect(decisions[0]).toMatchObject({ parentId: 200, split: false });
  });

  it('does not split again once the first child has taken over the parent id', () => {
    const firstChild = { ...reviewRow(130), end: '131.040' };
    const { rows, decisions } = mergeAutoGroupRows([firstChild], splits, scores);
    expect(rows).toEqual([firstChild]);
    expect(decisions).toEqual([]);
  });

  it('changes nothing when no row qualifies', () => {
    const input = [reviewRow(14), reviewRow(90)];
    const { rows, decisions } = mergeAutoGroupRows(input, splits, [score(14, 60, 0, 'crowd')]);
    expect(rows).toEqual(input);
    expect(decisions).toEqual([]);
  });
});
