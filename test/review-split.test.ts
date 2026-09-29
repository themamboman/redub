import { describe, expect, it } from 'vitest';
import { copyRepeatTranslations, overlaySpeakersFromSegments } from '../src/core/translated.js';
import {
  assembleReviewedSegments,
  assignChildIds,
  clusterCallResponseExchanges,
  fillRepeatOfInExchanges,
  parseReviewId,
  suggestSplitChildren,
  validateChildWindows,
  type ReviewDraft,
  type WordTiming,
} from '../src/core/review-split.js';
import { groupSynthLayout } from '../src/core/group.js';
import type { Segment } from '../src/schema/segments.js';

function parent(partial: Partial<Segment> & { id: number }): Segment {
  return {
    start: 32.51,
    end: 41.83,
    speaker: 'speaker_3',
    diarized_speaker: 'speaker_3',
    text_original: '我魔教教规，替天行动者杀杀',
    notes: '',
    kind: 'speech',
    flag: '',
    mode: '',
    voices: '',
    ...partial,
  };
}

const zu3Id8Words: WordTiming[] = [
  { start: 32.51, end: 32.75, text: '我' },
  { start: 32.75, end: 32.95, text: '魔' },
  { start: 32.95, end: 33.11, text: '教' },
  { start: 33.11, end: 33.31, text: '教' },
  { start: 33.31, end: 33.55, text: '规，' },
  { start: 33.75, end: 33.99, text: '替' },
  { start: 33.99, end: 34.15, text: '天' },
  { start: 34.15, end: 34.39, text: '行动' },
  { start: 34.39, end: 34.63, text: '者' },
  { start: 34.63, end: 35.07, text: '杀' },
  { start: 35.07, end: 35.39, text: '杀，' },
  { start: 35.59, end: 35.79, text: '走' },
  { start: 35.79, end: 36.07, text: '政府' },
  { start: 36.07, end: 36.23, text: '邪' },
  { start: 36.23, end: 36.55, text: '者' },
  { start: 36.55, end: 36.95, text: '杀' },
  { start: 36.95, end: 37.31, text: '杀，' },
  { start: 37.43, end: 37.63, text: '普' },
  { start: 37.63, end: 37.83, text: '度' },
  { start: 37.83, end: 38.11, text: '众生' },
  { start: 38.11, end: 38.47, text: '者' },
  { start: 38.47, end: 38.87, text: '杀' },
  { start: 38.87, end: 39.39, text: '杀，' },
  { start: 39.63, end: 39.83, text: '亦' },
  { start: 39.83, end: 39.99, text: '我' },
  { start: 39.99, end: 40.15, text: '魔' },
  { start: 40.15, end: 40.31, text: '教' },
  { start: 40.31, end: 40.75, text: '者' },
  { start: 40.75, end: 41.23, text: '杀' },
  { start: 41.23, end: 41.83, text: '杀。' },
];

describe('parseReviewId', () => {
  it('reads integer ids and letter suffixes', () => {
    expect(parseReviewId('8')).toEqual({ raw: '8', parent: 8 });
    expect(parseReviewId('8a')).toEqual({ raw: '8a', parent: 8, suffix: 'a' });
    expect(parseReviewId('8C')).toEqual({ raw: '8C', parent: 8, suffix: 'c' });
  });
});

describe('validateChildWindows', () => {
  const p = { id: 8, start: 32.51, end: 41.83 };

  it('rejects a window past the parent end', () => {
    expect(() =>
      validateChildWindows(p, [
        { csvId: '8a', start: 32.51, end: 36 },
        { csvId: '8b', start: 36, end: 42 },
      ]),
    ).toThrow(/outside parent/);
  });

  it('rejects overlapping children', () => {
    expect(() =>
      validateChildWindows(p, [
        { csvId: '8a', start: 32.51, end: 36 },
        { csvId: '8b', start: 35.5, end: 41.83 },
      ]),
    ).toThrow(/overlaps/);
  });

  it('allows touching boundaries inside the parent', () => {
    expect(() =>
      validateChildWindows(p, [
        { csvId: '8a', start: 32.51, end: 36 },
        { csvId: '8b', start: 36, end: 41.83 },
      ]),
    ).not.toThrow();
  });
});

describe('assignChildIds', () => {
  it('reuses the parent id for the first child', () => {
    expect(assignChildIds(8, 3, [0, 1, 2, 3, 4, 5, 6, 7, 8])).toEqual([8, 9, 10]);
  });
});

describe('suggestSplitChildren', () => {
  it('peels 杀杀 call-and-response off zu3 id 8 word timings', () => {
    const kids = suggestSplitChildren(
      {
        id: 8,
        start: 32.51,
        end: 41.83,
        speaker: 'speaker_3',
        text_original: '我魔教教规，替天行动者杀杀，走政府邪者杀杀，普度众生者杀杀，亦我魔教者杀杀。',
      },
      zu3Id8Words,
    );
    expect(kids.map((k) => `${k.csvId}:${k.kind}:${k.text_original}`)).toEqual([
      '8a:speech:我魔教教规，',
      '8b:speech:替天行动者',
      '8c:group:杀杀，',
      '8d:speech:走政府邪者',
      '8e:group:杀杀，',
      '8f:speech:普度众生者',
      '8g:group:杀杀，',
      '8h:speech:亦我魔教者',
      '8i:group:杀杀。',
    ]);
    expect(kids.filter((k) => k.kind === 'group').every((k) => k.flag.includes('role=crowd'))).toBe(
      true,
    );
    expect(kids.filter((k) => k.kind === 'speech').every((k) => k.flag.includes('role=leader'))).toBe(
      true,
    );
    expect(kids.filter((k) => k.kind === 'group').every((k) => k.voices === 'Ethan,Kai,Moon')).toBe(true);
    expect(kids.find((k) => k.csvId === '8c')?.repeatOfCsvId).toBeUndefined();
    expect(kids.filter((k) => k.csvId !== '8c' && k.kind === 'group').map((k) => k.repeatOfCsvId)).toEqual([
      '8c',
      '8c',
      '8c',
    ]);
  });
});

describe('assembleReviewedSegments', () => {
  it('replaces the parent, keeps diarized_speaker, and maps repeat_of labels', () => {
    const current = [
      parent({ id: 7, start: 30, end: 32, text_original: '先' }),
      parent({ id: 8 }),
    ];
    const drafts: ReviewDraft[] = [
      {
        csvId: '7',
        start: 30,
        end: 32,
        speaker: 'speaker_3',
        text_original: '先',
        notes: '',
        kind: 'speech',
        flag: '',
        mode: '',
        voices: '',
        repeatOfRaw: '',
      },
      {
        csvId: '8a',
        start: 32.51,
        end: 34.0,
        speaker: 'speaker_3',
        text_original: '替天行动者杀杀',
        notes: '',
        kind: 'speech',
        flag: '',
        mode: '',
        voices: '',
        repeatOfRaw: '',
      },
      {
        csvId: '8b',
        start: 34.0,
        end: 36.0,
        speaker: 'speaker_3',
        text_original: '替天行动者杀杀',
        notes: '',
        kind: 'group',
        flag: 'likely-group',
        mode: 'group-synth',
        voices: 'Ethan,Kai,Moon',
        repeatOfRaw: '8a',
      },
      {
        csvId: '8c',
        start: 36.0,
        end: 41.83,
        speaker: 'speaker_3',
        text_original: '走政府邪者杀杀',
        notes: '',
        kind: 'speech',
        flag: '',
        mode: '',
        voices: '',
        repeatOfRaw: '',
      },
    ];
    const { segments, splitParents, idMap } = assembleReviewedSegments(current, drafts);
    expect(splitParents).toEqual([8]);
    expect(idMap.get('8a')).toBe(8);
    expect(idMap.get('8b')).toBe(9);
    expect(segments.map((s) => s.id)).toEqual([7, 8, 9, 10]);
    expect(segments[2]).toMatchObject({
      id: 9,
      kind: 'group',
      mode: 'group-synth',
      voices: 'Ethan,Kai,Moon',
      diarized_speaker: 'speaker_3',
      repeat_of: 8,
    });
  });
});

describe('repeat_of translation reuse', () => {
  it('copies the leader English onto the group row', () => {
    const out = copyRepeatTranslations([
      {
        id: 8,
        start: 1,
        end: 2,
        speaker: 'speaker_3',
        text_original: '杀',
        notes: '',
        kind: 'speech',
        text_en: 'Kill them.',
        delivery: 'harsh',
        nonverbal: false,
      },
      {
        id: 9,
        start: 2,
        end: 3,
        speaker: 'speaker_3',
        text_original: '杀',
        notes: '',
        kind: 'group',
        mode: 'group-synth',
        voices: 'Ethan,Kai,Moon',
        repeat_of: 8,
        text_en: '',
        delivery: '',
        nonverbal: false,
      },
    ]);
    expect(out[1]).toMatchObject({ text_en: 'Kill them.', delivery: 'harsh', repeat_of: 8 });
  });
});

describe('overlay after a split', () => {
  it('drops vanished ids and clears English on a reused parent slot', () => {
    const translated = [
      {
        id: 8,
        start: 32.51,
        end: 41.83,
        speaker: 'speaker_3',
        text_original: 'long chant',
        notes: '',
        kind: 'speech' as const,
        text_en: 'old long english',
        delivery: 'chant',
        nonverbal: false,
      },
    ];
    const segments = [
      parent({ id: 8, start: 32.51, end: 33.55, text_original: '我魔教教规，' }),
      parent({ id: 9, start: 33.75, end: 34.63, text_original: '替天行动者' }),
    ];
    const out = overlaySpeakersFromSegments(translated, segments);
    expect(out).toHaveLength(1);
    expect(out[0]).toMatchObject({ id: 8, text_en: '', text_original: '我魔教教规，' });
  });
});

describe('groupSynthLayout tempo', () => {
  it('stays within ±2 percent', () => {
    for (let id = 0; id < 20; id++) {
      for (const layer of groupSynthLayout(id, ['Ethan', 'Kai', 'Moon'])) {
        expect(layer.delayMs).toBeGreaterThanOrEqual(20);
        expect(layer.delayMs).toBeLessThanOrEqual(60);
        expect(layer.tempo).toBeGreaterThanOrEqual(0.98);
        expect(layer.tempo).toBeLessThanOrEqual(1.02);
      }
    }
  });
});

describe('call-and-response exchange', () => {
  it('clusters the zu3 chant children and sets repeat_of on later 杀杀 rows', () => {
    const segs: Segment[] = [
      parent({ id: 7, start: 29.27, end: 31.75, text_original: '先', kind: 'speech' }),
      parent({ id: 8, start: 32.51, end: 33.55, text_original: '我魔教教规，', kind: 'speech' }),
      parent({ id: 11, start: 33.75, end: 34.63, text_original: '替天行道者', kind: 'speech' }),
      parent({
        id: 12,
        start: 34.63,
        end: 35.39,
        text_original: '杀杀，',
        kind: 'group',
        flag: 'likely-group call-response',
        mode: 'group-synth',
      }),
      parent({ id: 13, start: 35.59, end: 36.55, text_original: '正道驱邪者', kind: 'speech' }),
      parent({
        id: 14,
        start: 36.55,
        end: 37.31,
        text_original: '杀杀，',
        kind: 'group',
        flag: 'likely-group call-response',
        mode: 'group-synth',
      }),
      parent({ id: 9, start: 42.51, end: 42.83, text_original: '啊。', kind: 'nonverbal' }),
      parent({ id: 10, start: 42.95, end: 44.31, text_original: '仲有边啲人唔杀咧？', kind: 'speech' }),
    ];
    const exchanges = clusterCallResponseExchanges(segs);
    expect(exchanges).toHaveLength(1);
    expect(exchanges[0]!.map((s) => s.id)).toEqual([8, 11, 12, 13, 14]);
    const filled = fillRepeatOfInExchanges(segs);
    expect(filled.find((s) => s.id === 12)?.repeat_of).toBeUndefined();
    expect(filled.find((s) => s.id === 14)?.repeat_of).toBe(12);
  });
});
