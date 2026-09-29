import { describe, expect, it } from 'vitest';
import {
  applyPyannoteVoiceGroups,
  reviewUiRowsToCsv,
  speakerPalette,
  splitRowAtTime,
  type ReviewUiRow,
} from '../src/core/review-ui-rows.js';
import { childrenForSegment, splitParentIds } from '../src/core/resegment.js';

function row(partial: Partial<ReviewUiRow> & Pick<ReviewUiRow, 'id' | 'parent_id' | 'start' | 'end'>): ReviewUiRow {
  return {
    text_original: 'abcdefgh',
    text_parent: 'abcdefgh',
    text_source: 'filetrans-words',
    pyannote_speaker: 'SPEAKER_02',
    speaker: 'cluster_9',
    ecapa_cluster: '',
    diarized_speaker: 'speaker_1',
    kind: 'speech',
    flag: '',
    notes: '',
    mode: '',
    voices: '',
    split: false,
    ...partial,
  };
}

describe('applyPyannoteVoiceGroups', () => {
  it('sets speaker to the pyannote label and keeps the ECAPA cluster', () => {
    const [out] = applyPyannoteVoiceGroups([row({ id: '90', parent_id: 90, start: 1, end: 2 })]);
    expect(out?.speaker).toBe('SPEAKER_02');
    expect(out?.ecapa_cluster).toBe('cluster_9');
  });

  it('does not wipe an existing ecapa_cluster when speaker is already a pyannote label', () => {
    const [out] = applyPyannoteVoiceGroups([
      row({
        id: '90',
        parent_id: 90,
        start: 1,
        end: 2,
        speaker: 'SPEAKER_02',
        ecapa_cluster: 'cluster_9',
      }),
    ]);
    expect(out?.speaker).toBe('SPEAKER_02');
    expect(out?.ecapa_cluster).toBe('cluster_9');
  });
});

describe('splitRowAtTime', () => {
  const words = new Map([
    [
      60,
      [
        { start: 414.95, end: 416.0, text: '乜鬼都冇' },
        { start: 416.2, end: 417.0, text: '嘅点话冇' },
        { start: 417.2, end: 419.0, text: '嘅点啊' },
        { start: 419.2, end: 421.0, text: '早唞' },
      ],
    ],
  ]);

  it('splits an unsplit parent into 60a/60b at the playhead', () => {
    const next = splitRowAtTime(
      [row({ id: '60', parent_id: 60, start: 414.95, end: 421.35, text_original: '乜鬼都冇嘅点话冇嘅点啊早唞', text_parent: '乜鬼都冇嘅点话冇嘅点啊早唞' })],
      '60',
      417.13,
      words,
    );
    expect(next.map((r) => r.id)).toEqual(['60a', '60b']);
    expect(next[0]?.end).toBe(417.13);
    expect(next[1]?.start).toBe(417.13);
    expect(next[0]?.text_original).toBe('乜鬼都冇嘅点话冇');
    expect(next[1]?.text_original).toBe('嘅点啊早唞');
    expect(next[0]?.text_parent).toBe('乜鬼都冇嘅点话冇嘅点啊早唞');
    expect(next.every((r) => r.split)).toBe(true);
  });

  it('reletters existing children when a child is split again', () => {
    const next = splitRowAtTime(
      [
        row({ id: '60a', parent_id: 60, start: 414.95, end: 417.13, split: true, text_original: '乜鬼都冇嘅点话冇', text_parent: 'full' }),
        row({ id: '60b', parent_id: 60, start: 417.13, end: 421.35, split: true, text_original: '嘅点啊早唞', text_parent: 'full' }),
      ],
      '60a',
      416.1,
      words,
    );
    expect(next.map((r) => r.id)).toEqual(['60a', '60b', '60c']);
    expect(next.map((r) => r.start)).toEqual([414.95, 416.1, 417.13]);
  });

  it('rejects a playhead outside the row', () => {
    expect(() =>
      splitRowAtTime([row({ id: '90', parent_id: 90, start: 10, end: 12 })], '90', 9.5, new Map()),
    ).toThrow(/not inside/);
  });
});

describe('reviewUiRowsToCsv', () => {
  it('writes child ids and pyannote speakers', () => {
    const csv = reviewUiRowsToCsv([
      row({ id: '60a', parent_id: 60, start: 1, end: 2, speaker: 'SPEAKER_00', split: true }),
    ]);
    expect(csv).toContain('60a,1.000,2.000,SPEAKER_00');
  });
});

describe('speakerPalette', () => {
  it('lists pyannote labels first in numeric order', () => {
    expect(
      speakerPalette([
        { speaker: 'Actor A' },
        { speaker: 'SPEAKER_02' },
        { speaker: 'SPEAKER_00' },
      ]),
    ).toEqual(['SPEAKER_00', 'SPEAKER_02', 'Actor A']);
  });
});

describe('splitParentIds min portion', () => {
  it('counts extra parents at 0.4s versus 0.7s on a synthetic line', () => {
    const segs = [{ id: 1, start: 0, end: 2, text_original: 'ab' }];
    const turns = [
      { start: 0, end: 1.55, speaker: 'SPEAKER_00' },
      { start: 1.55, end: 2, speaker: 'SPEAKER_01' },
    ];
    const words = new Map<number, []>();
    expect(splitParentIds(segs, turns, words, 0.7)).toEqual([]);
    expect(splitParentIds(segs, turns, words, 0.4)).toEqual([1]);
    expect(childrenForSegment(segs[0]!, turns, [], 0.4)).toHaveLength(2);
  });
});
