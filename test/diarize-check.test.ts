import { describe, expect, it } from 'vitest';
import { LLM_GROUP_BATCH, LLM_GROUP_OVERLAP, overlappingBatches } from '../src/core/group-detect.js';
import { proposeSpeakerFromClusters } from '../src/core/cluster-speakers.js';
import type { Segment } from '../src/schema/segments.js';

function seg(id: number, speaker: string, start = id, extra: Partial<Segment> = {}): Segment {
  return {
    id,
    start,
    end: start + 2,
    text_original: `line ${id}`,
    speaker,
    diarized_speaker: speaker,
    notes: '',
    kind: 'speech',
    flag: '',
    mode: '',
    voices: '',
    ...extra,
  };
}

describe('overlappingBatches', () => {
  it('covers 121 lines in batches of 40 with 5 overlap', () => {
    const items = Array.from({ length: 121 }, (_, i) => i);
    const batches = overlappingBatches(items, 40, 5);
    expect(batches[0]).toHaveLength(40);
    expect(batches[0]![35]).toBe(35);
    expect(batches[1]![0]).toBe(35);
    expect(batches.at(-1)?.at(-1)).toBe(120);
    const seen = new Set(batches.flat());
    expect(seen.size).toBe(121);
  });

  it('covers 121 lines at the production batch size with overlap', () => {
    const items = Array.from({ length: 121 }, (_, i) => i);
    const batches = overlappingBatches(items, LLM_GROUP_BATCH, LLM_GROUP_OVERLAP);
    expect(batches[0]).toHaveLength(LLM_GROUP_BATCH);
    expect(batches[1]![0]).toBe(LLM_GROUP_BATCH - LLM_GROUP_OVERLAP);
    expect(batches.at(-1)?.at(-1)).toBe(120);
    const seen = new Set(batches.flat());
    expect(seen.size).toBe(121);
  });
});

describe('proposeSpeakerFromClusters', () => {
  it('splits an Alibaba speaker when two clusters each have a clear share', () => {
    const segments = [
      ...Array.from({ length: 6 }, (_, i) => seg(i, 'speaker_1')),
      ...Array.from({ length: 6 }, (_, i) => seg(10 + i, 'speaker_1')),
    ];
    const assignments = [
      ...Array.from({ length: 6 }, (_, i) => ({ id: i, cluster: 'cluster_0', alibaba: 'speaker_1' })),
      ...Array.from({ length: 6 }, (_, i) => ({
        id: 10 + i,
        cluster: 'cluster_1',
        alibaba: 'speaker_1',
      })),
    ];
    const { segments: next, splits } = proposeSpeakerFromClusters(segments, assignments);
    expect(splits[0]?.split).toBe(true);
    expect(next.filter((s) => s.speaker === 'cluster_0')).toHaveLength(6);
    expect(next.filter((s) => s.speaker === 'cluster_1')).toHaveLength(6);
    expect(next.every((s) => s.diarized_speaker === 'speaker_1')).toBe(true);
  });

  it('does not split on a one-line embedding fragment', () => {
    const segments = Array.from({ length: 10 }, (_, i) => seg(i, 'speaker_0'));
    const assignments = [
      ...Array.from({ length: 9 }, (_, i) => ({ id: i, cluster: 'cluster_0', alibaba: 'speaker_0' })),
      { id: 9, cluster: 'cluster_7', alibaba: 'speaker_0' },
    ];
    const { segments: next, splits } = proposeSpeakerFromClusters(segments, assignments);
    expect(splits[0]?.split).toBe(false);
    expect(next.every((s) => s.speaker === 'cluster_0')).toBe(true);
  });
});
