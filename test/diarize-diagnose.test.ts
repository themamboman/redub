import { describe, expect, it } from 'vitest';
import { sampleGroups } from '../src/asr/speakers.js';
import { interleaveStereo, tone } from '../src/core/choral-audio.js';
import {
  EMBED_HOP_SECONDS,
  EMBED_MIN_WINDOW_SECONDS,
  EMBED_WINDOW_SECONDS,
  f0GenderSplit,
  lineSampleBasename,
  slidingWindows,
} from '../src/core/windows.js';
import { scoreF0GenderWindows } from '../src/stages/diarize-diagnose.js';
import type { Segment } from '../src/schema/segments.js';

function seg(id: number, speaker: string, start: number, extra: Partial<Segment> = {}): Segment {
  return {
    id,
    start,
    end: start + 2,
    text_original: `line ${id}`,
    speaker,
    diarized_speaker: extra.diarized_speaker ?? speaker,
    notes: '',
    kind: 'speech',
    flag: '',
    mode: '',
    voices: '',
    ...extra,
  };
}

describe('slidingWindows', () => {
  it('gives two 1.5s windows on a 2.1s line at 0.75s hop', () => {
    const wins = slidingWindows(2.1, EMBED_WINDOW_SECONDS, EMBED_HOP_SECONDS, EMBED_MIN_WINDOW_SECONDS);
    expect(wins).toEqual([
      { start: 0, end: 1.5 },
      { start: 0.75, end: 2.1 },
    ]);
  });

  it('needs more than one full window to compare adjacent embeddings', () => {
    expect(slidingWindows(1.6, 1.5, 0.75, 1).length).toBe(1);
  });
});

describe('line samples', () => {
  it('names a per-line wav as id_start', () => {
    expect(lineSampleBasename(5, 35.63)).toBe('5_35.630.wav');
  });

  it('groups by cluster and by diarized speaker', () => {
    const segments = [
      seg(1, 'cluster_4', 1, { diarized_speaker: 'speaker_1' }),
      seg(2, 'cluster_1', 4, { diarized_speaker: 'speaker_0' }),
      seg(3, 'cluster_4', 8, { diarized_speaker: 'speaker_1' }),
    ];
    const groups = sampleGroups(segments);
    expect([...groups.keys()].sort()).toEqual(['cluster_1', 'cluster_4', 'speaker_0', 'speaker_1']);
    expect(groups.get('cluster_4')?.map((s) => s.id)).toEqual([1, 3]);
    expect(groups.get('speaker_1')?.map((s) => s.id)).toEqual([1, 3]);
  });
});

describe('F0 gender split', () => {
  it('flags when some windows are male and others female', () => {
    expect(f0GenderSplit([120, 125, 210])).toBe(true);
    expect(f0GenderSplit([120, 140, 145])).toBe(false);
    expect(f0GenderSplit([160, 170])).toBe(false);
  });

  it('flags a synthetic male-then-female tone', () => {
    const male = tone(120, 1.2);
    const female = tone(220, 1.2);
    const mono = new Float32Array(male.length + female.length);
    mono.set(male, 0);
    mono.set(female, male.length);
    const stereo = interleaveStereo(mono, mono);
    const hit = scoreF0GenderWindows(stereo, 2, 16_000);
    expect(hit.split).toBe(true);
    expect(hit.mediansHz.some((f) => f < 150)).toBe(true);
    expect(hit.mediansHz.some((f) => f > 180)).toBe(true);
  });
});
