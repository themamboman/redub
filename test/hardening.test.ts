import { describe, expect, it } from 'vitest';
import {
  audioTracksFromProbe,
  formatAudioTrackList,
  requireAudioTrack,
} from '../src/core/audio-tracks.js';
import { classifySiniticLanguage } from '../src/core/language-id.js';
import { defaultIsRetryable } from '../src/core/pool.js';
import { estimateFromDuration, MEASURED } from '../src/stages/estimate.js';
import { chunkByCount, MIX_MAX_LINE_INPUTS } from '../src/stages/mix.js';
import { mixScaleStarts } from '../src/stages/mix-scale-probe.js';
import { pickAudioStream } from '../src/stages/init.js';
import type { ProbeStream } from '../src/core/ffmpeg.js';
import { RedubError } from '../src/core/log.js';

function audio(index: number, language: string, title = ''): ProbeStream {
  return {
    index,
    codec_type: 'audio',
    codec_name: 'aac',
    channels: 2,
    tags: { language, title },
  };
}

describe('audio track selection', () => {
  it('lists index, codec, language tag, and title', () => {
    const list = formatAudioTrackList(
      audioTracksFromProbe([audio(0, 'zho', 'Mandarin'), audio(1, 'eng', 'English dub')]),
    );
    expect(list).toContain('index=0');
    expect(list).toContain('language=zho');
    expect(list).toContain('index=1');
    expect(list).toContain('language=eng');
    expect(list).toContain('English dub');
  });

  it('requires --audio-track when more than one stream exists', () => {
    const tracks = audioTracksFromProbe([audio(0, 'zho'), audio(1, 'eng')]);
    expect(() => requireAudioTrack(tracks, undefined)).toThrow(RedubError);
    expect(requireAudioTrack(tracks, 0).language).toBe('zho');
  });

  it('allows a single stream without a flag', () => {
    expect(pickAudioStream([audio(0, 'zho')], undefined)?.index).toBe(0);
  });
});

describe('language classification', () => {
  it('maps yue annotation to Cantonese', () => {
    const d = classifySiniticLanguage('yue', '你好');
    expect(d.code).toBe('yue');
    expect(d.label).toBe('Cantonese');
  });

  it('uses particles when the annotation is generic zh', () => {
    const yue = classifySiniticLanguage('zh', '你係咪喺度嘅');
    expect(yue.code).toBe('yue');
    const cmn = classifySiniticLanguage('zh', '你是在这里的人');
    expect(cmn.code).toBe('zh');
  });
});

describe('estimate', () => {
  it('scales zu rates to a 15-minute cut and a 98-minute film', () => {
    const short = estimateFromDuration(15 * 60);
    expect(short.segments).toBeGreaterThan(100);
    expect(short.ttsCharacters).toBeGreaterThan(1000);
    expect(short.totalApiUsd).toBeGreaterThan(0);
    const film = estimateFromDuration(98 * 60);
    expect(film.segments).toBeGreaterThan(short.segments);
    expect(film.stages.find((s) => s.stage === 'separate')!.wallClockSeconds).toBeCloseTo(
      98 * 60 * MEASURED.separateRealtime,
      0,
    );
  });
});

describe('mix scale helpers', () => {
  it('chunks overlapping lines so no graph exceeds MIX_MAX_LINE_INPUTS', () => {
    const chunks = chunkByCount(Array.from({ length: 40 }, (_, i) => i), MIX_MAX_LINE_INPUTS);
    expect(chunks.length).toBe(3);
    expect(Math.max(...chunks.map((c) => c.length))).toBeLessThanOrEqual(MIX_MAX_LINE_INPUTS);
  });

  it('places 1500 tones across two hours within ±20ms of a regular grid', () => {
    const starts = mixScaleStarts();
    expect(starts).toHaveLength(1500);
    const spacing = 7200 / 1500;
    for (const [i, t] of starts.entries()) {
      expect(Math.abs(t - i * spacing)).toBeLessThanOrEqual(0.021);
    }
  });
});

describe('rate-limit retries', () => {
  it('retries 429 and 5xx and throttling', () => {
    expect(defaultIsRetryable({ status: 429 })).toBe(true);
    expect(defaultIsRetryable({ status: 503 })).toBe(true);
    expect(defaultIsRetryable({ message: 'Throttling.RateQuota' })).toBe(true);
    expect(defaultIsRetryable({ status: 400 })).toBe(false);
  });
});
