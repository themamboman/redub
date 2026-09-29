import { describe, expect, it } from 'vitest';
import { toCsv, parseCsv } from '../src/core/csv.js';
import { planFit, gapBeforeNext } from '../src/core/fit.js';
import { defaultIsRetryable } from '../src/core/pool.js';
import { r2Endpoint } from '../src/core/r2.js';
import { websocketUrl } from '../src/core/endpoints.js';
import { pcmToWav } from '../src/core/wav.js';
import { clonePrefixFor, isCloneInstructVoiceId } from '../src/core/voice-clone.js';
import { parseIdList, assertNoRepeatedIds, MIN_CLONE_SECONDS, WARN_CLONE_SECONDS, MAX_CLONE_SECONDS } from '../src/stages/clone-sample.js';
import { buildBlockGraph } from '../src/stages/mix.js';
import { applySpeakerMap, resolveLineSpeaker, REVIEW_COLUMNS } from '../src/stages/review.js';
import { overlaySpeakersFromSegments } from '../src/core/translated.js';
import { ttsInstructionsForLine } from '../src/core/delivery.js';
import { ttsFingerprint, voiceForSpeaker, resolveTtsLanguageType } from '../src/stages/synthesize.js';
import { assignVoices } from '../src/stages/voices.js';

describe('planFit', () => {
  const opts = { tailToleranceSeconds: 0.3, compressMaxRatio: 1.25 };

  it('copies when the take already fits the slot plus tail', () => {
    expect(planFit(2.1, 2.0, opts)).toMatchObject({ action: 'copy', tempo: 1 });
  });

  it('compresses when the overrun is within the max ratio', () => {
    const out = planFit(2.4, 2.0, opts);
    expect(out.action).toBe('compress');
    expect(out.tempo).toBeGreaterThan(1);
    expect(out.tempo).toBeLessThanOrEqual(1.25);
    expect(out.overflowSeconds).toBe(0);
  });

  it('records overflow when max compression still overruns', () => {
    const out = planFit(4.0, 2.0, opts);
    expect(out.action).toBe('overflow');
    expect(out.tempo).toBe(1.25);
    expect(out.overflowSeconds).toBeGreaterThan(0);
  });

  it('does not stretch a take that is shorter than the slot', () => {
    expect(planFit(1.0, 2.0, opts)).toMatchObject({ action: 'copy', tempo: 1, method: 'fits' });
  });

  it('spills into the gap before the next line before compressing', () => {
    const out = planFit(2.0, 1.36, { ...opts, gapSeconds: 3.28 });
    expect(out).toMatchObject({ action: 'spill', method: 'spill', tempo: 1 });
    expect(out.overflowSeconds).toBeGreaterThan(0);
  });

  it('compresses only after the gap is used up', () => {
    const out = planFit(5.0, 1.36, { ...opts, gapSeconds: 3.28 });
    expect(out.action).toBe('compress');
    expect(out.method).toBe('tempo');
    expect(out.tempo).toBeGreaterThan(1);
    expect(out.tempo).toBeLessThanOrEqual(1.25);
  });

  it('measures the gap before the next later line', () => {
    const lines = [
      { id: 6, start: 29.01, end: 30.37 },
      { id: 7, start: 33.65, end: 36.65 },
    ];
    expect(gapBeforeNext(lines[0]!, lines)).toBeCloseTo(3.28, 2);
    expect(gapBeforeNext(lines[1]!, lines)).toBe(0);
  });
});

describe('assignVoices', () => {
  it('gives UNKNOWN the first male preset and keeps it on rerun', () => {
    const first = assignVoices(['UNKNOWN']);
    expect(first.assignments[0]).toMatchObject({ speaker: 'UNKNOWN', mode: 'preset', voice: 'Ethan' });
    const second = assignVoices(['UNKNOWN', 'Kirk'], first);
    expect(second.assignments[0]!.voice).toBe('Ethan');
    expect(second.assignments[1]!.voice).toBe('Nofish');
  });

  it('picks instruct-flash presets by inferred age and sex', () => {
    const out = assignVoices(['man1', 'woman', 'man3']);
    expect(out.assignments.map((a) => a.voice)).toEqual(['Ethan', 'Serena', 'Moon']);
  });
});

describe('applySpeakerMap', () => {
  function seg(id: number, speaker: string, diarized?: string) {
    return { id, start: id, end: id + 1, text_original: 'x', speaker, notes: '', diarized_speaker: diarized };
  }

  it('renames matching labels and leaves the rest', () => {
    const out = applySpeakerMap(
      [seg(0, 'UNKNOWN'), seg(1, 'speaker_0')],
      new Map([['UNKNOWN', 'Kirk']]),
    );
    expect(out[0]!.speaker).toBe('Kirk');
    expect(out[1]!.speaker).toBe('speaker_0');
  });

  it('maps by diarized_speaker even after the display name has changed', () => {
    const out = applySpeakerMap(
      [seg(1, 'woman', 'speaker_1')],
      new Map([['speaker_1', 'man1']]),
    );
    expect(out[0]!.speaker).toBe('man1');
    expect(out[0]!.diarized_speaker).toBe('speaker_1');
  });

  it('is a no-op when the map is empty', () => {
    const segs = [seg(0, 'UNKNOWN')];
    expect(applySpeakerMap(segs, new Map())).toEqual(segs);
  });
});

describe('resolveLineSpeaker', () => {
  it('uses the mapped name when the CSV still has the diarization id', () => {
    expect(resolveLineSpeaker('speaker_1', 'speaker_1', 'man1')).toEqual({
      speaker: 'man1',
      override: false,
    });
  });

  it('treats a different CSV name as a per-line override', () => {
    expect(resolveLineSpeaker('speaker_0', 'man3', 'man1')).toEqual({
      speaker: 'man3',
      override: true,
    });
  });
});

describe('overlaySpeakersFromSegments', () => {
  it('copies speaker from segments.json onto translated lines by id', () => {
    const translated = [
      { id: 1, start: 0, end: 1, text_original: 'x', speaker: 'woman', notes: '', text_en: 'hi', delivery: '', nonverbal: false, kind: 'speech' as const },
    ];
    const segments = [
      { id: 1, start: 0, end: 1, text_original: 'x', speaker: 'man1', notes: '', kind: 'speech' as const, diarized_speaker: 'speaker_1' },
    ];
    expect(overlaySpeakersFromSegments(translated, segments)[0]).toMatchObject({
      speaker: 'man1',
      diarized_speaker: 'speaker_1',
      text_en: 'hi',
    });
  });
});

describe('tts slot-fit instructions', () => {
  it('strips slow-pacing notes on a short slot and asks TTS to fit', () => {
    const out = ttsInstructionsForLine('woman, sorrowful, lamenting', 1.5);
    expect(out).not.toMatch(/lamenting|sorrowful/i);
    expect(out).toMatch(/1\.5 seconds/);
  });
});

describe('clone-sample duration', () => {
  it('follows Alibaba 10–20s guidance with a 3s API floor', () => {
    expect(MIN_CLONE_SECONDS).toBe(3);
    expect(WARN_CLONE_SECONDS).toBe(10);
    expect(MAX_CLONE_SECONDS).toBe(20);
  });

  it('refuses repeated segment ids used to pad a sample', () => {
    expect(() => assertNoRepeatedIds([2, 19, 25, 19])).toThrow(/will not repeat segment 19/);
    expect(assertNoRepeatedIds([0, 2, 4, 7])).toEqual([0, 2, 4, 7]);
  });
});

describe('review CSV columns', () => {
  it('round-trips the review header including Cantonese text', () => {
    const csv = toCsv(
      [...REVIEW_COLUMNS],
      [[0, '1.000', '2.500', 'UNKNOWN', 'speech', '', '', '', '你食咗飯未呀？', '', '']],
    );
    const rows = parseCsv(csv);
    expect(Object.keys(rows[0]!)).toEqual([...REVIEW_COLUMNS]);
    expect(rows[0]!.text_original).toBe('你食咗飯未呀？');
    expect(rows[0]!.speaker).toBe('UNKNOWN');
  });
});

describe('buildBlockGraph', () => {
  it('passes background through when a block has no lines', () => {
    expect(buildBlockGraph(0, [])).toMatch(/\[bg\]anull\[mix\]/);
  });

  it('delays each take then amixes onto the background', () => {
    const graph = buildBlockGraph(2, [0, 1250]);
    expect(graph).toContain('adelay=0|0:all=1[d0]');
    expect(graph).toContain('adelay=1250|1250:all=1[d1]');
    expect(graph).toContain('amix=inputs=2:duration=longest');
    expect(graph).toContain('[bg][dub]amix=inputs=2:duration=first');
  });
});

describe('tts cache fingerprint', () => {
  it('changes when the line text changes', () => {
    const a = ttsFingerprint({ text: 'a', voice: 'Cherry', instructions: '', model: 'm' });
    const b = ttsFingerprint({ text: 'b', voice: 'Cherry', instructions: '', model: 'm' });
    expect(a).not.toBe(b);
  });

  it('changes when language_type changes', () => {
    const a = ttsFingerprint({ text: 'a', voice: 'Cherry', instructions: '', model: 'm', languageType: 'English' });
    const b = ttsFingerprint({ text: 'a', voice: 'Cherry', instructions: '', model: 'm', languageType: 'Chinese' });
    expect(a).not.toBe(b);
  });

  it('changes when clone-instruct rate changes', () => {
    const a = ttsFingerprint({ text: 'a', voice: 'v', instructions: 'i', model: 'm', rate: 1 });
    const b = ttsFingerprint({ text: 'a', voice: 'v', instructions: 'i', model: 'm', rate: 1.429 });
    expect(a).not.toBe(b);
  });

  it('prefers the project target language over config', () => {
    expect(resolveTtsLanguageType('Japanese', 'English', 'English')).toBe('Japanese');
    expect(resolveTtsLanguageType(undefined, 'English', 'Chinese')).toBe('English');
  });

  it('falls back to the default voice', () => {
    const speakers = assignVoices(['UNKNOWN']);
    expect(voiceForSpeaker(speakers, 'nobody')).toBe('Ethan');
    expect(voiceForSpeaker(speakers, 'UNKNOWN')).toBe('Ethan');
  });
});

describe('r2 endpoint', () => {
  it('builds the account-scoped host with region left to the client', () => {
    expect(r2Endpoint('abc123')).toBe('https://abc123.r2.cloudflarestorage.com');
  });
});

describe('defaultIsRetryable', () => {
  it('retries fetch timeouts that say timed out, not only timeout', () => {
    expect(defaultIsRetryable({ message: 'request to https://x timed out after 180000 ms' })).toBe(true);
    expect(defaultIsRetryable({ message: 'socket timeout' })).toBe(true);
    expect(defaultIsRetryable({ status: 400, message: 'bad request' })).toBe(false);
  });

  it('retries dropped websocket sessions', () => {
    expect(defaultIsRetryable({ message: 'websocket unexpected close (code 1006)' })).toBe(true);
    expect(defaultIsRetryable({ code: 'ECONNRESET', message: 'websocket error' })).toBe(true);
  });
});

describe('clone-instruct helpers', () => {
  it('builds the Singapore SpeechSynthesizer websocket URL', () => {
    expect(websocketUrl('ws-abc.ap-southeast-1.maas.aliyuncs.com')).toBe(
      'wss://ws-abc.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/inference',
    );
  });

  it('wraps PCM in a WAV header the rest of the pipeline can read', () => {
    const pcm = Buffer.alloc(480, 0);
    const wav = pcmToWav(pcm, 24000);
    expect(wav.subarray(0, 4).toString('ascii')).toBe('RIFF');
    expect(wav.readUInt32LE(40)).toBe(480);
    expect(wav.length).toBe(524);
  });

  it('sanitizes CosyVoice clone prefixes to 10 alphanumeric characters', () => {
    expect(clonePrefixFor('Spock')).toBe('Spock');
    expect(clonePrefixFor('Admiral Kirk')).toBe('AdmiralKir');
    expect(isCloneInstructVoiceId('qwen-audio-3.0-tts-flash-spock-abc')).toBe(true);
    expect(isCloneInstructVoiceId('Cherry')).toBe(false);
  });

  it('parses clone-sample --ids', () => {
    expect(parseIdList('2,20,25')).toEqual([2, 20, 25]);
  });
});
