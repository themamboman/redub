import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { buildSyncAsrBody, isQwen3SyncModel, parseChunkResponse, planChunks } from '../src/asr/chunked.js';
import {
  assertFitsBase64,
  base64Size,
  extensionFor,
  mimeFor,
  syncFormatFor,
} from '../src/asr/encode.js';
import { buildVocabulary, countMissingSourceSpellings } from '../src/asr/vocabulary.js';
import {
  DEFAULT_HOST,
  normaliseHost,
  resolveEndpoints,
  resolveHost,
} from '../src/core/endpoints.js';
import { ossSettings } from '../src/core/oss.js';
import { describeStorageStatus, storageConfigured, storageKind } from '../src/core/storage.js';
import { GlossarySchema, ModelsSchema } from '../src/schema/config.js';
import { resolveLanguageHints, resolveProvider } from '../src/stages/transcribe.js';
import type { SilenceRange } from '../src/core/ffmpeg.js';

describe('planChunks', () => {
  const max = 300;

  it('returns one chunk when the audio already fits', () => {
    const out = planChunks(120, [], max);
    expect(out).toEqual([{ index: 0, start: 0, end: 120, cutInSilence: true }]);
  });

  it('never exceeds the maximum chunk length', () => {
    const out = planChunks(1000, [], max);
    for (const c of out) {
      expect(c.end - c.start).toBeLessThanOrEqual(max + 0.001);
    }
  });

  it('covers the whole timeline with no gaps or overlaps', () => {
    const silences: SilenceRange[] = [
      { start: 200, end: 202 },
      { start: 280, end: 281 },
      { start: 500, end: 503 },
    ];
    const out = planChunks(900, silences, max);
    expect(out[0]!.start).toBe(0);
    expect(out[out.length - 1]!.end).toBe(900);
    for (let i = 1; i < out.length; i++) {
      expect(out[i]!.start).toBe(out[i - 1]!.end);
    }
  });

  it('cuts in the middle of a silence, not at the hard limit', () => {
    // A cut through a word loses it: neither side has enough to recognise.
    const out = planChunks(600, [{ start: 280, end: 284 }], max);
    expect(out[0]!.end).toBe(282);
    expect(out[0]!.cutInSilence).toBe(true);
  });

  it('prefers the latest usable silence, to keep the chunk count down', () => {
    const silences: SilenceRange[] = [
      { start: 100, end: 101 },
      { start: 250, end: 251 },
    ];
    const out = planChunks(600, silences, max);
    expect(out[0]!.end).toBe(250.5);
  });

  it('ignores silences that would make a uselessly short chunk', () => {
    const out = planChunks(600, [{ start: 5, end: 6 }], max, 30);
    expect(out[0]!.end).toBeGreaterThan(30);
  });

  it('flags a forced cut when no silence is available', () => {
    const out = planChunks(600, [], max);
    expect(out[0]!.cutInSilence).toBe(false);
    expect(out[0]!.end).toBe(max);
  });

  it('does not emit a zero-length trailing chunk', () => {
    const out = planChunks(600, [], max);
    for (const c of out) expect(c.end).toBeGreaterThan(c.start);
  });

  it('numbers chunks sequentially from zero', () => {
    const out = planChunks(1000, [], max);
    expect(out.map((c) => c.index)).toEqual(out.map((_, i) => i));
  });
});

describe('base64 sizing', () => {
  it('computes the exact encoded size including padding', () => {
    expect(base64Size(3)).toBe(4);
    expect(base64Size(4)).toBe(8);
    expect(base64Size(1_000_000)).toBe(1_333_336);
  });

  it('accepts a payload that fits once encoded', () => {
    expect(() => assertFitsBase64(7_000_000, 9_500_000, 'chunk 0')).not.toThrow();
  });

  it('rejects a file that fits on disk but not once encoded', () => {
    // 8 MB looks fine against a 9.5 MB cap and is 10.7 MB base64: exactly the
    // trap this check exists for.
    expect(() => assertFitsBase64(8_000_000, 9_500_000, 'chunk 0')).toThrow(/base64/);
  });
});

describe('codec selection', () => {
  it('uses ogg for opus and mpeg for mp3', () => {
    // The docs say audio/mp3 in one place and audio/mpeg in every code sample.
    expect(mimeFor('mp3')).toBe('audio/mpeg');
    expect(mimeFor('opus')).toBe('audio/ogg');
    expect(mimeFor('wav')).toBe('audio/wav');
  });

  it('maps codecs to file extensions', () => {
    expect(extensionFor('opus')).toBe('.opus');
    expect(extensionFor('flac')).toBe('.flac');
  });

  it('refuses FLAC on the synchronous path', () => {
    // Its `format` parameter is a closed set of wav, mp3 and opus.
    expect(() => syncFormatFor('flac')).toThrow(/does not accept FLAC/);
    expect(syncFormatFor('opus')).toBe('opus');
  });
});

describe('buildVocabulary', () => {
  it('uses a CJK key as the hotword', () => {
    const g = GlossarySchema.parse({ characters: { 丁引: 'Ting Yan' } });
    expect(buildVocabulary(g)).toEqual({ 丁引: 4 });
  });

  it('uses an explicit zh field when the key is romanized', () => {
    const g = GlossarySchema.parse({
      characters: { 'Ting Yan': { zh: '丁引', en: 'Ting Yan' } },
    });
    expect(buildVocabulary(g)).toEqual({ 丁引: 4 });
  });

  it('ignores English-only entries', () => {
    // The English side is translation output; it says nothing about the audio.
    const g = GlossarySchema.parse({ characters: { 'Ting Yan': 'Ting Yan' } });
    expect(buildVocabulary(g)).toBeUndefined();
  });

  it('weights characters above terms by default', () => {
    const g = GlossarySchema.parse({
      characters: { 丁引: 'Ting Yan' },
      terms: { 師父: 'Master' },
    });
    const vocab = buildVocabulary(g)!;
    expect(vocab['丁引']).toBeGreaterThan(vocab['師父']!);
  });

  it('clamps an out-of-range weight into 1-5', () => {
    const g = GlossarySchema.parse({
      characters: { a: { zh: '甲', weight: 99 }, b: { zh: '乙', weight: -3 } },
    });
    expect(buildVocabulary(g)).toEqual({ 甲: 5, 乙: 1 });
  });

  it('passes 50 through as a super hotword rather than clamping it to 5', () => {
    const g = GlossarySchema.parse({ characters: { a: { zh: '甲', weight: 50 } } });
    expect(buildVocabulary(g)!['甲']).toBe(50);
  });

  it('returns undefined for an empty glossary, so the parameter is omitted', () => {
    expect(buildVocabulary(GlossarySchema.parse({}))).toBeUndefined();
  });

  it('counts entries that cannot bias ASR', () => {
    const g = GlossarySchema.parse({
      characters: { 丁引: 'Ting Yan', 'Ting Yan': 'Ting Yan' },
      places: { Zu: 'Zu Mountain' },
    });
    expect(countMissingSourceSpellings(g)).toBe(2);
  });
});

describe('endpoint host resolution', () => {
  const saved = process.env.DASHSCOPE_HOST;

  const endpoints = () =>
    ModelsSchema.shape.endpoints.parse({
      defaultHost: 'dashscope-intl.aliyuncs.com',
      paths: {
        compatibleMode: '/compatible-mode/v1',
        asrTranscription: '/api/v1/services/audio/asr/transcription',
        asrSync: '/api/v1/services/aigc/multimodal-generation/generation',
        tasks: '/api/v1/tasks',
        ttsSynthesis: '/api/v1/services/aigc/multimodal-generation/generation',
        voiceCustomization: '/api/v1/services/audio/tts/customization',
      },
    });

  beforeEach(() => {
    delete process.env.DASHSCOPE_HOST;
  });
  afterEach(() => {
    if (saved === undefined) delete process.env.DASHSCOPE_HOST;
    else process.env.DASHSCOPE_HOST = saved;
  });

  it('falls back to the shared host when DASHSCOPE_HOST is unset', () => {
    expect(resolveHost()).toBe(DEFAULT_HOST);
    expect(resolveEndpoints(endpoints()).fromEnv).toBe(false);
  });

  it('uses DASHSCOPE_HOST when set', () => {
    process.env.DASHSCOPE_HOST = 'llm-abc123.ap-southeast-1.maas.aliyuncs.com';
    const resolved = resolveEndpoints(endpoints());
    expect(resolved.host).toBe('llm-abc123.ap-southeast-1.maas.aliyuncs.com');
    expect(resolved.fromEnv).toBe(true);
  });

  it('builds api and compatible-mode URLs from the same host', () => {
    process.env.DASHSCOPE_HOST = 'example.maas.aliyuncs.com';
    const resolved = resolveEndpoints(endpoints());
    expect(resolved.tasks).toBe('https://example.maas.aliyuncs.com/api/v1/tasks');
    expect(resolved.asrTranscription).toBe(
      'https://example.maas.aliyuncs.com/api/v1/services/audio/asr/transcription',
    );
    expect(resolved.compatibleMode).toBe('https://example.maas.aliyuncs.com/compatible-mode/v1');
  });

  it('tolerates a pasted scheme and trailing slash', () => {
    // Copying a host out of a console or doc reliably brings these along.
    expect(normaliseHost('https://foo.example.com/')).toBe('foo.example.com');
    expect(normaliseHost('  http://foo.example.com  ')).toBe('foo.example.com');
  });

  it('keeps an explicit port', () => {
    expect(normaliseHost('localhost:8080')).toBe('localhost:8080');
  });

  it('rejects a value with a path, which would silently produce 404s', () => {
    expect(() => normaliseHost('https://foo.example.com/api/v1')).toThrow(/bare hostname/);
  });

  it('rejects an empty or malformed host', () => {
    expect(() => normaliseHost('   ')).toThrow(/bare hostname/);
    expect(() => normaliseHost('has space.com')).toThrow(/bare hostname/);
  });

  it('reports a bad DASHSCOPE_HOST rather than falling back silently', () => {
    process.env.DASHSCOPE_HOST = 'https://foo.example.com/api/v1';
    expect(() => resolveHost()).toThrow(/DASHSCOPE_HOST/);
  });
});

describe('provider and language resolution', () => {
    it('auto picks filetrans only when object storage is configured', () => {
    // Speaker labels are worth more than avoiding an upload.
    expect(resolveProvider('auto', true)).toBe('filetrans');
    expect(resolveProvider('auto', false)).toBe('chunked');
  });

  it('does not treat missing storage as an error: auto becomes the chunked path', () => {
    // The old smoke test expected `transcribe` to fail without OSS. Stage 4
    // works without a bucket via qwen-audio-3.0-asr-flash.
    expect(resolveProvider('auto', false)).toBe('chunked');
    expect(resolveProvider('chunked', false)).toBe('chunked');
  });

  it('honours an explicit provider regardless of OSS', () => {
    expect(resolveProvider('chunked', true)).toBe('chunked');
    expect(resolveProvider('whisperLocal', false)).toBe('whisperLocal');
  });

  it('prefers the flag, then the project, then the config default', () => {
    expect(resolveLanguageHints('en,ja', ['zh'], ['zh'])).toEqual(['en', 'ja']);
    expect(resolveLanguageHints(undefined, ['ja'], ['zh'])).toEqual(['ja']);
    expect(resolveLanguageHints(undefined, undefined, ['zh'])).toEqual(['zh']);
  });

  it('tolerates spacing and trailing commas in the flag', () => {
    expect(resolveLanguageHints(' zh , en ,', undefined, [])).toEqual(['zh', 'en']);
  });
});

describe('storage availability copy', () => {
  const envKeys = [
    'STORAGE_PROVIDER',
    'OSS_ACCESS_KEY_ID',
    'OSS_ACCESS_KEY_SECRET',
    'OSS_BUCKET',
    'OSS_REGION',
    'R2_ACCOUNT_ID',
    'R2_ACCESS_KEY_ID',
    'R2_SECRET_ACCESS_KEY',
    'R2_BUCKET',
  ] as const;
  const saved: Record<string, string | undefined> = {};

  beforeEach(() => {
    for (const k of envKeys) saved[k] = process.env[k];
    for (const k of envKeys) delete process.env[k];
  });

  afterEach(() => {
    for (const k of envKeys) {
      if (saved[k] === undefined) delete process.env[k];
      else process.env[k] = saved[k];
    }
  });

  const models = { filetrans: 'filetrans-model', chunked: 'chunked-model' };

  it('defaults to oss and treats a placeholder OSS_BUCKET with empty keys as unavailable', () => {
    process.env.OSS_BUCKET = 'redub-tes';
    expect(storageKind()).toBe('oss');
    expect(storageConfigured()).toBe(false);
    const { detail, ok } = describeStorageStatus(models);
    expect(ok).toBe(true);
    expect(detail).toMatch(/unavailable/);
    expect(detail).toMatch(/chunked-model/);
    expect(detail).not.toMatch(/redub-tes/);
    expect(detail).not.toMatch(/1\/3/);
  });

  it('does not claim a bucket exists until the live probe runs', () => {
    process.env.OSS_ACCESS_KEY_ID = 'id';
    process.env.OSS_ACCESS_KEY_SECRET = 'secret';
    process.env.OSS_BUCKET = 'maybe-real';
    const { detail } = describeStorageStatus(models);
    expect(detail).toMatch(/credentials present/);
    expect(detail).toMatch(/live probe/);
  });

  it('points at R2 when STORAGE_PROVIDER=r2 even if an OSS placeholder is set', () => {
    process.env.STORAGE_PROVIDER = 'r2';
    process.env.OSS_BUCKET = 'redub-tes';
    const { detail } = describeStorageStatus(models);
    expect(detail).toMatch(/R2 is selected/);
    expect(detail).toMatch(/unavailable/);
  });

  it('mentions R2 is ready when OSS is selected but empty and R2 vars are set', () => {
    process.env.R2_ACCOUNT_ID = 'acct';
    process.env.R2_ACCESS_KEY_ID = 'id';
    process.env.R2_SECRET_ACCESS_KEY = 'secret';
    process.env.R2_BUCKET = 'redub';
    const { detail } = describeStorageStatus(models);
    expect(detail).toMatch(/STORAGE_PROVIDER=r2/);
  });

  it('ossSettings stays undefined until keys and a bucket name are all set', () => {
    process.env.OSS_BUCKET = 'placeholder';
    expect(ossSettings()).toBeUndefined();
    process.env.OSS_ACCESS_KEY_ID = 'id';
    process.env.OSS_ACCESS_KEY_SECRET = 'secret';
    expect(ossSettings()?.bucket).toBe('placeholder');
  });
});

describe('sync ASR request family', () => {
  it('detects qwen3-asr-flash but not the filetrans sibling', () => {
    expect(isQwen3SyncModel('qwen3-asr-flash')).toBe(true);
    expect(isQwen3SyncModel('qwen3-asr-flash-2025-09-08')).toBe(true);
    expect(isQwen3SyncModel('qwen3-asr-flash-filetrans')).toBe(false);
    expect(isQwen3SyncModel('qwen-audio-3.0-asr-flash')).toBe(false);
  });

  it('sends yue as a single language string on the qwen3 body', () => {
    const body = buildSyncAsrBody({
      model: 'qwen3-asr-flash',
      dataUri: 'data:audio/ogg;base64,xx',
      codec: 'opus',
      languageHints: ['yue'],
      vocabulary: { Kirk: 4 },
    });
    expect(body.parameters).toEqual({ asr_options: { language: 'yue' } });
    const content = (body.input as { messages: Array<{ content: unknown[] }> }).messages[0]!
      .content[0];
    expect(content).toEqual({ audio: 'data:audio/ogg;base64,xx' });
    // No hotword field: the model does not support vocabulary.
    expect(JSON.stringify(body)).not.toMatch(/vocabulary/);
  });

  it('keeps language_hints and format on the qwen-audio body', () => {
    const body = buildSyncAsrBody({
      model: 'qwen-audio-3.0-asr-flash',
      dataUri: 'data:audio/ogg;base64,xx',
      codec: 'opus',
      languageHints: ['zh'],
    });
    expect(body.parameters).toMatchObject({ format: 'opus', language_hints: ['zh'] });
  });

  it('parses a qwen3 choices payload as one untimed span', () => {
    const raw = {
      output: {
        choices: [
          {
            message: {
              content: [{ text: '你食咗飯未呀' }],
              annotations: [{ language: 'yue', type: 'audio_info', emotion: 'neutral' }],
            },
          },
        ],
      },
    };
    const out = parseChunkResponse(raw, { index: 0, start: 10, end: 20 }, {
      minSegmentSeconds: 0.8,
      maxSegmentSeconds: 12,
      mergeGapSeconds: 0.35,
    });
    expect(out).toEqual([{ start: 10, end: 20, text: '你食咗飯未呀' }]);
  });
});
