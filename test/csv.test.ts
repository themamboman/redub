import { describe, expect, it } from 'vitest';
import { csvField, parseCsv, requireColumns, toCsv } from '../src/core/csv.js';
import { formatTimestamp, summariseSpeakers } from '../src/asr/speakers.js';
import type { Segment } from '../src/schema/segments.js';

describe('csvField', () => {
  it('leaves a plain value unquoted', () => {
    expect(csvField('speaker_0')).toBe('speaker_0');
    expect(csvField(42)).toBe('42');
  });

  it('quotes values containing a comma, quote or newline', () => {
    expect(csvField('a,b')).toBe('"a,b"');
    expect(csvField('say "hi"')).toBe('"say ""hi"""');
    expect(csvField('two\nlines')).toBe('"two\nlines"');
  });
});

describe('toCsv and parseCsv round-trip', () => {
  it('survives commas, quotes, newlines and CJK text', () => {
    const rows = [
      ['speaker_0', '12', 'he said "no", then left'],
      ['speaker_1', '3', '你食咗飯未呀？'],
      ['speaker_2', '1', 'line one\nline two'],
    ];
    const parsed = parseCsv(toCsv(['id', 'count', 'text'], rows));
    expect(parsed).toHaveLength(3);
    expect(parsed[0]!.text).toBe('he said "no", then left');
    expect(parsed[1]!.text).toBe('你食咗飯未呀？');
    expect(parsed[2]!.text).toBe('line one\nline two');
  });

  it('strips a BOM glued to the first header name', () => {
    const parsed = parseCsv('\ufeffspeaker_id,name\r\nspeaker_0,man1\r\n');
    expect(Object.keys(parsed[0]!)).toEqual(['speaker_id', 'name']);
    expect(parsed[0]!.speaker_id).toBe('speaker_0');
  });

  it('writes a BOM so Excel reads the Cantonese text correctly', () => {
    // Without this Excel on Windows uses the local code page and mangles it.
    expect(toCsv(['a'], [['你好']]).startsWith('\ufeff')).toBe(true);
  });

  it('strips the BOM when reading back', () => {
    const parsed = parseCsv('\ufeffname,value\r\nfoo,1\r\n');
    expect(Object.keys(parsed[0]!)).toEqual(['name', 'value']);
  });

  it('accepts LF-only line endings, as an editor may leave them', () => {
    const parsed = parseCsv('name,value\nfoo,1\nbar,2\n');
    expect(parsed.map((r) => r.name)).toEqual(['foo', 'bar']);
  });

  it('ignores a trailing blank line', () => {
    expect(parseCsv('a,b\r\n1,2\r\n\r\n')).toHaveLength(1);
  });

  it('keeps empty fields as empty strings', () => {
    // A blank name column is meaningful: it means "not yet identified".
    const parsed = parseCsv('speaker_id,name\r\nspeaker_0,\r\n');
    expect(parsed[0]!.name).toBe('');
  });

  it('rejects a row with the wrong field count', () => {
    expect(() => parseCsv('a,b,c\r\n1,2\r\n')).toThrow(/has 2 fields but the header has 3/);
  });

  it('rejects an empty file', () => {
    expect(() => parseCsv('')).toThrow(/empty/);
  });
});

describe('requireColumns', () => {
  it('passes when every column is present', () => {
    const rows = parseCsv('speaker_id,name\r\nspeaker_0,Wong\r\n');
    expect(() => requireColumns(rows, ['speaker_id', 'name'], 'f.csv')).not.toThrow();
  });

  it('names the missing column and lists what was found', () => {
    const rows = parseCsv('speaker_id,label\r\nspeaker_0,Wong\r\n');
    expect(() => requireColumns(rows, ['speaker_id', 'name'], 'f.csv')).toThrow(/name/);
  });
});

describe('formatTimestamp', () => {
  it('formats hours, minutes and fractional seconds', () => {
    expect(formatTimestamp(0)).toBe('00:00:00.00');
    expect(formatTimestamp(3725.5)).toBe('01:02:05.50');
    expect(formatTimestamp(59.994)).toBe('00:00:59.99');
  });
});

describe('summariseSpeakers', () => {
  function seg(id: number, start: number, end: number, speaker: string, text = 't'): Segment {
    return { id, start, end, text_original: text, speaker, notes: '' };
  }

  it('orders speakers by total speaking time, not line count', () => {
    // speaker_1 has more lines but speaker_0 does more of the talking, so the lead is first.
    const out = summariseSpeakers([
      seg(0, 0, 20, 'speaker_0'),
      seg(1, 20, 21, 'speaker_1'),
      seg(2, 21, 22, 'speaker_1'),
      seg(3, 22, 23, 'speaker_1'),
    ]);
    expect(out.map((s) => s.speaker_id)).toEqual(['speaker_0', 'speaker_1']);
    expect(out[0]!.totalSeconds).toBe(20);
    expect(out[1]!.line_count).toBe(3);
  });

  it('records the first appearance even when sampling later lines', () => {
    const out = summariseSpeakers([
      seg(0, 100, 100.5, 'speaker_0', 'short'),
      seg(1, 200, 210, 'speaker_0', 'the long one'),
    ]);
    expect(out[0]!.first_timestamp).toBe('00:01:40.00');
    // Sampling prefers the long line, which carries more voice to judge.
    expect(out[0]!.sample_text).toContain('the long one');
  });

  it('samples at most three lines, in timeline order', () => {
    const out = summariseSpeakers([
      seg(0, 0, 5, 'speaker_0'),
      seg(1, 10, 16, 'speaker_0'),
      seg(2, 20, 27, 'speaker_0'),
      seg(3, 30, 38, 'speaker_0'),
    ]);
    expect(out[0]!.sampleSegments).toHaveLength(3);
    const starts = out[0]!.sampleSegments.map((s) => s.start);
    expect([...starts].sort((a, b) => a - b)).toEqual(starts);
  });

  it('leaves the name column blank for the user to fill in', () => {
    const out = summariseSpeakers([seg(0, 0, 1, 'speaker_0')]);
    expect(out[0]!.name).toBe('');
  });

  it('handles undiarized segments as a single UNKNOWN speaker', () => {
    const out = summariseSpeakers([seg(0, 0, 1, 'UNKNOWN'), seg(1, 2, 3, 'UNKNOWN')]);
    expect(out).toHaveLength(1);
    expect(out[0]!.speaker_id).toBe('UNKNOWN');
  });
});
