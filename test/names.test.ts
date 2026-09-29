import { describe, expect, it } from 'vitest';
import { containsCjk, glossaryLatinMap, mergeFoundNames, missingVerbatimNames, requiredNamesForLine } from '../src/core/names.js';
import { preferredNameFor, isDesignedVoiceId } from '../src/core/voice-design.js';
import { textsDiffer } from '../src/core/asr-segment.js';
import { buildSystemPrompt } from '../src/stages/translate.js';
import { assignmentForSpeaker, assignVoices } from '../src/stages/voices.js';
import type { Glossary } from '../src/schema/config.js';

const glossary: Glossary = {
  characters: { 丁引: 'Ting Yan' },
  places: { 蜀山: 'Zu Mountain' },
  techniques: {},
  terms: {},
  styleNotes: [],
};

describe('containsCjk', () => {
  it('flags Han characters and ignores Latin', () => {
    expect(containsCjk('My 妈 is here')).toBe(true);
    expect(containsCjk('Siu Fa, open the door!')).toBe(false);
  });
});

describe('glossaryLatinMap', () => {
  it('maps source spellings to required Latin', () => {
    const map = glossaryLatinMap(glossary);
    expect(map.get('丁引')).toBe('Ting Yan');
    expect(map.get('蜀山')).toBe('Zu Mountain');
  });
});

describe('mergeFoundNames', () => {
  it('marks glossary hits and collects line ids', () => {
    const names = mergeFoundNames(
      [],
      [
        { source: '丁引', latin: 'Ting Yan', kind: 'character', id: 1 },
        { source: '小花', latin: 'Siu Fa', kind: 'character', id: 0 },
        { source: '小花', latin: 'Siu Fa', kind: 'character', id: 3 },
      ],
      glossary,
    );
    expect(names.find((n) => n.source === '丁引')?.inGlossary).toBe(true);
    const fa = names.find((n) => n.source === '小花');
    expect(fa?.inGlossary).toBe(false);
    expect(fa?.latin).toBe('Siu Fa');
    expect(fa?.seenIn).toEqual([0, 3]);
  });
});

describe('translate prompt', () => {
  it('requires Latin names and Cantonese romanization', () => {
    const prompt = buildSystemPrompt(glossary, 2.8);
    expect(prompt).toMatch(/Latin letters/);
    expect(prompt).toMatch(/Cantonese/);
    expect(prompt).toMatch(/丁引 → Ting Yan/);
    expect(prompt).toMatch(/oh my god/);
    expect(prompt).toMatch(/interjection/);
    expect(prompt).toMatch(/verbatim/);
  });

  it('lists suggested names for verbatim use', () => {
    const prompt = buildSystemPrompt(glossary, 2.8, [
      { source: '小花', latin: 'Siu Fa', kind: 'character', inGlossary: false, seenIn: [2] },
    ]);
    expect(prompt).toMatch(/小花 → Siu Fa/);
  });
});

describe('verbatim suggested names', () => {
  it('flags Little Fa when Siu Fa is required', () => {
    const required = requiredNamesForLine('啊，小花小花。', [
      { source: '小花', latin: 'Siu Fa', kind: 'character', inGlossary: false, seenIn: [2] },
    ]);
    expect(required.map((n) => n.latin)).toEqual(['Siu Fa']);
    expect(missingVerbatimNames('Ah, Little Fa, Little Fa.', required).map((n) => n.latin)).toEqual([
      'Siu Fa',
    ]);
    expect(missingVerbatimNames('Ah, Siu Fa, Siu Fa.', required)).toEqual([]);
  });
});

describe('voice design helpers', () => {
  it('sanitises preferred names and detects designed ids', () => {
    expect(preferredNameFor('speaker_0')).toBe('speaker_0');
    expect(preferredNameFor('little girl!')).toBe('little_girl');
    expect(isDesignedVoiceId('Cherry')).toBe(false);
    expect(isDesignedVoiceId('qwen-tts-vd-girl-voice-20260101-ab')).toBe(true);
  });

  it('keeps a design description when remapping speakers', () => {
    const first = assignVoices(['SPK_0'], {
      defaultVoice: 'Cherry',
      assignments: [
        {
          speaker: 'SPK_0',
          mode: 'design',
          voice: 'pending',
          description: 'young girl, tearful, high pitch',
          notes: '',
        },
      ],
    });
    expect(assignmentForSpeaker(first, 'SPK_0').description).toMatch(/young girl/);
  });
});

describe('textsDiffer', () => {
  it('ignores punctuation and spacing', () => {
    expect(textsDiffer('小花，', '小花')).toBe(false);
    expect(textsDiffer('我的妈妈', '我的马')).toBe(true);
  });
});
