/**
 * Map an ASR language label (and optional transcript) onto Mandarin vs
 * Cantonese. qwen3-asr-flash reports `annotations.language` when no hint is
 * sent; particle counts break the remaining `zh` ambiguity.
 */

export type DetectedSinitic = 'zh' | 'yue';

export interface LanguageDecision {
  code: DetectedSinitic;
  label: 'Mandarin' | 'Cantonese';
  source: 'asr' | 'heuristic' | 'unknown';
  asrLanguage?: string;
}

const CANTONESE = /yue|cantonese|zh-yue|jyutping/i;
const MANDARIN = /^(zh|cmn|zh-cn|zh-hans|mandarin|putonghua)$/i;

const YUE_PARTICLES = /[嘅喺係咁唔哋喎喥嗰嚟咗冇]/g;
const CMN_PARTICLES = /[的在是这这们了没有]/g;

export function classifySiniticLanguage(
  asrLanguage: string | undefined,
  transcript: string,
): LanguageDecision {
  const raw = (asrLanguage ?? '').trim();
  if (raw && CANTONESE.test(raw)) {
    return { code: 'yue', label: 'Cantonese', source: 'asr', asrLanguage: raw };
  }
  if (raw && MANDARIN.test(raw) && raw.toLowerCase() !== 'zh') {
    return { code: 'zh', label: 'Mandarin', source: 'asr', asrLanguage: raw };
  }

  const yueHits = transcript.match(YUE_PARTICLES)?.length ?? 0;
  const cmnHits = transcript.match(CMN_PARTICLES)?.length ?? 0;
  if (yueHits > cmnHits && yueHits >= 2) {
    return { code: 'yue', label: 'Cantonese', source: 'heuristic', asrLanguage: raw || undefined };
  }
  if (cmnHits > yueHits && cmnHits >= 2) {
    return { code: 'zh', label: 'Mandarin', source: 'heuristic', asrLanguage: raw || undefined };
  }
  if (raw.toLowerCase() === 'zh' || MANDARIN.test(raw)) {
    return { code: 'zh', label: 'Mandarin', source: raw ? 'asr' : 'unknown', asrLanguage: raw || undefined };
  }
  if (raw) {
    return { code: 'zh', label: 'Mandarin', source: 'asr', asrLanguage: raw };
  }
  return { code: 'zh', label: 'Mandarin', source: 'unknown' };
}

export function languageFromQwen3Sync(raw: unknown): string | undefined {
  const choices = (raw as { output?: { choices?: Array<{ message?: { annotations?: Array<{ language?: string }> } }> } })
    ?.output?.choices;
  const lang = choices?.[0]?.message?.annotations?.[0]?.language?.trim();
  return lang || undefined;
}
