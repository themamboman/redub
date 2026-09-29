/**
 * Classify a transcript line as spoken dialogue vs a non-verbal vocalization.
 *
 * Shouts, grunts, kiai, screams and laughter should stay on the original
 * dialogue stem in the mix rather than being replaced by TTS. The heuristic
 * is conservative: real words win, and review can override via the `kind`
 * column.
 */

export type SegmentKind = 'speech' | 'nonverbal' | 'group';

const CJK_PARTICLES = [
  '啊', '呀', '哈', '嘿', '喝', '哇', '嗯', '哦', '噢', '喔', '哼', '呵',
  '嗨', '呜', '哎', '唉', '咳', '呃', '喔唷', '哎呀', '哎哟', '哈哈',
  '呵呵', '嘿嘿', '嘻嘻', '哼哼', '哇哇', '啊啊', '呀呀', '喔喔',
  '喔呵', '嗨呀', '嗨哟', '呀呵', '喝呀', '啊哈', '啊呀',
];

const LATIN_INTERJECTIONS = new Set([
  'ah', 'ahh', 'aah', 'aaah', 'ha', 'hah', 'haha', 'hahaha', 'heh', 'hehe',
  'hey', 'ugh', 'uh', 'uhh', 'um', 'umm', 'hmm', 'hm', 'oh', 'ohh', 'ow',
  'oof', 'argh', 'grr', 'grrr', 'wah', 'whoa', 'woah', 'woo', 'yay',
  'ahem', 'psst', 'shh', 'shhh', 'huh', 'mph', 'mm', 'mmm', 'ooh', 'oooh',
  'oww', 'owww', 'ack', 'eek', 'gah', 'meh', 'tsk', 'pfft', 'phew',
  'kiai', 'hiyah', 'hiya', 'hyah', 'hya', 'yah', 'yaah',
]);

const PUNCT = /[\s.,!?~…·。！？、，；：""''「」『』（）()[\]【】—–\-_*]+/g;

export function parseKind(raw: string | undefined): SegmentKind {
  const v = (raw ?? '').trim().toLowerCase();
  if (v === 'nonverbal' || v === 'non-verbal' || v === 'nv' || v === 'vocalization') {
    return 'nonverbal';
  }
  if (v === 'group' || v === 'crowd' || v === 'chant' || v === 'group-synth' || v === 'groupsynth') {
    return 'group';
  }
  return 'speech';
}

/**
 * Strip punctuation and repeated-character runs so "啊啊啊!!!" and "hahaha"
 * collapse to a particle / interjection.
 */
export function normalizeVocalizationText(text: string): string {
  return text
    .normalize('NFKC')
    .replace(PUNCT, '')
    .replace(/(.)\1{2,}/g, '$1$1')
    .trim();
}

function onlyCjkParticles(s: string): boolean {
  if (!s) return true;
  let rest = s;
  const parts = [...CJK_PARTICLES].sort((a, b) => b.length - a.length);
  let guard = 0;
  while (rest && guard++ < 32) {
    const hit = parts.find((p) => rest.startsWith(p));
    if (!hit) return false;
    rest = rest.slice(hit.length);
  }
  return rest.length === 0;
}

function onlyLatinInterjections(s: string): boolean {
  if (!s) return true;
  const tokens = s
    .toLowerCase()
    .replace(/[^a-z\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
  return tokens.length > 0 && tokens.every((t) => LATIN_INTERJECTIONS.has(t));
}

/**
 * True when the ASR text is only an interjection/particle, or is too short to
 * contain lexical content. Duration is used as a tie-break for 1–2 character
 * shouts that are not in the particle list.
 */
export function isNonverbalText(text: string, durationSeconds: number): boolean {
  const raw = text.trim();
  if (!raw) return true;
  const collapsed = normalizeVocalizationText(raw);
  if (!collapsed) return true;
  if (onlyCjkParticles(collapsed)) return true;

  const latin = collapsed.replace(/[^a-zA-Z\s]/g, ' ').trim();
  const cjk = collapsed.replace(/[a-zA-Z]/g, '').trim();
  if (latin && onlyLatinInterjections(latin) && (!cjk || onlyCjkParticles(cjk))) {
    return true;
  }
  // A very short isolated syllable with no listed particle is still a shout.
  if (durationSeconds > 0 && durationSeconds < 0.6 && collapsed.length <= 2) {
    return true;
  }
  return false;
}

export function classifyKind(text: string, durationSeconds: number): SegmentKind {
  return isNonverbalText(text, durationSeconds) ? 'nonverbal' : 'speech';
}

export interface TimeSpan {
  start: number;
  end: number;
}

/**
 * Merge overlapping/adjacent spans and drop anything shorter than minSeconds.
 */
export function mergeSpans(spans: TimeSpan[], minSeconds: number, joinGap = 0.05): TimeSpan[] {
  const sorted = [...spans].filter((s) => s.end - s.start >= minSeconds).sort((a, b) => a.start - b.start);
  const out: TimeSpan[] = [];
  for (const span of sorted) {
    const last = out[out.length - 1];
    if (last && span.start <= last.end + joinGap) {
      last.end = Math.max(last.end, span.end);
    } else {
      out.push({ ...span });
    }
  }
  return out.filter((s) => s.end - s.start >= minSeconds);
}

/** Subtract covered intervals from [0, duration]. */
export function uncoveredSpans(duration: number, covered: TimeSpan[]): TimeSpan[] {
  const sorted = [...covered].sort((a, b) => a.start - b.start);
  const gaps: TimeSpan[] = [];
  let cursor = 0;
  for (const span of sorted) {
    if (span.start > cursor + 0.001) gaps.push({ start: cursor, end: Math.min(span.start, duration) });
    cursor = Math.max(cursor, span.end);
  }
  if (cursor < duration - 0.001) gaps.push({ start: cursor, end: duration });
  return gaps;
}
