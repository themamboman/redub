/**
 * Decide clone-instruct vs instruct-flash preset from how much usable speech
 * a named speaker has, and pick calm/clear clone-sample ids.
 */

export const CLONE_MIN_USABLE_SECONDS = 10;
const MAX_CLONE_SAMPLE_SECONDS = 20;

export type Sex = 'male' | 'female';
export type AgeBand = 'young' | 'adult' | 'older';

export interface Persona {
  sex: Sex;
  age: AgeBand;
}

const PRESETS: Record<Sex, Record<AgeBand, string[]>> = {
  female: {
    young: ['Cherry', 'Chelsie'],
    adult: ['Serena', 'Maia', 'Bella'],
    older: ['Vivian', 'Serena'],
  },
  male: {
    young: ['Ethan'],
    adult: ['Ethan', 'Nofish'],
    older: ['Moon', 'Kai', 'Nofish'],
  },
};

const AGITATED =
  /\b(shout(?:ing|s)?|yell(?:ing|s)?|scream(?:ing|s)?|cry(?:ing)?|cries|sob(?:bing|s)?|whisper(?:ing|s)?|wail(?:ing|s)?)\b/i;

export interface PlanSegment {
  id: number;
  start: number;
  end: number;
  speaker: string;
  kind?: string;
  notes?: string;
  delivery?: string;
  nonverbal?: boolean;
}

export function inferPersona(speaker: string): Persona {
  const s = speaker.toLowerCase();
  const female = /(woman|girl|female|lady|aunt|mum|mom|mother|sister|wife|grandma|nanny)\b/.test(s);
  const male = /(man|boy|male|uncle|dad|father|brother|grandpa|king)\b/.test(s);
  let age: AgeBand = 'adult';
  if (/(young|boy|girl|kid|child)/.test(s)) age = 'young';
  if (/(old|elder|aunt|uncle|grand)/.test(s)) age = 'older';
  const manN = /(?:^|[^a-z])man(\d+)/i.exec(speaker);
  if (manN) {
    const n = Number(manN[1]);
    if (n <= 1 && age === 'adult') age = 'young';
    if (n >= 2) age = 'older';
  }
  const sex: Sex = female ? 'female' : 'male';
  if (female && male) {
    return { sex: /(woman|girl|lady|aunt)/.test(s) ? 'female' : 'male', age };
  }
  return { sex, age };
}

export function pickPreset(speaker: string, used: Set<string>): string {
  const { sex, age } = inferPersona(speaker);
  const lists = [
    PRESETS[sex][age],
    PRESETS[sex].adult,
    PRESETS[sex].older,
    PRESETS[sex].young,
    sex === 'male' ? PRESETS.female.adult : PRESETS.male.adult,
  ];
  for (const list of lists) {
    for (const voice of list) {
      if (!used.has(voice)) {
        used.add(voice);
        return voice;
      }
    }
  }
  return PRESETS[sex][age][0] ?? 'Ethan';
}

export function isNonverbal(seg: PlanSegment): boolean {
  return seg.kind === 'nonverbal' || seg.nonverbal === true;
}

export function isVoiceSampleExcluded(seg: PlanSegment): boolean {
  return isNonverbal(seg) || seg.kind === 'group';
}

export function isAgitated(seg: PlanSegment): boolean {
  return AGITATED.test(`${seg.notes ?? ''} ${seg.delivery ?? ''}`);
}

export function rangesOverlap(a: PlanSegment, b: PlanSegment, minSeconds = 0.12): boolean {
  const overlap = Math.min(a.end, b.end) - Math.max(a.start, b.start);
  return overlap >= minSeconds;
}

/** Segment ids that overlap a different named speaker. */
export function overlappingIds(segments: PlanSegment[]): Set<number> {
  const out = new Set<number>();
  for (let i = 0; i < segments.length; i++) {
    const a = segments[i]!;
    if (isNonverbal(a)) continue;
    for (let j = i + 1; j < segments.length; j++) {
      const b = segments[j]!;
      if (isNonverbal(b)) continue;
      if (a.speaker === b.speaker) continue;
      if (rangesOverlap(a, b)) {
        out.add(a.id);
        out.add(b.id);
      }
    }
  }
  return out;
}

export function speechSeconds(segments: PlanSegment[], speaker: string): number {
  return round1(
    segments
      .filter((s) => s.speaker === speaker && !isVoiceSampleExcluded(s) && s.end > s.start)
      .reduce((sum, s) => sum + (s.end - s.start), 0),
  );
}

export function usableSegments(
  segments: PlanSegment[],
  speaker: string,
): PlanSegment[] {
  const overlap = overlappingIds(segments);
  return segments.filter(
    (s) =>
      s.speaker === speaker &&
      !isVoiceSampleExcluded(s) &&
      !isAgitated(s) &&
      !overlap.has(s.id) &&
      s.end > s.start,
  );
}

export function usableSeconds(segments: PlanSegment[], speaker: string): number {
  return round1(usableSegments(segments, speaker).reduce((sum, s) => sum + (s.end - s.start), 0));
}

/**
 * Prefer quieter background (lower dBFS), then longer slices. Never repeats.
 * Caps concatenated length at maxSeconds.
 */
export function selectCloneSampleIds(
  usable: PlanSegment[],
  energyDb: Map<number, number>,
  maxSeconds: number = MAX_CLONE_SAMPLE_SECONDS,
): number[] {
  const ranked = [...usable].sort((a, b) => {
    const ea = energyDb.get(a.id);
    const eb = energyDb.get(b.id);
    if (ea !== undefined && eb !== undefined && Math.abs(ea - eb) > 0.4) return ea - eb;
    if (ea !== undefined && eb === undefined) return -1;
    if (ea === undefined && eb !== undefined) return 1;
    return b.end - b.start - (a.end - a.start);
  });
  const ids: number[] = [];
  let used = 0;
  for (const s of ranked) {
    if (used >= maxSeconds) break;
    ids.push(s.id);
    used += s.end - s.start;
  }
  return ids;
}

export function shouldClone(usableSec: number): boolean {
  return usableSec + 0.001 >= CLONE_MIN_USABLE_SECONDS;
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}
