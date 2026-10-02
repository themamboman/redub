/**
 * Unattended voice planning by per-segment voice gender.
 *
 * Per-speaker pitch cannot separate gender when diarization merges a cast or
 * when male delivery is raised, so each segment is labelled by a speech gender
 * classifier. A speaker whose segments disagree is split into _m / _f
 * sub-speakers, and presets are cycled so distinct sub-speakers sound distinct.
 */

export type Gender = 'male' | 'female';

/** Split a speaker when the minority gender exceeds this share of its classified segments. */
export const MIXED_MINORITY_SHARE = 0.15;
/** A line this confident (pFemale >= x or <= 1 - x) keeps its own gender even in an unsplit group. */
export const CONFIDENT_P = 0.85;
/** Unlabelled lines copy the nearest labelled line of the same speaker within this gap. */
export const NEIGHBOR_SECONDS = 10;

/** Qwen preset voices by documented gender, most neutral adult timbres first. */
export const MALE_PRESETS = ['Ethan', 'Moon', 'Kai', 'Nofish'] as const;
export const FEMALE_PRESETS = ['Serena', 'Maia', 'Cherry', 'Vivian', 'Chelsie', 'Bella'] as const;

export interface GenderSegment {
  id: number;
  speaker: string;
  start: number;
  end: number;
  kind?: string;
}

export interface GenderReading {
  id: number;
  label: Gender | null;
  pFemale: number | null;
}

export interface SpeakerGenderSummary {
  speaker: string;
  male: number;
  female: number;
  inherited: number;
  majority: Gender;
  minorityShare: number;
  split: boolean;
}

export interface VoiceGroup {
  speaker: string;
  parent: string;
  gender: Gender;
  lines: number;
  seconds: number;
}

export interface SegmentGender {
  speaker: string;
  gender: Gender;
  inherited: boolean;
}

export interface GenderPlan {
  segments: Map<number, SegmentGender>;
  speakers: SpeakerGenderSummary[];
  groups: VoiceGroup[];
}

function classifiable(seg: GenderSegment): boolean {
  return seg.kind !== 'nonverbal' && seg.kind !== 'group';
}

export function subSpeaker(speaker: string, gender: Gender): string {
  return `${speaker}_${gender === 'male' ? 'm' : 'f'}`;
}

function confidentGender(pFemale: number | null | undefined): Gender | null {
  if (pFemale === null || pFemale === undefined) return null;
  if (pFemale >= CONFIDENT_P) return 'female';
  if (pFemale <= 1 - CONFIDENT_P) return 'male';
  return null;
}

function gapSeconds(a: GenderSegment, b: GenderSegment): number {
  return Math.max(0, Math.max(a.start, b.start) - Math.min(a.end, b.end));
}

/**
 * Split groups use each labelled line's own gender. Unsplit groups use the
 * majority except for confident lines. Unlabelled lines copy the nearest
 * labelled line of the same speaker within NEIGHBOR_SECONDS, else the majority.
 * Any line whose gender differs from an unsplit group's majority moves to a
 * _m / _f sub-speaker.
 */
export function planByGender(
  segments: readonly GenderSegment[],
  readings: readonly GenderReading[],
  minorityShare = MIXED_MINORITY_SHARE,
): GenderPlan {
  const labelById = new Map(readings.map((r) => [r.id, r.label]));
  const pFemaleById = new Map(readings.map((r) => [r.id, r.pFemale]));
  const bySpeaker = new Map<string, GenderSegment[]>();
  for (const seg of segments) {
    const list = bySpeaker.get(seg.speaker) ?? [];
    list.push(seg);
    bySpeaker.set(seg.speaker, list);
  }

  const out = new Map<number, SegmentGender>();
  const speakers: SpeakerGenderSummary[] = [];
  for (const [speaker, segs] of bySpeaker) {
    let male = 0;
    let female = 0;
    let maleSeconds = 0;
    let femaleSeconds = 0;
    for (const seg of segs) {
      const label = classifiable(seg) ? labelById.get(seg.id) : null;
      if (label === 'male') {
        male++;
        maleSeconds += seg.end - seg.start;
      } else if (label === 'female') {
        female++;
        femaleSeconds += seg.end - seg.start;
      }
    }
    const majority: Gender =
      female > male || (female === male && femaleSeconds > maleSeconds) ? 'female' : 'male';
    const classified = male + female;
    const share = classified > 0 ? Math.min(male, female) / classified : 0;
    const split = share > minorityShare;
    const labelled: Array<{ seg: GenderSegment; gender: Gender }> = [];
    for (const seg of segs) {
      const label = classifiable(seg) ? labelById.get(seg.id) : null;
      if (!label) continue;
      const gender = split ? label : (confidentGender(pFemaleById.get(seg.id)) ?? majority);
      labelled.push({ seg, gender });
    }
    const genderById = new Map(labelled.map((l) => [l.seg.id, l.gender]));
    let inherited = 0;
    for (const seg of segs) {
      let gender = genderById.get(seg.id);
      const isInherited = gender === undefined;
      if (gender === undefined) {
        inherited++;
        let best: { gap: number; gender: Gender } | undefined;
        for (const l of labelled) {
          const gap = gapSeconds(seg, l.seg);
          if (gap <= NEIGHBOR_SECONDS && (!best || gap < best.gap)) best = { gap, gender: l.gender };
        }
        gender = best?.gender ?? majority;
      }
      out.set(seg.id, {
        speaker: split || gender !== majority ? subSpeaker(speaker, gender) : speaker,
        gender,
        inherited: isInherited,
      });
    }
    speakers.push({ speaker, male, female, inherited, majority, minorityShare: share, split });
  }

  const groupMap = new Map<string, VoiceGroup>();
  for (const seg of segments) {
    const g = out.get(seg.id)!;
    const group = groupMap.get(g.speaker) ?? {
      speaker: g.speaker,
      parent: seg.speaker,
      gender: g.gender,
      lines: 0,
      seconds: 0,
    };
    group.lines++;
    group.seconds += seg.end - seg.start;
    groupMap.set(g.speaker, group);
  }
  const groups = [...groupMap.values()]
    .map((g) => ({ ...g, seconds: Math.round(g.seconds * 10) / 10 }))
    .sort((a, b) => b.seconds - a.seconds || a.speaker.localeCompare(b.speaker));
  speakers.sort((a, b) => a.speaker.localeCompare(b.speaker));
  return { segments: out, speakers, groups };
}

/** Largest groups get the first presets of their gender; lists cycle when exhausted. */
export function assignGenderPresets(groups: readonly VoiceGroup[]): Map<string, string> {
  const next: Record<Gender, number> = { male: 0, female: 0 };
  const voices = new Map<string, string>();
  for (const group of [...groups].sort((a, b) => b.seconds - a.seconds || a.speaker.localeCompare(b.speaker))) {
    const list = group.gender === 'male' ? MALE_PRESETS : FEMALE_PRESETS;
    voices.set(group.speaker, list[next[group.gender] % list.length]!);
    next[group.gender]++;
  }
  return voices;
}
