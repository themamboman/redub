/**
 * Keep English lines, but never trust translated.json for who is speaking:
 * that file can lag behind a review import. Overlay speaker labels from
 * segments.json by id, and warn when the translation file is older.
 */

import { existsSync, statSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { log } from './log.js';
import { Project } from './project.js';
import {
  SegmentsFileSchema,
  TranslatedFileSchema,
  type Segment,
  type TranslatedSegment,
} from '../schema/segments.js';

export function overlaySpeakersFromSegments(
  translated: TranslatedSegment[],
  segments: Segment[],
): TranslatedSegment[] {
  const byId = new Map(segments.map((s) => [s.id, s]));
  const overlaid: TranslatedSegment[] = [];
  for (const line of translated) {
    const seg = byId.get(line.id);
    if (!seg) continue;
    const sameSlot =
      Math.abs(seg.start - line.start) < 0.002 &&
      Math.abs(seg.end - line.end) < 0.002 &&
      seg.text_original === line.text_original;
    overlaid.push({
      ...line,
      speaker: seg.speaker,
      diarized_speaker: seg.diarized_speaker ?? line.diarized_speaker,
      kind: seg.kind ?? line.kind,
      flag: seg.flag ?? line.flag,
      mode: seg.mode ?? line.mode,
      voices: seg.voices ?? line.voices,
      start: seg.start,
      end: seg.end,
      text_original: seg.text_original,
      notes: seg.notes,
      repeat_of: seg.repeat_of,
      text_en: sameSlot ? line.text_en : '',
      delivery: sameSlot ? line.delivery : '',
      nonverbal: sameSlot ? line.nonverbal : false,
    });
  }
  return copyRepeatTranslations(overlaid);
}

/** Copy the leader's English onto group rows marked repeat_of. */
export function copyRepeatTranslations(lines: TranslatedSegment[]): TranslatedSegment[] {
  const byId = new Map(lines.map((l) => [l.id, l]));
  return lines.map((line) => {
    if (line.repeat_of === undefined) return line;
    const src = byId.get(line.repeat_of);
    if (!src?.text_en.trim()) return line;
    return { ...line, text_en: src.text_en, delivery: src.delivery, nonverbal: false };
  });
}

export async function loadSegments(project: Project): Promise<Segment[] | undefined> {
  if (!existsSync(project.segmentsPath)) return undefined;
  return SegmentsFileSchema.parse(JSON.parse(await readFile(project.segmentsPath, 'utf8')));
}

export async function loadTranslatedWithFreshSpeakers(
  project: Project,
): Promise<TranslatedSegment[]> {
  const translated = TranslatedFileSchema.parse(
    JSON.parse(await readFile(project.translatedPath, 'utf8')),
  );
  await warnIfTranslatedStale(project);
  const segments = await loadSegments(project);
  if (!segments) return translated;
  return overlaySpeakersFromSegments(translated, segments);
}

export async function warnIfTranslatedStale(project: Project): Promise<void> {
  if (!existsSync(project.translatedPath) || !existsSync(project.segmentsPath)) return;
  const t = statSync(project.translatedPath).mtimeMs;
  const s = statSync(project.segmentsPath).mtimeMs;
  if (t + 1 < s) {
    log.warn('translated.json is older than segments.json; speaker labels will follow segments.json', {
      translated: project.translatedPath,
      segments: project.segmentsPath,
    });
  }
}
