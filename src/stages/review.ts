/**
 * Stage 5: review - the human pass over the transcript and speaker labels.
 *
 * `review` writes `segments.review.csv` from `segments.json` (and applies any
 * names already filled into `speakers.map.csv`). Edit the CSV in Excel, then
 * `import-review` writes the edits back. Nothing here calls a paid API.
 *
 * Diarization ids live on `diarized_speaker` and are never overwritten.
 * speakers.map.csv always keys off that field. The review CSV speaker column
 * is a per-line override only when it differs from the mapped name.
 */

import { existsSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { parseCsv, requireColumns, toCsv } from '../core/csv.js';
import { log, RedubError } from '../core/log.js';
import { classifyKind, parseKind } from '../core/nonverbal.js';
import { parseGroupMode, parseVoiceList, formatVoiceList } from '../core/group.js';
import { Project } from '../core/project.js';
import { speakerLabel } from '../core/segments.js';
import { overlaySpeakersFromSegments } from '../core/translated.js';
import {
  assembleReviewedSegments,
  redistributeWordsFile,
  type ReviewDraft,
  type WordsEntry,
} from '../core/review-split.js';
import {
  SegmentsFileSchema,
  TranslatedFileSchema,
  type Segment,
} from '../schema/segments.js';
import { TranscriptionDocSchema } from '../asr/types.js';

export const REVIEW_COLUMNS = [
  'id',
  'start',
  'end',
  'speaker',
  'kind',
  'flag',
  'mode',
  'voices',
  'text_original',
  'notes',
  'repeat_of',
] as const;
const REVIEW_REQUIRED = ['id', 'start', 'end', 'speaker', 'text_original', 'notes'] as const;

export async function reviewCommand(name: string, opts: { force?: boolean }): Promise<void> {
  const project = new Project(name);
  await project.readState();

  if (!opts.force && existsSync(project.reviewCsvPath)) {
    log.info('review CSV already exists, skipping write', {
      hint: 'pass --force to regenerate it from segments.json',
    });
    return;
  }

  const segments = await readSegments(project);
  const named = applySpeakerMap(segments, await readSpeakerMap(project));
  await writeReviewCsv(project, named);

  log.info('review CSV written', {
    path: project.reviewCsvPath,
    segments: named.length,
  });
  process.stdout.write(
    `\nEdit ${project.reviewCsvPath} (speaker, kind, text_original, notes),\n` +
      `then:  redub import-review ${project.name}\n\n` +
      'Without diarization, put character names in the speaker column.\n' +
      'With diarization, filling speakers.map.csv is enough; import-review copies those names.\n' +
      'kind is speech, nonverbal, or group. nonverbal and group keep the original stem;\n' +
      'set mode to group-synth to dub a chant with 3-5 voices (voices column, else presets).\n' +
      'flag=likely-group score=N role=crowd|leader reasons=... is a suggestion only.\n' +
      'Set kind=group only for role=crowd. Keep role=leader as kind=speech.\n' +
      'Long flagged lines get suggested 8a/8b children in segments.splits.csv; paste to accept.\n' +
      'To split a merged line, replace that row with children labelled 8a, 8b, 8c (letter suffix).\n' +
      'Child start/end must sit inside the parent and must not overlap. import-review replaces\n' +
      'the parent, keeps diarized_speaker, and assigns integer ids (first child reuses the parent id).\n' +
      'repeat_of copies English from an earlier row in the same exchange (leader or a matching group refrain).\n' +
      `Propose splits from word timings:  redub split-suggest ${project.name} <id>\n`,
  );
}

export async function importReviewCommand(name: string): Promise<void> {
  const project = new Project(name);
  await project.readState();

  if (!existsSync(project.reviewCsvPath)) {
    throw new RedubError(
      `No review CSV at ${project.reviewCsvPath}.`,
      `Run: redub review ${project.name}`,
    );
  }

  const current = await readSegments(project);
  const byId = new Map(current.map((s) => [s.id, s]));
  const rows = parseCsv(await readFile(project.reviewCsvPath, 'utf8'));
  requireColumns(rows, REVIEW_REQUIRED, project.reviewCsvPath);
  const names = await readSpeakerMap(project);
  const asrByStart = await diarizedByStart(project);

  const drafts: ReviewDraft[] = rows.map((row) => {
    const start = Number(row.start);
    const end = Number(row.end);
    const text = row.text_original ?? '';
    if (!(end > start)) {
      throw new RedubError(`Review CSV segment ${row.id}: end must be greater than start.`);
    }
    const parentId = Number(String(row.id).replace(/[a-z]$/i, ''));
    const prev = byId.get(parentId);
    const kind = Object.prototype.hasOwnProperty.call(row, 'kind')
      ? parseKind(row.kind)
      : (prev?.kind ?? classifyKind(text, end - start));
    const mode = Object.prototype.hasOwnProperty.call(row, 'mode')
      ? parseGroupMode(row.mode, row.kind)
      : parseGroupMode(prev?.mode, kind);
    const voices = Object.prototype.hasOwnProperty.call(row, 'voices')
      ? formatVoiceList(parseVoiceList(row.voices))
      : (prev?.voices ?? '');
    const flag = Object.prototype.hasOwnProperty.call(row, 'flag')
      ? (row.flag ?? '').trim()
      : (prev?.flag ?? '');
    return {
      csvId: String(row.id ?? '').trim(),
      start,
      end,
      speaker: (row.speaker ?? '').trim() || 'UNKNOWN',
      text_original: text,
      notes: row.notes ?? '',
      kind,
      flag,
      mode,
      voices,
      repeatOfRaw: (row.repeat_of ?? '').trim(),
    };
  });

  const assembled = assembleReviewedSegments(current, drafts);
  const next: Segment[] = [];
  for (const seg of assembled.segments) {
    const diarized = resolveDiarizedSpeaker(seg, asrByStart.get(seg.start));
    const mapped = names.get(diarized);
    const resolved = resolveLineSpeaker(diarized, seg.speaker, mapped);
    if (resolved.override) {
      log.info('review CSV speaker override', {
        id: seg.id,
        diarized,
        mapped: mapped ?? diarized,
        override: resolved.speaker,
      });
    }
    next.push({
      ...seg,
      speaker: resolved.speaker,
      diarized_speaker: diarized,
    });
  }

  const kept = next.filter((s) => s.text_original.trim().length > 0);
  const validated = SegmentsFileSchema.parse(kept);
  await writeFile(project.segmentsPath, `${JSON.stringify(validated, null, 2)}\n`, 'utf8');
  await rewriteWordsForSplits(project, current, validated, assembled.splitParents);
  await writeReviewCsv(project, validated);
  await syncTranslatedSpeakers(project, validated);
  await project.markStage('review', {
    segments: validated.length,
    splitParents: assembled.splitParents.join(',') || 'none',
  });

  log.info('review imported', {
    segments: validated.length,
    splits: assembled.splitParents.length,
  });
  process.stdout.write(`\nNext: redub translate ${project.name}\n\n`);
}

async function rewriteWordsForSplits(
  project: Project,
  previous: Segment[],
  next: Segment[],
  splitParents: number[],
): Promise<void> {
  if (splitParents.length === 0 || !existsSync(project.wordsPath)) return;
  const existing = JSON.parse(await readFile(project.wordsPath, 'utf8')) as WordsEntry[];
  const rewritten = redistributeWordsFile(existing, previous, next, splitParents);
  await writeFile(project.wordsPath, `${JSON.stringify(rewritten)}\n`, 'utf8');
  log.info('rewrote words.json for split segments', { parents: splitParents.join(',') });
}

async function readSegments(project: Project): Promise<Segment[]> {
  if (!existsSync(project.segmentsPath)) {
    throw new RedubError(
      `No segments.json at ${project.segmentsPath}.`,
      `Run: redub transcribe ${project.name}`,
    );
  }
  return SegmentsFileSchema.parse(JSON.parse(await readFile(project.segmentsPath, 'utf8')));
}

async function readSpeakerMap(project: Project): Promise<Map<string, string>> {
  const map = new Map<string, string>();
  if (!existsSync(project.speakerMapPath)) return map;
  const rows = parseCsv(await readFile(project.speakerMapPath, 'utf8'));
  for (const row of rows) {
    const id = (row.speaker_id ?? '').trim();
    const name = (row.name ?? '').trim();
    if (id && name) map.set(id, name);
  }
  return map;
}

export function isDiarizedId(label: string): boolean {
  return /^speaker_\d+$/.test(label) || label === 'UNKNOWN';
}

export function resolveDiarizedSpeaker(existing: Segment, asrLabel?: string): string {
  if (existing.diarized_speaker) return existing.diarized_speaker;
  if (isDiarizedId(existing.speaker) && existing.speaker !== 'UNKNOWN') return existing.speaker;
  if (asrLabel) return asrLabel;
  return existing.diarized_speaker || existing.speaker;
}

/**
 * Map names from diarized_speaker. The CSV speaker column is an override only
 * when it is a different character name than the mapped one.
 */
export function resolveLineSpeaker(
  diarized: string,
  csvSpeaker: string,
  mappedName: string | undefined,
): { speaker: string; override: boolean } {
  const csv = csvSpeaker.trim() || 'UNKNOWN';
  if (mappedName) {
    if (csv === mappedName || csv === diarized || csv === 'UNKNOWN') {
      return { speaker: mappedName, override: false };
    }
    return { speaker: csv, override: true };
  }
  if (csv && csv !== 'UNKNOWN' && csv !== diarized) {
    return { speaker: csv, override: false };
  }
  return { speaker: diarized, override: false };
}

export function applySpeakerMap(segments: Segment[], names: Map<string, string>): Segment[] {
  if (names.size === 0) return segments;
  return segments.map((s) => {
    const diarized = s.diarized_speaker || s.speaker;
    const mapped = names.get(s.speaker) ?? names.get(diarized);
    if (!mapped) return { ...s, diarized_speaker: s.diarized_speaker ?? diarized };
    return { ...s, speaker: mapped, diarized_speaker: s.diarized_speaker ?? diarized };
  });
}

async function diarizedByStart(project: Project): Promise<Map<number, string>> {
  const out = new Map<number, string>();
  if (!existsSync(project.rawTranscriptPath)) return out;
  try {
    const raw = JSON.parse(await readFile(project.rawTranscriptPath, 'utf8')) as unknown;
    const parsed = TranscriptionDocSchema.safeParse(raw);
    const doc = parsed.success ? parsed.data : (raw as { transcripts?: Array<{ sentences?: Array<{ begin_time?: number; speaker_id?: number | null }> }> });
    const track = doc.transcripts?.[0];
    for (const s of track?.sentences ?? []) {
      if (typeof s.begin_time !== 'number') continue;
      const start = Math.round((s.begin_time / 1000) * 1000) / 1000;
      out.set(start, speakerLabel(typeof s.speaker_id === 'number' ? s.speaker_id : undefined));
    }
  } catch {
    return out;
  }
  return out;
}

async function syncTranslatedSpeakers(project: Project, segments: Segment[]): Promise<void> {
  if (!existsSync(project.translatedPath)) return;
  const translated = TranslatedFileSchema.parse(
    JSON.parse(await readFile(project.translatedPath, 'utf8')),
  );
  const next = overlaySpeakersFromSegments(translated, segments);
  await writeFile(project.translatedPath, `${JSON.stringify(next, null, 2)}\n`, 'utf8');
  log.info('updated speakers on translated.json from segments.json');
}

export async function writeReviewCsv(project: Project, segments: Segment[]): Promise<void> {
  await writeFile(project.reviewCsvPath, reviewCsvText(segments), 'utf8');
}

/** The review CSV that `redub review --force` would write, with speaker names applied. */
export async function currentReviewCsvText(project: Project): Promise<string> {
  const segments = await readSegments(project);
  return reviewCsvText(applySpeakerMap(segments, await readSpeakerMap(project)));
}

export function reviewCsvText(segments: Segment[]): string {
  return toCsv(
    [...REVIEW_COLUMNS],
    segments.map((s) => [
      s.id,
      s.start.toFixed(3),
      s.end.toFixed(3),
      s.speaker,
      s.kind,
      s.flag ?? '',
      s.kind === 'group' ? (s.mode ?? '') : '',
      s.kind === 'group' ? (s.voices ?? '') : '',
      s.text_original,
      s.notes,
      s.repeat_of === undefined ? '' : s.repeat_of,
    ]),
  );
}
