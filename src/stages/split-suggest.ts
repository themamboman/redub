/**
 * Propose child CSV rows for a merged ASR segment using words.json pauses
 * and repeated chant suffixes (leader then group).
 */

import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { log, RedubError } from '../core/log.js';
import { Project } from '../core/project.js';
import {
  formatSuggestedCsvRows,
  suggestSplitChildren,
  type WordTiming,
  type WordsEntry,
} from '../core/review-split.js';
import { SegmentsFileSchema } from '../schema/segments.js';
import { REVIEW_COLUMNS } from './review.js';

export async function splitSuggestCommand(name: string, idRaw: string): Promise<void> {
  const project = new Project(name);
  await project.readState();

  if (!existsSync(project.segmentsPath)) {
    throw new RedubError(`No segments.json at ${project.segmentsPath}.`, `Run: redub transcribe ${name}`);
  }
  if (!existsSync(project.wordsPath)) {
    throw new RedubError(
      `No words.json at ${project.wordsPath}.`,
      'split-suggest needs word timings from transcribe.',
    );
  }

  const id = Number(idRaw);
  if (!Number.isInteger(id) || id < 0) {
    throw new RedubError(`split-suggest id ${JSON.stringify(idRaw)} is not a segment id.`);
  }

  const segments = SegmentsFileSchema.parse(JSON.parse(await readFile(project.segmentsPath, 'utf8')));
  const parent = segments.find((s) => s.id === id);
  if (!parent) {
    throw new RedubError(`No segment id ${id} in ${project.segmentsPath}.`);
  }

  const entries = JSON.parse(await readFile(project.wordsPath, 'utf8')) as WordsEntry[];
  const fromParent = entries.find((e) => e.id === id)?.words ?? [];
  const words: WordTiming[] =
    fromParent.length > 0
      ? fromParent
      : entries.flatMap((e) => e.words).filter((w) => w.end > parent.start && w.start < parent.end);

  const children = suggestSplitChildren(parent, words);
  const header = [...REVIEW_COLUMNS].join(',');
  const rows = formatSuggestedCsvRows(children, REVIEW_COLUMNS);

  log.info('split-suggest', {
    id,
    children: children.length,
    groups: children.filter((c) => c.kind === 'group').length,
  });
  process.stdout.write(
    `\nPaste these rows in place of id ${id} in ${project.reviewCsvPath}.\n` +
      'Leaders are kind=speech with role=leader. Set kind=group only for role=crowd.\n' +
      'import-review replaces the parent and assigns integer ids.\n\n' +
      `${header}\n${rows.join('\n')}\n\n`,
  );
}
