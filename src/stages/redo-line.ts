/**
 * Redo a single dubbed line: resynthesize, refit, remake the mix.
 *
 * Used after editing one row of translated.json rather than re-running the
 * whole film.
 */

import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { log, RedubError } from '../core/log.js';
import { Project } from '../core/project.js';
import { TranslatedFileSchema } from '../schema/segments.js';
import { fitCommand } from './fit.js';
import { mixCommand } from './mix.js';
import { synthesizeCommand } from './synthesize.js';

export async function redoLineCommand(name: string, idRaw: string): Promise<void> {
  const id = Number(idRaw);
  if (!Number.isInteger(id) || id < 0) {
    throw new RedubError(`Line id must be a non-negative integer, not ${JSON.stringify(idRaw)}.`);
  }

  const project = new Project(name);
  await project.readState();
  if (!existsSync(project.translatedPath)) {
    throw new RedubError(`No translated.json.`, `Run: redub translate ${name}`);
  }
  const translated = TranslatedFileSchema.parse(
    JSON.parse(await readFile(project.translatedPath, 'utf8')),
  );
  if (!translated.some((l) => l.id === id)) {
    throw new RedubError(`translated.json has no line ${id}.`);
  }

  log.stage('redo-line', `${project.name} #${id}`);
  await synthesizeCommand(name, { force: true, ids: [id] });
  await fitCommand(name, { force: true, ids: [id] });
  await mixCommand(name, { force: true });
}
