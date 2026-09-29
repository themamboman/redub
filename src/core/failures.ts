/**
 * Per-line stage failures. A 429 that survives retries, or a bad TTS take, is
 * recorded and skipped so a 1500-line film is not killed by one line. Redo with
 * `redub retry-failed`.
 */

import { existsSync } from 'node:fs';
import { readFile, rename, writeFile } from 'node:fs/promises';
import { z } from 'zod';
import type { Project } from './project.js';
import { log } from './log.js';

export const FailureRecordSchema = z.object({
  stage: z.string(),
  id: z.number().int(),
  error: z.string(),
  at: z.string(),
});

export type FailureRecord = z.infer<typeof FailureRecordSchema>;

const FailuresFileSchema = z.array(FailureRecordSchema);

export async function loadFailures(project: Project): Promise<FailureRecord[]> {
  if (!existsSync(project.failuresPath)) return [];
  try {
    return FailuresFileSchema.parse(JSON.parse(await readFile(project.failuresPath, 'utf8')));
  } catch {
    log.warn('failures.json is unreadable; starting a new list');
    return [];
  }
}

export async function recordFailure(
  project: Project,
  stage: string,
  id: number,
  error: unknown,
): Promise<void> {
  const message = (error as Error).message?.slice(0, 400) ?? String(error);
  const all = await loadFailures(project);
  const next = all.filter((f) => !(f.stage === stage && f.id === id));
  next.push({ stage, id, error: message, at: new Date().toISOString() });
  await writeFailures(project, next);
  log.warn('line failed and was skipped', { stage, id, error: message });
}

export async function clearFailures(project: Project, stage: string, ids: number[]): Promise<void> {
  const all = await loadFailures(project);
  const drop = new Set(ids);
  await writeFailures(
    project,
    all.filter((f) => !(f.stage === stage && drop.has(f.id))),
  );
}

export async function writeFailures(project: Project, rows: FailureRecord[]): Promise<void> {
  await project.ensureDir();
  const tmp = `${project.failuresPath}.tmp`;
  await writeFile(tmp, `${JSON.stringify(rows, null, 2)}\n`, 'utf8');
  await rename(tmp, project.failuresPath);
}

export function failedIds(rows: FailureRecord[], stage?: string): number[] {
  return rows.filter((f) => (stage ? f.stage === stage : true)).map((f) => f.id);
}
