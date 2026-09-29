/**
 * Re-run only the lines recorded in failures.json after a 429 or a bad take.
 */

import { existsSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { log, RedubError } from '../core/log.js';
import { clearFailures, failedIds, loadFailures } from '../core/failures.js';
import { Project } from '../core/project.js';
import { TranslatedFileSchema } from '../schema/segments.js';
import { fitCommand } from './fit.js';
import { synthesizeCommand } from './synthesize.js';
import { translateCommand } from './translate.js';

const STAGES = ['translate', 'synthesize', 'fit'] as const;
type RetryStage = (typeof STAGES)[number];

export async function retryFailedCommand(
  name: string,
  opts: { stage?: string } = {},
): Promise<void> {
  const project = new Project(name);
  await project.readState();
  const rows = await loadFailures(project);
  if (rows.length === 0) {
    log.info('no recorded failures');
    process.stdout.write('\nNo failures to retry.\n\n');
    return;
  }

  const stage = opts.stage as RetryStage | undefined;
  if (stage && !STAGES.includes(stage)) {
    throw new RedubError(
      `--stage ${JSON.stringify(stage)} is not retryable.`,
      `Use ${STAGES.join(', ')}.`,
    );
  }

  const wanted = stage ? STAGES.filter((s) => s === stage) : STAGES;
  for (const s of wanted) {
    const ids = failedIds(rows, s);
    if (ids.length === 0) continue;
    log.stage('retry-failed', `${s} ${ids.length} line(s)`);
    if (s === 'translate') {
      if (existsSync(project.translatedPath)) {
        const rows = TranslatedFileSchema.parse(
          JSON.parse(await readFile(project.translatedPath, 'utf8')),
        );
        const drop = new Set(ids);
        await writeFile(
          project.translatedPath,
          `${JSON.stringify(
            rows.map((line) => (drop.has(line.id) ? { ...line, text_en: '', delivery: '' } : line)),
            null,
            2,
          )}\n`,
          'utf8',
        );
      }
      await translateCommand(name, { force: false });
    } else if (s === 'synthesize') {
      await synthesizeCommand(name, { force: true, ids });
    } else {
      await fitCommand(name, { force: true, ids });
    }
    await clearFailures(project, s, ids);
  }
  const left = await loadFailures(project);
  process.stdout.write(
    left.length === 0
      ? '\nAll recorded failures retried.\n\n'
      : `\n${left.length} failure(s) remain in ${project.failuresPath}\n\n`,
  );
}
