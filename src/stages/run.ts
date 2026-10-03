/**
 * `redub run` walks remaining pipeline stages; `redub status` prints where a
 * project is. Review is the only human step: run writes the CSV and, if the
 * stage is not yet marked complete, imports it unchanged so an unattended pass
 * can continue with UNKNOWN speakers.
 */

import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { log, RedubError } from '../core/log.js';
import { Project } from '../core/project.js';
import { latestRunLogPath, readRunLog, summariseRunLog } from '../core/run-log.js';
import { loadFailures } from '../core/failures.js';
import { STAGES, type StageName } from '../schema/state.js';
import { extractCommand } from './extract.js';
import { fitCommand } from './fit.js';
import { applyAutoGroupToReviewCsv, autoGroupThresholds } from './group-auto.js';
import { mixCommand } from './mix.js';
import { importReviewCommand, reviewCommand } from './review.js';
import { separateCommand } from './separate.js';
import { synthesizeCommand } from './synthesize.js';
import { transcribeCommand } from './transcribe.js';
import { translateCommand } from './translate.js';
import { planVoicesCommand } from './plan-voices.js';
import { needsCloneEnrollment, SpeakersFileSchema, voicesCommand } from './voices.js';

export async function runCommand(
  name: string,
  opts: { force?: boolean; from?: string; until?: string; unattended?: boolean } = {},
): Promise<void> {
  const project = new Project(name);
  await project.readState();

  const from = parseStage(opts.from, 'from') ?? 'extract';
  const until = parseStage(opts.until, 'until') ?? 'mix';
  const fromIdx = STAGES.indexOf(from);
  const untilIdx = STAGES.indexOf(until);
  if (fromIdx > untilIdx) {
    throw new RedubError(`--from ${from} is after --until ${until}.`);
  }

  log.stage('run', `${project.name} ${from} -> ${until}${opts.unattended ? ' (unattended)' : ''}`);

  for (let i = fromIdx; i <= untilIdx; i++) {
    const stage = STAGES[i]!;
    if (stage === 'init') continue;
    log.info('run stage', { stage });
    await runStage(project, stage, opts.force ?? false, opts.unattended === true);
    if (stage === 'plan-voices' && i < untilIdx && !opts.unattended) {
      const pending = await pendingCloneEnrollments(project);
      if (pending.length > 0) {
        process.stdout.write(
          `\nReview ${project.speakersPath}, then enroll clones:\n` +
            `  redub enroll-voices ${project.name}\n` +
            `  redub run ${project.name} --from translate\n\n`,
        );
        return;
      }
    }
  }

  process.stdout.write(`\nRun complete through ${until}.\n\n`);
}

async function runStage(
  project: Project,
  stage: StageName,
  force: boolean,
  unattended: boolean,
): Promise<void> {
  const name = project.name;
  switch (stage) {
    case 'init':
      return;
    case 'extract':
      await extractCommand(name, { force });
      return;
    case 'separate':
      await separateCommand(name, { force });
      return;
    case 'transcribe':
      await transcribeCommand(name, { force });
      return;
    case 'review': {
      await reviewCommand(name, { force });
      if (unattended) {
        const t = await autoGroupThresholds();
        if (t) await applyAutoGroupToReviewCsv(project, t);
      }
      if (!(await project.isStageComplete('review')) || force || unattended) {
        log.info('importing the review CSV so the rest of the run can continue');
        await importReviewCommand(name);
      }
      return;
    }
    case 'plan-voices':
      await planVoicesCommand(name, { force, unattended });
      return;
    case 'translate':
      await translateCommand(name, { force });
      return;
    case 'voices':
      await voicesCommand(name, { force });
      return;
    case 'synthesize':
      await synthesizeCommand(name, { force });
      return;
    case 'fit':
      await fitCommand(name, { force });
      return;
    case 'mix':
      await mixCommand(name, {
        force,
        output: unattended ? project.outputRoughMkvPath : undefined,
      });
      return;
  }
}

export async function statusCommand(name: string): Promise<void> {
  const project = new Project(name);
  const state = await project.readState();

  process.stdout.write(`\n${project.name}  ${project.dir}\n`);
  process.stdout.write(`working video: ${state.workingVideo}\n`);
  if (state.asr?.provider || state.asr?.detectedLanguage) {
    process.stdout.write(
      `asr: ${state.asr.provider ?? 'unset'}` +
        (state.asr.detectedLanguageLabel
          ? `  detected=${state.asr.detectedLanguageLabel}`
          : '') +
        (state.asr.languageHints?.length ? `  language=${state.asr.languageHints.join(',')}` : '') +
        '\n',
    );
  }
  process.stdout.write('\n');

  let firstPending: StageName | undefined;
  for (const stage of STAGES) {
    const rec = state.stages[stage];
    if (rec) {
      const stats = Object.entries(rec.stats)
        .map(([k, v]) => `${k}=${v}`)
        .join(' ');
      process.stdout.write(
        `  ${stage.padEnd(12)} ok   ${rec.completedAt}${stats ? `  ${stats}` : ''}\n`,
      );
    } else {
      if (!firstPending) firstPending = stage;
      process.stdout.write(`  ${stage.padEnd(12)} —\n`);
    }
  }

  if (firstPending) {
    const next = nextHint(project, firstPending);
    process.stdout.write(`\nNext: ${next}\n`);
  } else {
    process.stdout.write(`\nAll stages complete. Output: ${project.outputMkvPath}\n`);
  }

  const fails = await loadFailures(project);
  if (fails.length > 0) {
    process.stdout.write(`\nRecorded failures (${fails.length}): ${project.failuresPath}\n`);
    for (const f of fails.slice(0, 12)) {
      process.stdout.write(`  ${f.stage} id=${f.id}  ${f.error.slice(0, 120)}\n`);
    }
  }

  const logPath = await latestRunLogPath(project);
  if (logPath) {
    const events = await readRunLog(logPath);
    process.stdout.write(`\nLatest run log: ${logPath}\n${summariseRunLog(events)}\n`);
  }
  process.stdout.write('\n');
}

function parseStage(raw: string | undefined, flag: string): StageName | undefined {
  if (!raw) return undefined;
  if ((STAGES as readonly string[]).includes(raw)) return raw as StageName;
  throw new RedubError(
    `--${flag} ${JSON.stringify(raw)} is not a stage.`,
    `Stages: ${STAGES.join(', ')}`,
  );
}

function nextHint(project: Project, stage: StageName): string {
  const n = project.name;
  if (stage === 'review' && existsSync(project.reviewCsvPath)) {
    return `redub import-review ${n}`;
  }
  if (stage === 'plan-voices') return `redub plan-voices ${n}`;
  return `redub ${stage} ${n}`;
}

async function pendingCloneEnrollments(project: Project): Promise<string[]> {
  if (!existsSync(project.speakersPath)) return [];
  try {
    const file = SpeakersFileSchema.parse(JSON.parse(await readFile(project.speakersPath, 'utf8')));
    return file.assignments.filter(needsCloneEnrollment).map((a) => a.speaker);
  } catch {
    return [];
  }
}
