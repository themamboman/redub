/**
 * Project directory layout and state.json handling.
 *
 * Every stage reads the previous stage's files and writes its own, so stages are
 * resumable: if a stage is already recorded in state.json and its outputs exist,
 * it is skipped unless --force is passed.
 */

import { existsSync } from 'node:fs';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { repoRoot } from './config.js';
import { log, RedubError } from './log.js';
import { StateSchema, type StageName, type State } from '../schema/state.js';

export const REDUB_VERSION = '0.1.0';

/** Reject names that would escape the projects directory or break on Windows. */
const SAFE_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;

export function projectsRoot(): string {
  return join(repoRoot(), 'projects');
}

export class Project {
  readonly name: string;
  readonly dir: string;

  constructor(name: string) {
    if (!SAFE_NAME.test(name)) {
      throw new RedubError(
        `Invalid project name ${JSON.stringify(name)}.`,
        'Use letters, digits, dot, dash or underscore, starting with a letter or digit.',
      );
    }
    this.name = name;
    this.dir = join(projectsRoot(), name);
  }

  path(...parts: string[]): string {
    return join(this.dir, ...parts);
  }

  // Stage artifacts, named once here so stages never hardcode filenames.
  get statePath(): string {
    return this.path('state.json');
  }
  get clipPath(): string {
    return this.path('clip.mkv');
  }
  get audioPath(): string {
    return this.path('audio.wav');
  }
  get dialoguePath(): string {
    return this.path('dialogue.wav');
  }
  get backgroundPath(): string {
    return this.path('background.wav');
  }
  get asrDir(): string {
    return this.path('asr');
  }
  /** Mono 16 kHz FLAC downmix of the dialogue stem: the file sent to ASR. */
  get asrInputPath(): string {
    return this.path('asr', 'input.flac');
  }
  /**
   * The provider's response exactly as received, written before anything parses
   * it. Archived so that reshaping segments - the setting most worth tuning -
   * never re-bills ASR, and so a schema surprise can be inspected rather than
   * guessed at.
   */
  get rawTranscriptPath(): string {
    return this.path('asr', 'raw.json');
  }
  /**
   * Per-request API responses for the chunked provider, kept separately because
   * that path assembles many responses into one document; raw.json is the
   * assembled result, this is what actually came back over the wire.
   */
  get rawResponsesPath(): string {
    return this.path('asr', 'responses.json');
  }
  /**
   * Word-level timings, kept out of segments.json because they are bulky and
   * only stage 9 needs them: knowing where the words fall is what allows a line
   * to be shortened at a real boundary rather than an arbitrary one.
   */
  get wordsPath(): string {
    return this.path('asr', 'words.json');
  }
  get segmentsPath(): string {
    return this.path('segments.json');
  }
  get reviewCsvPath(): string {
    return this.path('segments.review.csv');
  }
  /** Suggested child rows for flagged long segments; not imported until accepted. */
  get splitsCsvPath(): string {
    return this.path('segments.splits.csv');
  }
  get groupScoresPath(): string {
    return this.path('asr', 'group-scores.json');
  }
  get speakerMapPath(): string {
    return this.path('speakers.map.csv');
  }
  get speakerSamplesDir(): string {
    return this.path('review', 'samples');
  }
  get translatedPath(): string {
    return this.path('translated.json');
  }
  get speakersPath(): string {
    return this.path('speakers.json');
  }
  get linesDir(): string {
    return this.path('lines');
  }
  get fittedDir(): string {
    return this.path('fitted');
  }
  get cacheDir(): string {
    return this.path('.cache');
  }
  get lockPath(): string {
    return this.path('.lock');
  }
  get fitReportPath(): string {
    return this.path('fit-report.json');
  }
  get dubWavPath(): string {
    return this.path('dub_en.wav');
  }
  get outputMkvPath(): string {
    return this.path(`${this.name}.redub.mkv`);
  }
  get outputRoughMkvPath(): string {
    return this.path(`${this.name}.redub-rough.mkv`);
  }
  get failuresPath(): string {
    return this.path('failures.json');
  }
  get logsDir(): string {
    return this.path('logs');
  }
  get mixBlocksDir(): string {
    return this.path('.cache', 'mix-blocks');
  }
  get referenceEngPath(): string {
    return this.path('reference_eng.wav');
  }
  get embeddingsPath(): string {
    return this.path('asr', 'embeddings.json');
  }
  get diarizeCheckPath(): string {
    return this.path('asr', 'diarize-check.json');
  }
  get diarizeDiagnosePath(): string {
    return this.path('asr', 'diarize-diagnose.json');
  }
  get embedWindowsPath(): string {
    return this.path('asr', 'embed-windows.json');
  }
  get pyannotePath(): string {
    return this.path('asr', 'pyannote.json');
  }
  get resegmentedPath(): string {
    return this.path('asr', 'resegmented.json');
  }
  get resegEmbeddingsPath(): string {
    return this.path('asr', 'reseg-embeddings.json');
  }
  get resegSamplesDir(): string {
    return this.path('review', 'samples', 'reseg');
  }
  get pyannoteSamplesDir(): string {
    return this.path('review', 'samples', 'pyannote');
  }
  get reviewPreviewPath(): string {
    return this.path('review', 'preview.mp4');
  }
  rawSpeakersPath(count: number): string {
    return this.path('asr', `raw-speakers-${count}.json`);
  }

  exists(): boolean {
    return existsSync(this.statePath);
  }

  async ensureDir(): Promise<void> {
    await mkdir(this.dir, { recursive: true });
  }

  async readState(): Promise<State> {
    if (!this.exists()) {
      throw new RedubError(
        `Project ${JSON.stringify(this.name)} not found at ${this.dir}.`,
        `Run: redub init ${this.name} <videoPath>`,
      );
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(await readFile(this.statePath, 'utf8'));
    } catch (err) {
      throw new RedubError(`state.json is unreadable: ${(err as Error).message}`);
    }
    const result = StateSchema.safeParse(parsed);
    if (!result.success) {
      const issues = result.error.issues
        .map((i) => `  ${i.path.join('.') || '(root)'}: ${i.message}`)
        .join('\n');
      throw new RedubError(`state.json failed validation:\n${issues}`);
    }
    return result.data;
  }

  /** Atomic write, so an interrupted run cannot leave a truncated state.json. */
  async writeState(state: State): Promise<void> {
    await this.ensureDir();
    const tmp = `${this.statePath}.tmp`;
    await writeFile(tmp, `${JSON.stringify(state, null, 2)}\n`, 'utf8');
    await rename(tmp, this.statePath);
  }

  async markStage(
    stage: StageName,
    stats: Record<string, string | number | boolean> = {},
  ): Promise<void> {
    const state = await this.readState();
    state.stages[stage] = { completedAt: new Date().toISOString(), stats };
    await this.writeState(state);
    log.debug('stage recorded', { stage, ...stats });
  }

  async isStageComplete(stage: StageName): Promise<boolean> {
    if (!this.exists()) return false;
    const state = await this.readState();
    return state.stages[stage] !== undefined;
  }
}

/**
 * Decide whether a stage should run.
 *
 * A stage is skipped when it is recorded complete AND all of its declared
 * outputs are still on disk. Checking the files too means deleting an artifact
 * is enough to trigger a redo, which is friendlier than requiring --force.
 */
export async function shouldSkip(
  project: Project,
  stage: StageName,
  outputs: string[],
  force: boolean,
): Promise<boolean> {
  if (force) return false;
  if (!(await project.isStageComplete(stage))) return false;
  const missing = outputs.filter((f) => !existsSync(f));
  if (missing.length > 0) {
    log.debug('stage marked complete but outputs missing, will rerun', {
      stage,
      missing: missing.length,
    });
    return false;
  }
  return true;
}

/** Resolve a user-supplied media path and confirm it exists. */
export function resolveInputPath(p: string): string {
  const full = resolve(process.cwd(), p);
  if (!existsSync(full)) {
    throw new RedubError(`Input file not found: ${full}`);
  }
  return full;
}
