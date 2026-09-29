/**
 * Stage 3: separate - split audio.wav into dialogue.wav and background.wav.
 *
 * By far the slowest local stage, and the one most sensitive to hardware. On the
 * reference machine, MDX-Net through DirectML runs at 0.43x realtime (faster than
 * realtime) while the same model on CPU runs at 2.58x, so which path is taken
 * decides whether a feature film takes 50 minutes or 5 hours. The stage reports
 * the provider it actually got, because a silent fall back to CPU is the main way
 * this goes wrong.
 *
 * Also exposes `separate-only`, which runs just this stage against any WAV
 * without needing a project. That is how separation is offloaded to a rented
 * Linux GPU box: run it there, copy the two stems back into projects/<name>/,
 * and every later stage proceeds without re-separating.
 */

import { existsSync } from 'node:fs';
import { mkdir, stat } from 'node:fs/promises';
import { basename, dirname, join, resolve } from 'node:path';
import { loadConfig, repoRoot } from '../core/config.js';
import { duration } from '../core/ffmpeg.js';
import { withProjectLock } from '../core/lock.js';
import { log, RedubError } from '../core/log.js';
import { Project, shouldSkip } from '../core/project.js';
import { runPython } from '../core/python.js';
import type { Config } from '../schema/config.js';
import { fmtDuration } from './init.js';

/**
 * Measured wall-clock cost as a multiple of audio duration.
 *
 * From benchmarks on this machine against a 30-second excerpt. Only an
 * order-of-magnitude guide, but the spread between options is wide enough to
 * change which one you should pick, and a stage that may run for hours needs to
 * say so before it starts rather than looking like a hang.
 */
function estimateSlowdown(backend: string, model: string, gpu: boolean): number | undefined {
  if (backend === 'demucs') {
    // demucs is torch-based, so DirectML does not apply; CPU either way here.
    return model.endsWith('_ft') ? 11 : 3;
  }
  if (backend === 'audio-separator') {
    const roformer = /roformer/i.test(model);
    if (roformer) return gpu ? 2 : 35;
    return gpu ? 0.45 : 2.6;
  }
  return undefined;
}

/** Arguments shared by the project stage and separate-only. */
function buildPythonArgs(
  config: Config,
  input: string,
  outDialogue: string,
  outBackground: string,
  chunkDir: string,
  overrides: { backend?: string; model?: string; device?: string; chunkSeconds?: number },
): string[] {
  const backend = overrides.backend ?? config.separation.backend;
  const model =
    overrides.model ??
    (backend === 'audio-separator'
      ? config.separation.audioSeparatorModel
      : config.separation.demucsModel);

  const args = [
    '--input', input,
    '--out-dialogue', outDialogue,
    '--out-background', outBackground,
    '--backend', backend,
    '--model', model,
    '--model-dir', resolve(repoRoot(), config.separation.audioSeparatorModelDir),
    '--device', overrides.device ?? config.separation.device,
    '--sample-rate', String(config.audio.workSampleRate),
    '--crossfade-seconds', String(config.separation.crossfadeSeconds),
    '--segment-size', String(config.separation.segmentSize),
    '--demucs-segment', String(config.separation.demucsSegment),
    '--chunk-dir', chunkDir,
  ];

  const chunkSeconds = overrides.chunkSeconds ?? config.separation.chunkSeconds;
  if (chunkSeconds > 0) args.push('--chunk-seconds', String(chunkSeconds));
  if (config.separation.threads > 0) args.push('--threads', String(config.separation.threads));
  if (config.separation.keepChunks) args.push('--keep-chunks');
  if (config.separation.duckCenterDuringSpeech) args.push('--duck-center');

  return args;
}

interface RunOutcome {
  provider: string;
  chunks: number;
  cpuFallbacks: number;
  failedChunks: number;
  reusedChunks: number;
}

/** Run the Python helper, forwarding progress and collecting the outcome. */
async function runSeparation(args: string[]): Promise<RunOutcome> {
  const outcome: RunOutcome = {
    provider: 'unknown',
    chunks: 1,
    cpuFallbacks: 0,
    failedChunks: 0,
    reusedChunks: 0,
  };

  await runPython('separate.py', args, {
    onEvent: (ev) => {
      switch (ev.event) {
        case 'hardware': {
          const gpu = ev.gpu ? `${String(ev.gpu)} (${String(ev.vram_gb)} GB)` : 'none';
          log.info('hardware', {
            cores: `${String(ev.physical_cores)} physical`,
            threads: String(ev.threads),
            avx2: String(ev.avx2),
            gpu,
            onnx: String(ev.onnx_version ?? 'n/a'),
          });
          break;
        }
        case 'chunk_plan':
          outcome.chunks = Number(ev.chunks ?? 1);
          log.info('chunk plan', {
            chunks: String(ev.chunks),
            chunkSeconds: String(ev.chunk_seconds),
            crossfadeSeconds: String(ev.crossfade_seconds),
            provider: String(ev.provider),
          });
          break;
        case 'provider': {
          // The provider the ONNX session actually bound to, read back from the
          // session itself rather than inferred from what was requested.
          const active = Array.isArray(ev.active) ? ev.active.join(', ') : String(ev.active);
          log.info('onnx session', { requested: String(ev.requested), active });
          break;
        }
        case 'progress': {
          const pct = typeof ev.pct === 'number' ? `${ev.pct.toFixed(0)}%` : '';
          log.progress(`${pct} ${String(ev.message ?? '')}`.trim());
          break;
        }
        case 'log': {
          const message = String(ev.message ?? '');
          const level = String(ev.level ?? 'debug');
          if (level === 'error') {
            log.progressDone();
            log.error(message);
          } else if (level === 'warn') {
            log.progressDone();
            log.warn(message);
          } else {
            log.debug('separate', { message });
          }
          break;
        }
        case 'stem_check': {
          const ok = ev.ok === true;
          log.info('stem check against source', {
            ok,
            reconSnrDb: String(ev.recon_snr_db),
            speechAttenDb: String(ev.speech_atten_db),
            speechOk: String(ev.speech_ok),
            mfxLossDb: String(ev.mfx_loss_db ?? ''),
            mfxVsAdjacentDb: String(ev.mfx_speech_vs_adjacent_db ?? ''),
            backgroundVsMixSnrDb: String(ev.background_vs_mix_snr_db),
          });
          if (!ok) {
            log.progressDone();
            log.error(String(ev.report ?? 'stems failed the source-relative check'));
          } else {
            log.info('stems isolate dialogue from the mix');
          }
          break;
        }
        case 'done':
          log.progressDone();
          outcome.provider = String(ev.provider ?? 'unknown');
          outcome.chunks = Number(ev.chunks ?? outcome.chunks);
          outcome.cpuFallbacks = Number(ev.cpu_fallbacks ?? 0);
          outcome.failedChunks = Number(ev.failed_chunks ?? 0);
          outcome.reusedChunks = Number(ev.reused_chunks ?? 0);
          break;
      }
    },
  });
  log.progressDone();
  return outcome;
}

function describeProvider(provider: string): string {
  if (provider === 'DmlExecutionProvider') return 'DirectML (GPU)';
  if (provider === 'CUDAExecutionProvider') return 'CUDA (GPU)';
  if (provider === 'CPUExecutionProvider') return 'CPU';
  return provider;
}

export async function separateCommand(
  name: string,
  opts: {
    force?: boolean;
    backend?: 'audio-separator' | 'demucs';
    device?: string;
    chunkSeconds?: number;
  },
): Promise<void> {
  const project = new Project(name);
  await project.readState();
  const { config } = await loadConfig();

  const outputs = [project.dialoguePath, project.backgroundPath];
  if (await shouldSkip(project, 'separate', outputs, opts.force ?? false)) {
    log.info('separate already done, skipping', { hint: 'pass --force to redo' });
    return;
  }

  // Separation writes the same output files every run, so two concurrent runs
  // corrupt each other's stems. The lock turns that into a clear message.
  await withProjectLock(project.lockPath, 'separate', async () => {
    const backend = opts.backend ?? config.separation.backend;
    const model =
      backend === 'audio-separator'
        ? config.separation.audioSeparatorModel
        : config.separation.demucsModel;
    const device = opts.device ?? config.separation.device;

    const audioSeconds = await duration(project.audioPath, config.ffmpeg);
    log.stage('separate', `${backend} (${model}) on ${fmtDuration(audioSeconds)} of audio`);

    const gpu = device !== 'cpu';
    const ratio = estimateSlowdown(backend, model, gpu);
    if (ratio !== undefined) {
      const estimate = audioSeconds * ratio;
      log.info(
        `rough estimate: ${fmtDuration(estimate)} (about ${ratio}x realtime, ` +
          `assuming ${gpu ? 'GPU' : 'CPU'})`,
      );
      if (estimate > 3600) {
        log.warn('that is over an hour', {
          hint: 'try a short clip first: redub init <name> <video> --start 00:44:20 --duration 120',
        });
      }
    }

    const started = Date.now();
    const args = buildPythonArgs(
      config,
      project.audioPath,
      project.dialoguePath,
      project.backgroundPath,
      project.path('.chunks'),
      { backend, model, device, chunkSeconds: opts.chunkSeconds },
    );
    const outcome = await runSeparation(args);
    const elapsed = (Date.now() - started) / 1000;

    const [dialogueSize, backgroundSize] = await Promise.all([
      stat(project.dialoguePath).then((s) => s.size),
      stat(project.backgroundPath).then((s) => s.size),
    ]);

    await project.markStage('separate', {
      backend,
      model,
      provider: outcome.provider,
      chunks: outcome.chunks,
      cpuFallbacks: outcome.cpuFallbacks,
      elapsedSeconds: Math.round(elapsed),
      dialogueBytes: dialogueSize,
      backgroundBytes: backgroundSize,
    });

    const realtime = Math.round((elapsed / audioSeconds) * 100) / 100;
    log.info('separation complete', {
      elapsedSeconds: Math.round(elapsed),
      ratio: realtime,
      provider: outcome.provider,
    });

    let notes = '';
    if (outcome.cpuFallbacks > 0) {
      notes +=
        `\n  ${outcome.cpuFallbacks} chunk(s) fell back to CPU after a GPU error.\n` +
        `  Output is complete, but the run was slower than it should have been.\n`;
    }
    if (outcome.failedChunks > 0) {
      notes +=
        `\n  ${outcome.failedChunks} chunk(s) failed on every provider and are silent.\n` +
        `  Re-run with --force to retry them.\n`;
    }

    process.stdout.write(
      `\nSeparated with ${backend} on ${describeProvider(outcome.provider)} ` +
        `in ${fmtDuration(elapsed)} (${realtime}x realtime)\n` +
        `  dialogue    ${project.dialoguePath}\n` +
        `  background  ${project.backgroundPath}\n` +
        notes +
        `\nListen to both before continuing. Music bleed into dialogue.wav, or\n` +
        `dialogue bleeding into background.wav, will degrade every later stage.\n` +
        `\nNext: redub transcribe ${name}\n`,
    );
  });
}

/**
 * `redub separate-only <input.wav>` - stage 3 with no project.
 *
 * The point is portability: run this on a machine with a real GPU, then copy the
 * two stems into projects/<name>/ on the main machine. Every later stage reads
 * dialogue.wav and background.wav from disk and never checks how they were made,
 * so a copied-in pair is indistinguishable from a locally separated one.
 */
export async function separateOnlyCommand(
  input: string,
  opts: {
    outDir?: string;
    backend?: 'audio-separator' | 'demucs';
    model?: string;
    device?: string;
    chunkSeconds?: number;
    project?: string;
  },
): Promise<void> {
  const { config } = await loadConfig();

  const inputPath = resolve(process.cwd(), input);
  if (!existsSync(inputPath)) {
    throw new RedubError(`Input file not found: ${inputPath}`);
  }

  // Writing straight into a project directory is the common case when running
  // this locally, so accept a project name as a shorthand for the output dir.
  let outDir: string;
  if (opts.project) {
    outDir = new Project(opts.project).dir;
  } else if (opts.outDir) {
    outDir = resolve(process.cwd(), opts.outDir);
  } else {
    outDir = dirname(inputPath);
  }
  await mkdir(outDir, { recursive: true });

  const outDialogue = join(outDir, 'dialogue.wav');
  const outBackground = join(outDir, 'background.wav');

  const backend = opts.backend ?? config.separation.backend;
  const model =
    opts.model ??
    (backend === 'audio-separator'
      ? config.separation.audioSeparatorModel
      : config.separation.demucsModel);
  const device = opts.device ?? config.separation.device;

  const audioSeconds = await duration(inputPath, config.ffmpeg);
  log.stage('separate-only', `${backend} (${model}) on ${fmtDuration(audioSeconds)} of audio`);

  const ratio = estimateSlowdown(backend, model, device !== 'cpu');
  if (ratio !== undefined) {
    log.info(`rough estimate: ${fmtDuration(audioSeconds * ratio)} (about ${ratio}x realtime)`);
  }

  const started = Date.now();
  const args = buildPythonArgs(config, inputPath, outDialogue, outBackground,
    join(outDir, '.chunks'), { backend, model, device, chunkSeconds: opts.chunkSeconds });
  const outcome = await runSeparation(args);
  const elapsed = (Date.now() - started) / 1000;
  const realtime = Math.round((elapsed / audioSeconds) * 100) / 100;

  process.stdout.write(
    `\nSeparated ${basename(inputPath)} on ${describeProvider(outcome.provider)} ` +
      `in ${fmtDuration(elapsed)} (${realtime}x realtime)\n` +
      `  dialogue    ${outDialogue}\n` +
      `  background  ${outBackground}\n` +
      (outcome.cpuFallbacks > 0
        ? `  ${outcome.cpuFallbacks} chunk(s) fell back to CPU\n`
        : '') +
      (outcome.failedChunks > 0
        ? `  ${outcome.failedChunks} chunk(s) failed entirely and are silent\n`
        : '') +
      `\nCopy both files into projects/<name>/ on the main machine, then continue\n` +
      `from stage 4. Later stages never re-run separation.\n`,
  );
}
