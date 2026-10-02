/**
 * `redub doctor` - environment preflight.
 *
 * The important check here is ffmpeg. There are commonly several ffmpeg builds
 * on a machine and the one first on PATH is often an old one lacking ffprobe or
 * the rubberband filter. Rather than failing obscurely in stage 9, doctor
 * reports which binary was chosen, where that choice came from, and what the
 * build can actually do.
 */

import { execa } from 'execa';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  envWithFfmpegOnPath,
  getToolchain,
  OPTIONAL_FILTERS,
  REQUIRED_ENCODERS,
  REQUIRED_FILTERS,
  resetToolchainCache,
} from '../core/binaries.js';
import {
  loadConfig,
  repoRoot,
  resolvePython,
  resolveWhisperPython,
  venvDirCandidates,
  venvPython,
} from '../core/config.js';
import { setupVenvCommand } from '../core/python.js';
import { resolveEndpoints } from '../core/endpoints.js';
import { log } from '../core/log.js';
import { describeStorageStatus, openStorage, probeStorage, storageConfigured, storageKind } from '../core/storage.js';
import { inspectR2, r2Configured } from '../core/r2.js';

interface Check {
  name: string;
  ok: boolean;
  detail: string;
  hint?: string;
}

/** Map a Python module label to the config value that selects it. */
function labelToBackend(label: string): string {
  return label === 'audio_separator' ? 'audio-separator' : 'demucs';
}

function render(checks: Check[]): void {
  const width = Math.max(...checks.map((c) => c.name.length));
  for (const c of checks) {
    const mark = c.ok ? 'ok  ' : 'FAIL';
    process.stdout.write(`  [${mark}] ${c.name.padEnd(width)}  ${c.detail}\n`);
    if (!c.ok && c.hint) process.stdout.write(`         ${'.'.repeat(width)}  ${c.hint}\n`);
  }
}

export async function doctorCommand(): Promise<void> {
  const checks: Check[] = [];
  resetToolchainCache();

  const { config, models } = await loadConfig();
  checks.push({ name: 'config files', ok: true, detail: 'config, models and glossary all valid' });

  // --- ffmpeg / ffprobe ---
  let ffmpegPath: string | undefined;
  let rubberband = false;
  try {
    const tc = await getToolchain(config.ffmpeg);
    ffmpegPath = tc.ffmpeg.path;
    rubberband = tc.filters.has('rubberband');

    checks.push({
      name: 'ffmpeg',
      ok: true,
      detail: `${tc.ffmpeg.path} (via ${tc.ffmpeg.source}) - ${tc.ffmpeg.versionLine}`,
    });
    checks.push({
      name: 'ffprobe',
      ok: true,
      detail: `${tc.ffprobe.path} (via ${tc.ffprobe.source}) - ${tc.ffprobe.versionLine}`,
    });
    checks.push({
      name: 'same build',
      ok: tc.ffmpeg.buildId === tc.ffprobe.buildId,
      detail:
        tc.ffmpeg.buildId === tc.ffprobe.buildId
          ? tc.ffmpeg.buildId
          : `ffmpeg=${tc.ffmpeg.buildId} ffprobe=${tc.ffprobe.buildId}`,
      hint: 'Point FFMPEG_PATH and FFPROBE_PATH at binaries from one build.',
    });

    const missingRequired = REQUIRED_FILTERS.filter((f) => !tc.filters.has(f));
    checks.push({
      name: 'required filters',
      ok: missingRequired.length === 0,
      detail:
        missingRequired.length === 0
          ? REQUIRED_FILTERS.join(', ')
          : `missing: ${missingRequired.join(', ')}`,
      hint: 'Install a current ffmpeg build and set FFMPEG_PATH.',
    });

    const missingOptional = OPTIONAL_FILTERS.filter((f) => !tc.filters.has(f));
    checks.push({
      name: 'rubberband',
      ok: true,
      detail: rubberband
        ? 'available - stage 9 will time-compress with pitch preserved'
        : `not in this build (${missingOptional.join(', ')}); stage 9 falls back to atempo`,
    });

    // Filters and encoders are independent: a build can have every filter and
    // still omit libopus, since the lossy encoders are external libraries.
    const missingEncoders = REQUIRED_ENCODERS.filter((e) => !tc.encoders.has(e));
    checks.push({
      name: 'required encoders',
      ok: missingEncoders.length === 0,
      detail:
        missingEncoders.length === 0
          ? `${REQUIRED_ENCODERS.join(', ')} - stage 4 uploads FLAC`
          : `missing: ${missingEncoders.join(', ')}`,
      hint: 'Stage 4 encodes the ASR upload as FLAC. Use a fuller ffmpeg build.',
    });

    const hasOpus = tc.encoders.has('libopus');
    checks.push({
      name: 'libopus',
      ok: true,
      detail: hasOpus
        ? 'available - the chunked ASR fallback can use Opus'
        : 'not in this build; the chunked ASR fallback would need libmp3lame instead',
    });

    // A shared build depends on its DLLs sitting beside the exe. Warn if the
    // binary looks relocated, since that failure mode is confusing.
    if (/win32/.test(process.platform) && ffmpegPath) {
      const dir = resolve(ffmpegPath, '..');
      const sharedHint = ['avcodec', 'avfilter', 'avutil'].some((n) =>
        existsSync(resolve(dir, `${n}-60.dll`)) ||
        existsSync(resolve(dir, `${n}-61.dll`)) ||
        existsSync(resolve(dir, `${n}-62.dll`)) ||
        existsSync(resolve(dir, `${n}-11.dll`)),
      );
      log.debug('ffmpeg directory', { dir, looksShared: sharedHint });
    }
  } catch (err) {
    checks.push({
      name: 'ffmpeg',
      ok: false,
      detail: (err as Error).message,
      hint: 'Set FFMPEG_PATH and FFPROBE_PATH in .env. See .env.example.',
    });
  }

  // --- Python, and crucially which ffmpeg Python itself sees ---
  const python = resolvePython(config);
  try {
    const { stdout } = await execa(python, ['--version'], { timeout: 20_000 });
    const version = stdout.trim();
    const m = /(\d+)\.(\d+)/.exec(version);
    const major = Number(m?.[1] ?? 0);
    const minor = Number(m?.[2] ?? 0);
    const okVersion = major > 3 || (major === 3 && minor >= 10);
    checks.push({
      name: 'python',
      ok: okVersion,
      detail: `${python} - ${version}`,
      hint: 'Python 3.10 or newer is required for stem separation.',
    });

    // Confirm the PATH prepend actually takes effect for child processes,
    // rather than assuming it. This is the check that catches Python quietly
    // using a different ffmpeg than Node does.
    if (ffmpegPath) {
      const { stdout: seen } = await execa(
        python,
        ['-c', 'import shutil,sys; sys.stdout.write(shutil.which("ffmpeg") or "NONE")'],
        { env: envWithFfmpegOnPath(ffmpegPath), timeout: 20_000, extendEnv: false },
      );
      const matches =
        seen !== 'NONE' && resolve(seen).toLowerCase() === resolve(ffmpegPath).toLowerCase();
      checks.push({
        name: 'python ffmpeg',
        ok: matches,
        detail: matches
          ? `python resolves the same ffmpeg (${seen})`
          : `python would use ${seen}, expected ${ffmpegPath}`,
        hint: 'Stem separation would use the wrong ffmpeg. Check FFMPEG_PATH.',
      });
    }
  } catch {
    checks.push({
      name: 'python',
      ok: false,
      detail: `could not run ${python}`,
      hint: 'Create the venv (see README) or set PYTHON_PATH.',
    });
  }

  // --- venv and separation deps ---
  const venvPy = venvPython(config.python.venvDir);
  const venv = venvPy ? resolve(venvPy, '..', '..') : venvDirCandidates(config.python.venvDir)[0]!;
  const venvExists = venvPy !== undefined;
  checks.push({
    name: 'python venv',
    ok: venvExists,
    detail: venvExists ? venv : `not created at ${venv}`,
    hint: `Build it with: ${setupVenvCommand()}`,
  });

  if (venvExists) {
    // Import the symbol each backend actually uses, not just the top-level
    // package. audio-separator has shipped undeclared transitive imports, so a
    // bare `import audio_separator` can succeed while the real entry point
    // fails, which would make doctor pass and stage 3 fail.
    const probes: Array<[string, string]> = [
      ['audio_separator', 'from audio_separator.separator import Separator'],
      ['demucs', 'import demucs.separate'],
    ];
    for (const [label, stmt] of probes) {
      try {
        await execa(python, ['-c', stmt], { timeout: 120_000 });
        checks.push({ name: `python: ${label}`, ok: true, detail: 'imports cleanly' });
      } catch (err) {
        const stderr = String((err as { stderr?: string }).stderr ?? '');
        const cause = /(\w*Error: .*)$/m.exec(stderr.trim())?.[1] ?? 'import failed';
        checks.push({
          name: `python: ${label}`,
          ok: config.separation.backend !== labelToBackend(label),
          detail: cause.slice(0, 140),
          hint: `Needed because separation.backend is "${config.separation.backend}".`,
        });
      }
    }

    // faster-whisper must NOT be here. It depends on plain onnxruntime, which
    // displaces the DirectML build and costs ~6x on separation, so its presence
    // in this environment is the cause rather than a symptom.
    let whisperLeaked = false;
    try {
      await execa(python, ['-c', 'import faster_whisper'], { timeout: 120_000 });
      whisperLeaked = true;
    } catch {
      whisperLeaked = false;
    }
    checks.push({
      name: 'separation venv is clean',
      ok: !whisperLeaked,
      detail: whisperLeaked
        ? 'faster-whisper is installed here, which pulls plain onnxruntime and breaks DirectML'
        : 'no faster-whisper, so nothing pulls in plain onnxruntime',
      hint:
        'Remove it from this venv and use the dedicated one: ' +
        `pip uninstall -y faster-whisper && ${setupVenvCommand('whisper')}`,
    });
  }

  // --- optional local ASR environment, checked independently ---
  await checkWhisperVenv(checks, config, models);

  // --- ONNX Runtime and GPU acceleration ---
  //
  // Separation speed hinges entirely on this. On the reference machine MDX-Net
  // runs at 0.43x realtime on DirectML and 2.58x on CPU, so a silently broken
  // DirectML install turns a 50-minute job into a 5-hour one with no error.
  if (venvExists) {
    await checkOnnxRuntime(checks, python, config);
    await checkStemMath(checks, python);
  }

  // --- credentials: presence only, never values ---
  const dashscope = Boolean(process.env.DASHSCOPE_API_KEY?.trim());
  checks.push({
    name: 'DASHSCOPE_API_KEY',
    ok: dashscope,
    detail: dashscope ? 'set' : 'not set',
    hint: 'Required from stage 4 onward. Use a Singapore-region key.',
  });

  // Which host every API call will go to, resolved the same way the stages do.
  try {
    const endpoints = resolveEndpoints(models.endpoints);
    checks.push({
      name: 'API host',
      ok: true,
      detail: `${endpoints.host} (${endpoints.fromEnv ? 'from DASHSCOPE_HOST' : 'default; set DASHSCOPE_HOST to override'})`,
    });
    log.debug('endpoints', {
      asr: endpoints.asrTranscription,
      llm: endpoints.compatibleMode,
    });
  } catch (err) {
    checks.push({
      name: 'API host',
      ok: false,
      detail: (err as Error).message,
      hint: (err as { hint?: string }).hint,
    });
  }

  const storageCopy = describeStorageStatus({
    filetrans: models.asr.filetrans.model,
    chunked: models.asr.chunked.model,
  });
  checks.push(storageCopy);

  if (storageKind() === 'r2' && r2Configured()) {
    const inspect = await inspectR2();
    const visibleNote =
      inspect.configuredBucketVisible === null
        ? inspect.listDetail
        : inspect.configuredBucketVisible
          ? `${inspect.configuredBucket} is in the token's bucket list`
          : `${inspect.configuredBucket} is NOT in the token's bucket list (${inspect.listDetail})`;
    checks.push({
      name: 'R2 bucket',
      ok: inspect.headOk,
      detail: `R2_BUCKET=${inspect.configuredBucket}. ${inspect.headDetail}. ${visibleNote}`,
      hint: inspect.headOk
        ? undefined
        : 'Set R2_BUCKET to a bucket this token can HeadBucket. Dashboard name must match exactly.',
    });
  }

  if (storageConfigured()) {
    const storage = openStorage();
    if (storage) {
      log.info('probing object storage', { provider: storage.kind, bucket: storage.bucket });
      const probe = await probeStorage(storage, config.oss.prefix);
      checks.push({
        name: 'storage probe',
        ok: probe.ok,
        detail: probe.detail,
        hint: probe.hint,
      });
    }
  } else {
    log.debug('skipping the storage probe', {
      reason: 'the selected STORAGE_PROVIDER is not fully configured',
    });
  }

  process.stdout.write('\nredub doctor\n\n');
  render(checks);

  const failed = checks.filter((c) => !c.ok);
  process.stdout.write(
    failed.length === 0
      ? '\nAll checks passed.\n'
      : `\n${failed.length} check(s) need attention.\n`,
  );

  const fatal = new Set([
    'ffmpeg',
    'required filters',
    // A duplicate ONNX Runtime silently costs ~6x on separation, and which one
    // wins is not predictable, so treat it as fatal rather than advisory.
    'required encoders',
    'API host',
    'storage probe',
    'onnxruntime packages',
    'gpu acceleration',
    // faster-whisper in the separation venv is the root cause of the DirectML
    // conflict, not a warning.
    'separation venv is clean',
    'separation stem math',
  ]);
  if (failed.some((c) => fatal.has(c.name))) {
    process.exitCode = 1;
  }
}

/**
 * Check the optional local-ASR environment on its own terms.
 *
 * Deliberately a separate environment from the separation one, so it is checked
 * separately too: plain onnxruntime is correct and expected here, and would be a
 * failure over there. Absent is fine unless config actually selects local ASR.
 */
async function checkWhisperVenv(
  checks: Check[],
  config: Awaited<ReturnType<typeof loadConfig>>['config'],
  models: Awaited<ReturnType<typeof loadConfig>>['models'],
): Promise<void> {
  const required = models.asr.provider === 'whisperLocal';
  const python = resolveWhisperPython(config);

  if (!python) {
    checks.push({
      name: 'local ASR venv',
      ok: !required,
      detail: required
        ? `not created at ${config.python.whisperVenvDir}, but asr.provider is "whisperLocal"`
        : `not created (optional; asr.provider is "${models.asr.provider}")`,
      hint: `Build it with: ${setupVenvCommand('whisper')}`,
    });
    return;
  }

  try {
    await execa(python, ['-c', 'from faster_whisper import WhisperModel'], {
      timeout: 180_000,
    });
    checks.push({
      name: 'local ASR venv',
      ok: true,
      detail: `${python} - faster-whisper imports cleanly`,
    });
  } catch (err) {
    const stderr = String((err as { stderr?: string }).stderr ?? '');
    const cause = /(\w*Error: .*)$/m.exec(stderr.trim())?.[1] ?? 'import failed';
    checks.push({
      name: 'local ASR venv',
      ok: !required,
      detail: cause.slice(0, 140),
      hint: `Rebuild with: ${setupVenvCommand('whisper', true)}`,
    });
  }
}

async function checkStemMath(checks: Check[], python: string): Promise<void> {
  const script = resolve(repoRoot(), 'python/test_stem_check.py');
  try {
    await execa(python, [script], { timeout: 60_000 });
    checks.push({
      name: 'separation stem math',
      ok: true,
      detail: 'MDX *peak recovery and source-relative gate',
    });
  } catch (err) {
    const stderr = String((err as { stderr?: string }).stderr ?? (err as Error).message);
    checks.push({
      name: 'separation stem math',
      ok: false,
      detail: stderr.trim().split(/\r?\n/).slice(-4).join(' ').slice(0, 200),
      hint: 'python/test_stem_check.py must pass; it is the check that would have caught mix-like backgrounds.',
    });
  }
}

interface HardwareSummary {
  avx2: boolean;
  physical_cores: number;
  logical_cores: number;
  gpus: Array<{ name: string; vram_bytes: number; vram_trustworthy: boolean }>;
  onnx: { installed: boolean; version: string | null; providers: string[]; directml: boolean; cuda: boolean };
  torch: { version: string | null; cpu_capability: string | null };
  accel: string;
}

/**
 * Check that exactly one ONNX Runtime is installed and that the expected
 * execution provider is reachable.
 */
async function checkOnnxRuntime(
  checks: Check[],
  python: string,
  config: Awaited<ReturnType<typeof loadConfig>>['config'],
): Promise<void> {
  const ONNX_PACKAGES = ['onnxruntime', 'onnxruntime-directml', 'onnxruntime-gpu'];

  // pip list rather than an import check: two conflicting distributions can both
  // be installed while only one module wins, and the import alone cannot see the
  // conflict.
  let installed: string[] = [];
  try {
    const { stdout } = await execa(python, ['-m', 'pip', 'list', '--format=json'], {
      timeout: 120_000,
    });
    const parsed = JSON.parse(stdout) as Array<{ name: string; version: string }>;
    installed = parsed
      .filter((p) => ONNX_PACKAGES.includes(p.name.toLowerCase()))
      .map((p) => `${p.name.toLowerCase()}==${p.version}`);
  } catch (err) {
    checks.push({
      name: 'onnxruntime packages',
      ok: false,
      detail: `could not read pip list: ${(err as Error).message.slice(0, 120)}`,
      hint: `Rebuild the venv with ${setupVenvCommand()}`,
    });
    return;
  }

  const duplicate = installed.length > 1;
  checks.push({
    name: 'onnxruntime packages',
    ok: !duplicate && installed.length === 1,
    detail:
      installed.length === 0
        ? 'none installed'
        : duplicate
          ? `${installed.length} conflicting packages: ${installed.join(', ')}`
          : installed[0]!,
    hint: duplicate
      ? `These provide the same module and the winner is arbitrary. Run ${setupVenvCommand()}, ` +
        (process.platform === 'win32'
          ? 'or: pip uninstall -y onnxruntime onnxruntime-gpu && ' +
            'pip install --force-reinstall --no-deps onnxruntime-directml==1.24.4'
          : 'or: pip uninstall -y onnxruntime-directml onnxruntime-gpu && ' +
            'pip install --force-reinstall --no-deps onnxruntime==1.24.4')
      : `Install with ${setupVenvCommand()}`,
  });

  // Hardware and provider summary from the same helper the separation stage uses,
  // so doctor cannot disagree with the actual run.
  let hardware: HardwareSummary | undefined;
  try {
    const script = resolve(repoRoot(), 'python', 'hw.py');
    const { stdout } = await execa(python, [script, '--json'], { timeout: 180_000 });
    hardware = JSON.parse(stdout) as HardwareSummary;
  } catch (err) {
    checks.push({
      name: 'gpu acceleration',
      ok: false,
      detail: `hardware probe failed: ${(err as Error).message.slice(0, 120)}`,
    });
    return;
  }

  checks.push({
    name: 'cpu features',
    ok: true,
    detail:
      `${hardware.physical_cores} physical / ${hardware.logical_cores} logical cores, ` +
      `AVX2 ${hardware.avx2 ? 'yes' : 'no'}` +
      (hardware.avx2
        ? ''
        : ' - CPU separation is roughly an order of magnitude slower without it, so GPU matters here'),
  });

  const gpu = hardware.gpus[0];
  checks.push({
    name: 'gpu',
    ok: true,
    detail: gpu
      ? `${gpu.name}, ${(gpu.vram_bytes / 1024 ** 3).toFixed(1)} GB VRAM` +
        (gpu.vram_trustworthy ? '' : ' (driver-reported VRAM looks unreliable)')
      : 'none detected',
  });

  const device = config.separation.device;
  const wantsDirectml =
    process.platform === 'win32' && (device === 'auto' || device === 'directml');
  const wantsCuda = device === 'cuda';
  const providers = hardware.onnx.providers.join(', ') || 'none';

  if (wantsCuda) {
    checks.push({
      name: 'gpu acceleration',
      ok: hardware.onnx.cuda,
      detail: hardware.onnx.cuda
        ? `CUDAExecutionProvider available (${providers})`
        : `separation.device is "cuda" but CUDAExecutionProvider is missing (${providers})`,
      hint: 'pip install --force-reinstall --no-deps onnxruntime-gpu',
    });
  } else if (wantsDirectml) {
    checks.push({
      name: 'gpu acceleration',
      ok: hardware.onnx.directml,
      detail: hardware.onnx.directml
        ? `DmlExecutionProvider available (onnxruntime ${hardware.onnx.version})`
        : `DmlExecutionProvider MISSING - separation would fall back to CPU, ` +
          `about 6x slower on this machine. Providers: ${providers}`,
      hint:
        'pip uninstall -y onnxruntime onnxruntime-gpu && ' +
        'pip install --force-reinstall --no-deps onnxruntime-directml==1.24.4',
    });
  } else {
    // Explicit CPU choice is legitimate, but say so plainly so a slow run is
    // never a surprise.
    checks.push({
      name: 'gpu acceleration',
      ok: true,
      detail:
        `separation.device is "${device}", so separation runs on CPU ` +
        `(measured 2.58x realtime versus 0.43x on DirectML). Providers: ${providers}`,
    });
  }

  if (config.separation.backend === 'audio-separator' && wantsDirectml && hardware.onnx.directml) {
    checks.push({
      name: 'separation estimate',
      ok: true,
      detail:
        'MDX-Net on DirectML measured 0.43x realtime: roughly 50 min for a 113-min film',
    });
  }
}
