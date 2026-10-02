/**
 * Running the Python helpers.
 *
 * The key detail is the environment: audio-separator and faster-whisper both
 * invoke ffmpeg themselves, and would otherwise inherit whatever ffmpeg happens
 * to be first on PATH. The resolved ffmpeg directory is prepended so the child
 * process uses the same build Node does.
 */

import { execa } from 'execa';
import { join } from 'node:path';
import { envWithFfmpegOnPath, getToolchain } from './binaries.js';
import { loadConfig, repoRoot, resolvePython } from './config.js';
import { log, RedubError } from './log.js';

export interface PythonEvent {
  event: string;
  [key: string]: unknown;
}

export interface RunPythonOptions {
  /** Called for each structured "REDUB {...}" event the script emits. */
  onEvent?: (event: PythonEvent) => void;
  timeoutMs?: number;
  pythonPath?: string;
}

export function pythonScript(name: string): string {
  return join(repoRoot(), 'python', name);
}

/** The setup command for this platform: setup_venv.ps1 on Windows, setup_venv.sh elsewhere. */
export function setupVenvCommand(env?: 'whisper' | 'embed', force = false): string {
  if (process.platform === 'win32') {
    const flags = [env === 'whisper' ? '-Whisper' : env === 'embed' ? '-Embed' : '', force ? '-Force' : '']
      .filter(Boolean)
      .join(' ');
    return `.\\python\\setup_venv.ps1${flags ? ` ${flags}` : ''}`;
  }
  const flags = [env ? `--${env}` : '', force ? '--force' : ''].filter(Boolean).join(' ');
  return `python/setup_venv.sh${flags ? ` ${flags}` : ''}`;
}

/**
 * Run a script from python/ and stream its structured events.
 * Non-event stdout lines and all stderr are logged at debug level.
 */
export async function runPython(
  script: string,
  args: string[],
  opts: RunPythonOptions = {},
): Promise<PythonEvent[]> {
  const { config } = await loadConfig();
  const tc = await getToolchain(config.ffmpeg);
  const python = opts.pythonPath ?? resolvePython(config);
  const scriptPath = pythonScript(script);
  const events: PythonEvent[] = [];

  log.debug('running python', { python, script: scriptPath, args: args.join(' ') });

  const child = execa(python, ['-u', scriptPath, ...args], {
    env: envWithFfmpegOnPath(tc.ffmpeg.path),
    timeout: opts.timeoutMs ?? 0,
    buffer: false,
    reject: false,
  });

  let stdoutBuf = '';
  child.stdout?.on('data', (chunk: Buffer) => {
    stdoutBuf += chunk.toString();
    const lines = stdoutBuf.split(/\r?\n/);
    stdoutBuf = lines.pop() ?? '';
    for (const line of lines) {
      if (line.startsWith('REDUB ')) {
        try {
          const ev = JSON.parse(line.slice(6)) as PythonEvent;
          events.push(ev);
          opts.onEvent?.(ev);
          continue;
        } catch {
          // Fall through and treat it as plain output.
        }
      }
      if (line.trim()) log.debug('python', { out: line.slice(0, 200) });
    }
  });

  let stderrTail: string[] = [];
  child.stderr?.on('data', (chunk: Buffer) => {
    for (const line of chunk.toString().split(/\r?\n/)) {
      if (!line.trim()) continue;
      log.debug('python', { err: line.slice(0, 200) });
      stderrTail.push(line);
      if (stderrTail.length > 20) stderrTail = stderrTail.slice(-20);
    }
  });

  const result = await child;

  if (result.exitCode !== 0) {
    const reported = events.find((e) => e.event === 'error');
    if (reported) {
      throw new RedubError(
        String(reported.message ?? 'The Python helper failed.'),
        reported.hint ? String(reported.hint) : undefined,
      );
    }
    throw new RedubError(
      `${script} exited with code ${result.exitCode}.` +
        (stderrTail.length ? `\n${stderrTail.join('\n')}` : ''),
      'Run with --verbose for the full Python output.',
    );
  }

  return events;
}
