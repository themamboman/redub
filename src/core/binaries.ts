/**
 * Locating ffmpeg and ffprobe.
 *
 * This deliberately does NOT trust PATH as a primary source. On the development
 * machine, bare `ffmpeg` resolves to a 2020 build that has no `rubberband`
 * filter and ships no `ffprobe` next to it, while the usable 2026 build lives
 * at an explicit path. Silently picking the PATH one produces a confusing
 * failure several stages later, so resolution is explicit and `doctor` reports
 * exactly what was chosen.
 *
 * Order: env (FFMPEG_PATH / FFPROBE_PATH) -> config.ffmpeg.* -> PATH.
 */

import { execa } from 'execa';
import { existsSync } from 'node:fs';
import { delimiter, dirname, isAbsolute, resolve } from 'node:path';
import { log, RedubError } from './log.js';

export interface BinaryInfo {
  /** Path or bare command name actually used to invoke the tool. */
  path: string;
  /** Where the choice came from, for `doctor` output. */
  source: 'env' | 'config' | 'path';
  /** First line of `-version`, e.g. "ffmpeg version N-124319-g...". */
  versionLine: string;
  /** Build id parsed out of the version line, used to compare ffmpeg/ffprobe. */
  buildId: string;
}

export interface Toolchain {
  ffmpeg: BinaryInfo;
  ffprobe: BinaryInfo;
  /** Filters present in this ffmpeg build, from `-filters`. */
  filters: Set<string>;
  /** Audio encoders present in this build, from `-encoders`. */
  encoders: Set<string>;
}

export interface BinaryConfig {
  ffmpegPath?: string | null;
  ffprobePath?: string | null;
}

/** Filters the pipeline needs. Missing ones are reported by `doctor`. */
export const REQUIRED_FILTERS = [
  'adelay',
  'amix',
  'apad',
  'atempo',
  'loudnorm',
  'sidechaincompress',
  'silencedetect',
] as const;

/** Preferred but optional; absence downgrades stage 9 to atempo. */
export const OPTIONAL_FILTERS = ['rubberband'] as const;

function candidates(
  tool: 'ffmpeg' | 'ffprobe',
  cfg: BinaryConfig,
): Array<{ path: string; source: BinaryInfo['source'] }> {
  const out: Array<{ path: string; source: BinaryInfo['source'] }> = [];

  const envVar = tool === 'ffmpeg' ? process.env.FFMPEG_PATH : process.env.FFPROBE_PATH;
  if (envVar && envVar.trim()) {
    out.push({ path: expand(envVar.trim()), source: 'env' });
  }

  const cfgVal = tool === 'ffmpeg' ? cfg.ffmpegPath : cfg.ffprobePath;
  if (cfgVal && cfgVal.trim()) {
    out.push({ path: expand(cfgVal.trim()), source: 'config' });
  }

  out.push({ path: tool, source: 'path' });
  return out;
}

function expand(p: string): string {
  return isAbsolute(p) ? p : resolve(process.cwd(), p);
}

function parseBuildId(versionLine: string): string {
  // "ffmpeg version N-124319-gb801f1fe6d-20260503 Copyright ..."
  // "ffmpeg version 6.1.1 Copyright ..."
  const m = /version\s+(\S+)/.exec(versionLine);
  return m?.[1] ?? 'unknown';
}

async function probeBinary(
  tool: 'ffmpeg' | 'ffprobe',
  cfg: BinaryConfig,
): Promise<BinaryInfo> {
  const tried: string[] = [];

  for (const cand of candidates(tool, cfg)) {
    // For an explicit path, fail fast with a clear message rather than letting
    // execa report a generic ENOENT.
    if (cand.source !== 'path' && !existsSync(cand.path)) {
      tried.push(`${cand.path} (from ${cand.source}, file not found)`);
      continue;
    }
    try {
      const { stdout } = await execa(cand.path, ['-hide_banner', '-version'], {
        timeout: 20_000,
      });
      const versionLine = stdout.split(/\r?\n/)[0]?.trim() ?? '';
      return {
        path: cand.path,
        source: cand.source,
        versionLine,
        buildId: parseBuildId(versionLine),
      };
    } catch {
      tried.push(`${cand.path} (from ${cand.source}, would not run)`);
    }
  }

  const envName = tool === 'ffmpeg' ? 'FFMPEG_PATH' : 'FFPROBE_PATH';
  throw new RedubError(
    `Could not find a working ${tool}. Tried: ${tried.join('; ')}`,
    `Set ${envName} in .env to the full path of ${tool}.exe. Both ffmpeg and ffprobe ` +
      `must come from the same build. See .env.example.`,
  );
}

async function probeFilters(ffmpegPath: string): Promise<Set<string>> {
  const { stdout } = await execa(ffmpegPath, ['-hide_banner', '-filters'], {
    timeout: 30_000,
  });
  const found = new Set<string>();
  for (const line of stdout.split(/\r?\n/)) {
    // Format: " T.. name  A->A  Description"
    const m = /^\s*[TSC.]{2,3}\s+(\S+)\s/.exec(line);
    if (m?.[1]) found.add(m[1]);
  }
  return found;
}

/**
 * Audio encoders the pipeline needs. A build can have every filter and still
 * lack libopus, since the lossy encoders are separate external libraries that
 * some builds omit.
 */
export const REQUIRED_ENCODERS = ['flac', 'pcm_s16le'] as const;
export const OPTIONAL_ENCODERS = ['libopus', 'libmp3lame'] as const;

async function probeEncoders(ffmpegPath: string): Promise<Set<string>> {
  const { stdout } = await execa(ffmpegPath, ['-hide_banner', '-encoders'], {
    timeout: 30_000,
  });
  const found = new Set<string>();
  for (const line of stdout.split(/\r?\n/)) {
    // Format: " A....D name  Description"
    const m = /^\s*[A-Z.]{6}\s+(\S+)\s/.exec(line);
    if (m?.[1]) found.add(m[1]);
  }
  return found;
}

let cached: Toolchain | undefined;

/**
 * Resolve and validate the toolchain. Cached, so stages can call this freely.
 * Throws RedubError if ffmpeg or ffprobe cannot be found or a required filter
 * is missing.
 */
export async function getToolchain(cfg: BinaryConfig = {}): Promise<Toolchain> {
  if (cached) return cached;

  const [ffmpeg, ffprobe] = await Promise.all([
    probeBinary('ffmpeg', cfg),
    probeBinary('ffprobe', cfg),
  ]);

  if (ffmpeg.buildId !== ffprobe.buildId) {
    log.warn('ffmpeg and ffprobe are from different builds', {
      ffmpeg: ffmpeg.buildId,
      ffprobe: ffprobe.buildId,
    });
    log.warn(
      'Mismatched builds can disagree on container and filter support. ' +
        'Point FFMPEG_PATH and FFPROBE_PATH at the same build.',
    );
  }

  const [filters, encoders] = await Promise.all([
    probeFilters(ffmpeg.path),
    probeEncoders(ffmpeg.path),
  ]);

  const missing = REQUIRED_FILTERS.filter((f) => !filters.has(f));
  if (missing.length > 0) {
    throw new RedubError(
      `The resolved ffmpeg is missing required filters: ${missing.join(', ')} ` +
        `(${ffmpeg.versionLine})`,
      'This is usually an old ffmpeg. Set FFMPEG_PATH to a current build.',
    );
  }

  const missingEncoders = REQUIRED_ENCODERS.filter((e) => !encoders.has(e));
  if (missingEncoders.length > 0) {
    throw new RedubError(
      `The resolved ffmpeg cannot encode: ${missingEncoders.join(', ')} ` +
        `(${ffmpeg.versionLine})`,
      'Stage 4 encodes the ASR upload as FLAC. Set FFMPEG_PATH to a fuller build.',
    );
  }

  log.debug('toolchain resolved', {
    ffmpeg: ffmpeg.path,
    ffmpegSource: ffmpeg.source,
    ffprobe: ffprobe.path,
    ffprobeSource: ffprobe.source,
    build: ffmpeg.buildId,
    rubberband: filters.has('rubberband'),
  });

  cached = { ffmpeg, ffprobe, filters, encoders };
  return cached;
}

/** Test seam; also used by `doctor` to force a fresh probe. */
export function resetToolchainCache(): void {
  cached = undefined;
}

/**
 * Environment for child processes that themselves invoke ffmpeg, notably the
 * Python stem separator and faster-whisper. Without this they would inherit
 * whatever ffmpeg is first on PATH, which on this machine is the wrong one.
 */
export function envWithFfmpegOnPath(
  ffmpegPath: string,
  base: NodeJS.ProcessEnv = process.env,
): NodeJS.ProcessEnv {
  // A bare command name means we resolved via PATH already; nothing to prepend.
  if (!isAbsolute(ffmpegPath)) return { ...base };
  const dir = dirname(ffmpegPath);
  const existing = base.PATH ?? base.Path ?? '';
  return { ...base, PATH: existing ? `${dir}${delimiter}${existing}` : dir };
}
