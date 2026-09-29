/**
 * ffmpeg / ffprobe invocation helpers.
 *
 * Two Windows-specific hazards are handled here:
 *
 *  1. Filter graphs are their own mini-language. Inside a filter argument, `\`
 *     is an escape character and `:` separates arguments, so a raw Windows path
 *     like `J:\a\b.wav` corrupts the graph. `escapeFilterPath` handles the rare
 *     case where a path genuinely must appear inside a graph; everywhere else
 *     we pass files as `-i` inputs and reference them by stream index, which
 *     avoids the problem entirely.
 *
 *  2. Command lines are capped near 32 KB. Long graphs go to a temp file via
 *     `-filter_complex_script`.
 *
 * Nothing here runs through a shell, so shell quoting is never a concern; all
 * arguments are passed as an array.
 */

import { execa, type Options as ExecaOptions } from 'execa';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { getToolchain, type BinaryConfig } from './binaries.js';
import { log, RedubError } from './log.js';

/**
 * Make a filesystem path safe to embed inside an ffmpeg filter argument.
 * Backslashes become forward slashes (accepted by ffmpeg on Windows), then the
 * drive-letter colon is escaped so it is not read as an argument separator.
 * `J:\clips\a.wav` -> `J\:/clips/a.wav`
 */
export function escapeFilterPath(p: string): string {
  return p.replace(/\\/g, '/').replace(/:/g, '\\:');
}

/**
 * Escape a value used inside a filter option (for example a `concat` list entry
 * or a drawtext string). Order matters: backslash first, then the specials.
 */
export function escapeFilterValue(v: string): string {
  return v.replace(/\\/g, '\\\\').replace(/([:,;'[\]])/g, '\\$1');
}

/** Path quoting for a concat demuxer list file. */
export function concatListEntry(p: string): string {
  // The concat demuxer wants forward slashes and single-quoted paths, with any
  // embedded single quote closed, escaped, and reopened.
  const fwd = p.replace(/\\/g, '/');
  return `file '${fwd.replace(/'/g, "'\\''")}'`;
}

export interface RunResult {
  stdout: string;
  stderr: string;
}

async function toolPaths(cfg?: BinaryConfig) {
  const tc = await getToolchain(cfg ?? {});
  return tc;
}

/** Run ffmpeg with the given args. Always adds -hide_banner and -nostdin. */
export async function ffmpeg(
  args: string[],
  opts: { cfg?: BinaryConfig; onStderr?: (line: string) => void } = {},
): Promise<RunResult> {
  const tc = await toolPaths(opts.cfg);
  const full = ['-hide_banner', '-nostdin', ...args];
  log.debug('ffmpeg', { args: full.join(' ') });

  const execOpts: ExecaOptions = { all: false, buffer: true, timeout: 0 };

  if (opts.onStderr) {
    const child = execa(tc.ffmpeg.path, full, { ...execOpts, buffer: true });
    let buf = '';
    child.stderr?.on('data', (chunk: Buffer) => {
      buf += chunk.toString();
      // ffmpeg uses \r for in-place progress updates.
      const lines = buf.split(/\r\n|\r|\n/);
      buf = lines.pop() ?? '';
      for (const line of lines) if (line.trim()) opts.onStderr!(line);
    });
    try {
      const res = await child;
      return { stdout: String(res.stdout ?? ''), stderr: String(res.stderr ?? '') };
    } catch (err) {
      throw wrapFfmpegError(err);
    }
  }

  try {
    const res = await execa(tc.ffmpeg.path, full, execOpts);
    return { stdout: String(res.stdout ?? ''), stderr: String(res.stderr ?? '') };
  } catch (err) {
    throw wrapFfmpegError(err);
  }
}

function wrapFfmpegError(err: unknown): Error {
  const e = err as { stderr?: string; shortMessage?: string; message?: string };
  const stderr = (e.stderr ?? '').trim();
  // The last few lines of ffmpeg stderr carry the actual reason.
  const tail = stderr.split(/\r?\n/).slice(-6).join('\n');
  return new RedubError(
    `ffmpeg failed: ${e.shortMessage ?? e.message ?? 'unknown error'}${tail ? `\n${tail}` : ''}`,
  );
}

/**
 * Run ffmpeg with a filter graph, routing it through -filter_complex_script
 * when it is long enough to risk the command-line limit.
 */
export async function ffmpegWithGraph(
  graph: string,
  argsBefore: string[],
  argsAfter: string[],
  opts: { cfg?: BinaryConfig; onStderr?: (line: string) => void; forceScript?: boolean } = {},
): Promise<RunResult> {
  const useScript = opts.forceScript === true || graph.length > 4000;

  if (!useScript) {
    return ffmpeg([...argsBefore, '-filter_complex', graph, ...argsAfter], opts);
  }

  const dir = await mkdtemp(join(tmpdir(), 'redub-graph-'));
  const scriptPath = join(dir, 'graph.txt');
  try {
    await writeFile(scriptPath, graph, 'utf8');
    log.debug('using -filter_complex_script', { bytes: graph.length, path: scriptPath });
    return await ffmpeg(
      [...argsBefore, '-filter_complex_script', scriptPath, ...argsAfter],
      opts,
    );
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

export interface ProbeStream {
  index: number;
  codec_type?: string;
  codec_name?: string;
  channels?: number;
  sample_rate?: string;
  width?: number;
  height?: number;
  duration?: string;
  bit_rate?: string;
  r_frame_rate?: string;
  tags?: Record<string, string>;
  disposition?: Record<string, number>;
}

export interface ProbeResult {
  streams: ProbeStream[];
  format: {
    filename?: string;
    format_name?: string;
    duration?: string;
    size?: string;
    bit_rate?: string;
    nb_streams?: number;
    tags?: Record<string, string>;
  };
  chapters?: Array<{
    id: number;
    start_time?: string;
    end_time?: string;
    tags?: Record<string, string>;
  }>;
}

/** Full ffprobe JSON for a media file. */
export async function ffprobe(file: string, cfg?: BinaryConfig): Promise<ProbeResult> {
  const tc = await toolPaths(cfg);
  const args = [
    '-hide_banner',
    '-loglevel',
    'error',
    '-print_format',
    'json',
    '-show_format',
    '-show_streams',
    '-show_chapters',
    file,
  ];
  log.debug('ffprobe', { file });
  try {
    const { stdout } = await execa(tc.ffprobe.path, args, { timeout: 120_000 });
    return JSON.parse(stdout) as ProbeResult;
  } catch (err) {
    const e = err as { stderr?: string; message?: string };
    throw new RedubError(
      `ffprobe failed on ${file}: ${(e.stderr ?? e.message ?? '').trim()}`,
    );
  }
}

/**
 * Duration of a media file in seconds.
 *
 * Prefers the format-level duration, then any stream duration. For files where
 * the container has no duration (some raw or streamed inputs) this falls back
 * to decoding the whole file and reading the final packet timestamp, which is
 * slow but exact.
 */
export async function duration(file: string, cfg?: BinaryConfig): Promise<number> {
  const probed = await ffprobe(file, cfg);
  const fromFormat = Number.parseFloat(probed.format.duration ?? '');
  if (Number.isFinite(fromFormat) && fromFormat > 0) return fromFormat;

  for (const s of probed.streams) {
    const d = Number.parseFloat(s.duration ?? '');
    if (Number.isFinite(d) && d > 0) return d;
  }

  const tc = await toolPaths(cfg);
  const { stdout } = await execa(
    tc.ffprobe.path,
    [
      '-hide_banner',
      '-loglevel',
      'error',
      '-select_streams',
      'a:0',
      '-show_entries',
      'packet=pts_time,duration_time',
      '-print_format',
      'csv=p=0',
      file,
    ],
    { timeout: 600_000 },
  );
  let last = 0;
  for (const line of stdout.split(/\r?\n/)) {
    const [pts, dur] = line.split(',');
    const p = Number.parseFloat(pts ?? '');
    const d = Number.parseFloat(dur ?? '');
    if (Number.isFinite(p)) last = Math.max(last, p + (Number.isFinite(d) ? d : 0));
  }
  if (last > 0) return last;

  throw new RedubError(`Could not determine the duration of ${file}.`);
}

export interface SilenceRange {
  start: number;
  end: number;
}

/**
 * Detect silent ranges using the silencedetect filter.
 * Used to pick chunk boundaries that do not cut through speech.
 */
export async function detectSilence(
  file: string,
  opts: { noiseDb?: number; minDurationSeconds?: number; cfg?: BinaryConfig } = {},
): Promise<SilenceRange[]> {
  const noise = opts.noiseDb ?? -35;
  const minDur = opts.minDurationSeconds ?? 0.3;
  const ranges: SilenceRange[] = [];
  let pendingStart: number | undefined;

  await ffmpeg(
    ['-i', file, '-af', `silencedetect=noise=${noise}dB:d=${minDur}`, '-f', 'null', '-'],
    {
      cfg: opts.cfg,
      onStderr: (line) => {
        const s = /silence_start:\s*(-?[\d.]+)/.exec(line);
        if (s?.[1]) pendingStart = Number.parseFloat(s[1]);
        const e = /silence_end:\s*(-?[\d.]+)/.exec(line);
        if (e?.[1] && pendingStart !== undefined) {
          ranges.push({ start: pendingStart, end: Number.parseFloat(e[1]) });
          pendingStart = undefined;
        }
      },
    },
  );

  return ranges;
}

/** Mean volume of a slice, in dBFS. More negative is quieter. */
export async function meanVolumeDb(
  file: string,
  opts: { start?: number; duration?: number; cfg?: BinaryConfig } = {},
): Promise<number> {
  const args: string[] = [];
  if (opts.start !== undefined) args.push('-ss', opts.start.toFixed(3));
  if (opts.duration !== undefined) args.push('-t', Math.max(0.05, opts.duration).toFixed(3));
  args.push('-i', file, '-af', 'volumedetect', '-f', 'null', '-');
  let mean = Number.NaN;
  await ffmpeg(args, {
    cfg: opts.cfg,
    onStderr: (line) => {
      const m = /mean_volume:\s*(-?[\d.]+)\s*dB/i.exec(line);
      if (m?.[1]) mean = Number.parseFloat(m[1]);
    },
  });
  if (!Number.isFinite(mean)) {
    throw new RedubError(`volumedetect returned no mean_volume for ${file}.`);
  }
  return mean;
}

/** Stereo f32le PCM for a time span, 16 kHz, for choral-feature analysis. */
export async function readPcmF32Stereo(
  file: string,
  opts: { start: number; duration: number; sampleRate?: number; cfg?: BinaryConfig } = {
    start: 0,
    duration: 1,
  },
): Promise<{ samples: Float32Array; sampleRate: number; channels: 2 }> {
  const sr = opts.sampleRate ?? 16_000;
  const dir = await mkdtemp(join(tmpdir(), 'redub-pcm-'));
  const dest = join(dir, 'slice.f32');
  try {
    await ffmpeg(
      [
        '-ss',
        opts.start.toFixed(3),
        '-t',
        Math.max(0.05, opts.duration).toFixed(3),
        '-i',
        file,
        '-ac',
        '2',
        '-ar',
        String(sr),
        '-f',
        'f32le',
        '-y',
        dest,
      ],
      { cfg: opts.cfg },
    );
    const buf = await readFile(dest);
    return {
      samples: new Float32Array(buf.buffer, buf.byteOffset, Math.floor(buf.byteLength / 4)),
      sampleRate: sr,
      channels: 2,
    };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

/**
 * Mix several takes at equal level. atempo first, then adelay, so each voice
 * starts a fixed 20–60 ms after t=0 (the segment start) and tempo cannot
 * shrink that offset or accumulate start drift.
 */
export async function mixOffsetTakes(
  inputs: Array<{ path: string; delayMs: number; tempo: number }>,
  dest: string,
  opts: { sampleRate: number; cfg?: BinaryConfig } = { sampleRate: 44100 },
): Promise<void> {
  if (inputs.length === 0) {
    throw new RedubError('mixOffsetTakes needs at least one input.');
  }
  const argsBefore = ['-y'];
  const parts: string[] = [];
  const labels: string[] = [];
  inputs.forEach((inp, i) => {
    argsBefore.push('-i', inp.path);
    const delay = Math.max(0, Math.round(inp.delayMs));
    const tempo = Math.min(2, Math.max(0.5, inp.tempo));
    const lab = `g${i}`;
    parts.push(
      `[${i}:a]aformat=sample_fmts=fltp:channel_layouts=stereo,` +
        `atempo=${tempo.toFixed(3)},adelay=${delay}|${delay}:all=1[${lab}]`,
    );
    labels.push(`[${lab}]`);
  });
  parts.push(
    `${labels.join('')}amix=inputs=${inputs.length}:duration=longest:dropout_transition=0:normalize=1[mix]`,
  );
  await ffmpegWithGraph(
    parts.join(';'),
    argsBefore,
    ['-map', '[mix]', '-ar', String(opts.sampleRate), '-ac', '2', dest],
    { cfg: opts.cfg },
  );
}

/** True when the resolved ffmpeg build has the rubberband filter. */
export async function hasRubberband(cfg?: BinaryConfig): Promise<boolean> {
  const tc = await toolPaths(cfg);
  return tc.filters.has('rubberband');
}
