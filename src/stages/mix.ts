/**
 * Stage 10: mix - lay fitted takes onto the background stem and mux with video.
 *
 * Lines are delayed to their original start times and mixed in blocks of
 * `mix.renderBlockSeconds` so a feature-length film does not blow the command
 * line. The English mix is loudnorm'd, then muxed as the first audio track;
 * the original extracted audio is kept as a second track.
 */

import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { isAbsolute, join } from 'node:path';
import { loadConfig } from '../core/config.js';
import {
  concatListEntry,
  duration,
  ffmpeg,
  ffmpegWithGraph,
} from '../core/ffmpeg.js';
import { withProjectLock } from '../core/lock.js';
import { log, RedubError } from '../core/log.js';
import { localMediaPath } from '../core/path-map.js';
import { Project, shouldSkip } from '../core/project.js';
import { loadTranslatedWithFreshSpeakers } from '../core/translated.js';
import { fittedWavPath } from './fit.js';
import { isPassThrough } from '../core/group.js';
import { runPython } from '../core/python.js';

export interface MixLine {
  id: number;
  start: number;
  path: string;
  duration: number;
}

/** ffmpeg amix + argv stay inside this cap; extra overlapping lines are submixed. */
export const MIX_MAX_LINE_INPUTS = 16;

export function chunkByCount<T>(items: readonly T[], size: number): T[][] {
  const out: T[][] = [];
  for (let i = 0; i < items.length; i += size) out.push(items.slice(i, i + size) as T[]);
  return out;
}

/**
 * Filter graph for one mix block.
 *
 * Input 0 is the background slice; inputs 1..N are the overlapping takes,
 * already seeked by the caller so a take that started in an earlier block
 * begins at delay 0.
 */
export function buildBlockGraph(lineCount: number, delaysMs: number[]): string {
  const parts = [
    '[0:a]aformat=sample_fmts=fltp:channel_layouts=stereo,aresample=44100[bg]',
  ];
  if (lineCount === 0) {
    parts.push('[bg]anull[mix]');
    return parts.join(';');
  }

  const labels: string[] = [];
  for (let i = 0; i < lineCount; i++) {
    const delay = Math.max(0, Math.round(delaysMs[i] ?? 0));
    const lab = `d${i}`;
    parts.push(
      `[${i + 1}:a]aformat=sample_fmts=fltp:channel_layouts=stereo,aresample=44100,` +
        `adelay=${delay}|${delay}:all=1[${lab}]`,
    );
    labels.push(`[${lab}]`);
  }
  parts.push(
    `${labels.join('')}amix=inputs=${lineCount}:duration=longest:dropout_transition=0:normalize=0[dub]`,
  );
  parts.push(
    `[bg][dub]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mix]`,
  );
  return parts.join(';');
}

async function renderBlock(
  backgroundPath: string | null,
  blockStart: number,
  blockLen: number,
  lines: MixLine[],
  outPath: string,
  sampleRate: number,
  maxInputs: number = MIX_MAX_LINE_INPUTS,
): Promise<void> {
  if (lines.length > maxInputs) {
    const groups = chunkByCount(lines, maxInputs);
    const subs: MixLine[] = [];
    for (const [g, group] of groups.entries()) {
      const subPath = `${outPath}.sub${g}.wav`;
      await renderBlock(null, blockStart, blockLen, group, subPath, sampleRate, maxInputs);
      subs.push({ id: -1 - g, start: blockStart, path: subPath, duration: blockLen });
    }
    await renderBlock(backgroundPath, blockStart, blockLen, subs, outPath, sampleRate, maxInputs);
    for (const sub of subs) await rm(sub.path, { force: true });
    return;
  }

  const argsBefore: string[] = ['-y'];
  if (backgroundPath) {
    argsBefore.push('-ss', blockStart.toFixed(3), '-t', blockLen.toFixed(3), '-i', backgroundPath);
  } else {
    argsBefore.push(
      '-f',
      'lavfi',
      '-t',
      blockLen.toFixed(3),
      '-i',
      `anullsrc=r=${sampleRate}:cl=stereo`,
    );
  }
  const delays: number[] = [];

  for (const line of lines) {
    const seek = Math.max(0, blockStart - line.start);
    if (seek > 0.001) argsBefore.push('-ss', seek.toFixed(3));
    argsBefore.push('-i', line.path);
    delays.push(Math.max(0, (line.start - blockStart) * 1000));
  }

  const graph = buildBlockGraph(lines.length, delays);
  await ffmpegWithGraph(
    graph,
    argsBefore,
    [
      '-map',
      '[mix]',
      '-t',
      blockLen.toFixed(3),
      '-ar',
      String(sampleRate),
      '-ac',
      '2',
      '-c:a',
      'pcm_s16le',
      outPath,
    ],
    { forceScript: graph.length > 4000 },
  );
}

export interface MixBlocksResult {
  blocks: string[];
  rendered: number;
  skipped: number;
  peakRssMb: number;
}

export async function renderMixBlocks(opts: {
  backgroundPath: string;
  lines: MixLine[];
  totalSeconds: number;
  blockSeconds: number;
  sampleRate: number;
  cacheDir: string;
  force?: boolean;
  stopAfter?: number;
  maxInputs?: number;
}): Promise<MixBlocksResult> {
  const maxInputs = opts.maxInputs ?? MIX_MAX_LINE_INPUTS;
  await mkdir(opts.cacheDir, { recursive: true });
  const blockCount = Math.max(1, Math.ceil(opts.totalSeconds / opts.blockSeconds));
  const blocks: string[] = [];
  let rendered = 0;
  let skipped = 0;
  let peakRssMb = Math.round(process.memoryUsage().rss / 1e6);

  for (let i = 0; i < blockCount; i++) {
    if (opts.stopAfter !== undefined && rendered >= opts.stopAfter) break;
    const start = i * opts.blockSeconds;
    const len = Math.min(opts.blockSeconds, opts.totalSeconds - start);
    if (len <= 0.001) break;
    const overlapping = opts.lines.filter(
      (l) => l.start < start + len && l.start + l.duration > start,
    );
    const blockPath = join(opts.cacheDir, `block-${String(i).padStart(4, '0')}.wav`);
    if (!opts.force && existsSync(blockPath)) {
      skipped++;
      blocks.push(blockPath);
      log.progress(`mixing block ${i + 1}/${blockCount} (cached, ${overlapping.length} line(s))`);
      continue;
    }
    log.progress(`mixing block ${i + 1}/${blockCount} (${overlapping.length} line(s))`);
    await renderBlock(
      opts.backgroundPath,
      start,
      len,
      overlapping,
      blockPath,
      opts.sampleRate,
      maxInputs,
    );
    rendered++;
    peakRssMb = Math.max(peakRssMb, Math.round(process.memoryUsage().rss / 1e6));
    blocks.push(blockPath);
  }
  log.progressDone();
  log.info('mix blocks', { rendered, skipped, peakRssMb, blocks: blocks.length });
  return { blocks, rendered, skipped, peakRssMb };
}

export function resolveMixOutput(project: Project, output?: string): string {
  const raw = output?.trim();
  if (!raw) return project.outputMkvPath;
  return isAbsolute(raw) ? raw : project.path(raw);
}

export async function mixCommand(name: string, opts: { force?: boolean; output?: string }): Promise<void> {
  const project = new Project(name);
  await project.readState();
  const outputPath = resolveMixOutput(project, opts.output);
  const customOutput = outputPath !== project.outputMkvPath;

  if (
    !customOutput &&
    (await shouldSkip(project, 'mix', [project.dubWavPath, project.outputMkvPath], opts.force ?? false))
  ) {
    log.info('mix already done, skipping', { hint: 'pass --force to redo' });
    return;
  }

  await withProjectLock(project.lockPath, 'mix', async () => {
    await runMix(project, outputPath, { recordStage: !customOutput, force: opts.force ?? false });
  });
}

async function runMix(
  project: Project,
  outputPath: string = project.outputMkvPath,
  opts: { recordStage?: boolean; force?: boolean } = {},
): Promise<void> {
  const { config } = await loadConfig();
  const state = await project.readState();

  if (!existsSync(project.backgroundPath)) {
    throw new RedubError(`No background stem at ${project.backgroundPath}.`);
  }
  if (!existsSync(project.translatedPath)) {
    throw new RedubError(`No translated.json.`, `Run: redub translate ${project.name}`);
  }

  const translated = await loadTranslatedWithFreshSpeakers(project);
  const tmp = await mkdtemp(join(tmpdir(), 'redub-mix-'));
  const lines: MixLine[] = [];
  let nonverbalCount = 0;
  let groupCount = 0;
  let gapCount = 0;
  let mixed: MixBlocksResult | undefined;

  async function sliceDialogue(start: number, end: number, dest: string): Promise<number> {
    const dur = Math.max(0.05, end - start);
    const fade = Math.min(0.04, dur / 4);
    const fadeOutAt = Math.max(0, dur - fade);
    await ffmpeg(
      [
        '-y',
        '-ss',
        start.toFixed(3),
        '-t',
        dur.toFixed(3),
        '-i',
        project.dialoguePath,
        '-af',
        `afade=t=in:st=0:d=${fade.toFixed(3)},afade=t=out:st=${fadeOutAt.toFixed(3)}:d=${fade.toFixed(3)}`,
        '-ar',
        String(config.audio.workSampleRate),
        '-ac',
        '2',
        dest,
      ],
      { cfg: config.ffmpeg },
    );
    return duration(dest, config.ffmpeg);
  }

  try {
    for (const seg of translated) {
      const pass = isPassThrough(seg) || !seg.text_en.trim();
      if (pass) {
        if (!existsSync(project.dialoguePath)) {
          throw new RedubError(`No dialogue stem at ${project.dialoguePath} for a nonverbal pass-through.`);
        }
        const path = join(tmp, `nv-${seg.id}.wav`);
        const dur = await sliceDialogue(seg.start, seg.end, path);
        lines.push({ id: seg.id, start: seg.start, path, duration: dur });
        if (seg.kind === 'group') groupCount++;
        else nonverbalCount++;
        continue;
      }
      const path = fittedWavPath(project, seg.id);
      if (!existsSync(path)) {
        throw new RedubError(
          `No fitted take for line ${seg.id} at ${path}.`,
          `Run: redub fit ${project.name}`,
        );
      }
      lines.push({
        id: seg.id,
        start: seg.start,
        path,
        duration: await duration(path, config.ffmpeg),
      });
    }

    if (existsSync(project.dialoguePath) && existsSync(project.segmentsPath)) {
      const gapsPath = join(tmp, 'gaps.json');
      await runPython('vocalization_gaps.py', [
        '--dialogue',
        project.dialoguePath,
        '--segments',
        project.segmentsPath,
        '--min-ms',
        '150',
        '--out',
        gapsPath,
      ]);
      const gaps = JSON.parse(await readFile(gapsPath, 'utf8')) as {
        spans: Array<{ start: number; end: number }>;
      };
      for (const [i, span] of (gaps.spans ?? []).entries()) {
        const path = join(tmp, `gap-${i}.wav`);
        const dur = await sliceDialogue(span.start, span.end, path);
        lines.push({ id: 100000 + i, start: span.start, path, duration: dur });
        gapCount++;
      }
    }

    const total = await duration(project.backgroundPath, config.ffmpeg);
    const blockSeconds = config.mix.renderBlockSeconds;
    const maxInputs = config.mix.maxInputsPerGraph ?? MIX_MAX_LINE_INPUTS;
    await mkdir(project.mixBlocksDir, { recursive: true });
    if (opts.force) {
      await rm(project.mixBlocksDir, { recursive: true, force: true });
      await mkdir(project.mixBlocksDir, { recursive: true });
    }
    const blockCount = Math.max(1, Math.ceil(total / blockSeconds));
    log.stage(
      'mix',
      `${lines.length} line(s) over ${blockCount} block(s)` +
        (nonverbalCount || groupCount || gapCount
          ? ` (${nonverbalCount} nonverbal, ${groupCount} group, ${gapCount} unsegmented vocalization(s))`
          : ''),
    );
    mixed = await renderMixBlocks({
      backgroundPath: project.backgroundPath,
      lines,
      totalSeconds: total,
      blockSeconds,
      sampleRate: config.audio.workSampleRate,
      cacheDir: project.mixBlocksDir,
      force: opts.force ?? false,
      maxInputs,
    });
    const blocks = mixed.blocks;

    const concatPath = join(tmp, 'concat.wav');
    if (blocks.length === 1) {
      await ffmpeg(['-y', '-i', blocks[0]!, '-c', 'copy', concatPath], { cfg: config.ffmpeg });
    } else {
      const listPath = join(tmp, 'concat.txt');
      await writeFile(listPath, blocks.map((p) => concatListEntry(p)).join('\n') + '\n', 'utf8');
      await ffmpeg(
        ['-y', '-f', 'concat', '-safe', '0', '-i', listPath, '-c', 'copy', concatPath],
        { cfg: config.ffmpeg },
      );
    }

    const loudnorm = `loudnorm=I=${config.mix.targetLufs}:TP=-1.5:LRA=11`;
    await ffmpeg(
      ['-y', '-i', concatPath, '-af', loudnorm, '-ar', String(config.audio.workSampleRate), '-ac', '2', project.dubWavPath],
      { cfg: config.ffmpeg },
    );
    log.info('wrote English mix', { path: project.dubWavPath });

    const video = localMediaPath(state.workingVideo);
    const original = existsSync(project.audioPath) ? project.audioPath : video;
    await ffmpeg(
      [
        '-y',
        '-i',
        video,
        '-i',
        project.dubWavPath,
        '-i',
        original,
        '-map',
        '0:v:0?',
        '-map',
        '1:a:0',
        '-map',
        '2:a:0',
        '-c:v',
        'copy',
        '-c:a',
        'aac',
        '-b:a',
        '192k',
        '-metadata:s:a:0',
        `language=${config.mix.dubAudioLanguage}`,
        '-metadata:s:a:0',
        'title=English dub',
        '-metadata:s:a:1',
        `language=${config.mix.originalAudioLanguage}`,
        '-metadata:s:a:1',
        'title=Original',
        outputPath,
      ],
      { cfg: config.ffmpeg },
    );
    await rm(project.mixBlocksDir, { recursive: true, force: true });
  } finally {
    await rm(tmp, { recursive: true, force: true });
  }

  if (opts.recordStage !== false) {
    await project.markStage('mix', {
      lines: lines.length,
      nonverbal: nonverbalCount,
      group: groupCount,
      unsegmentedVocalizations: gapCount,
      output: outputPath,
      blocksRendered: mixed?.rendered ?? 0,
      blocksCached: mixed?.skipped ?? 0,
      peakRssMb: mixed?.peakRssMb ?? 0,
    });
  }
  log.info('mix complete', {
    output: outputPath,
    nonverbal: nonverbalCount,
    group: groupCount,
    unsegmentedVocalizations: gapCount,
  });
  process.stdout.write(`\nWrote ${outputPath}\n\n`);
}
