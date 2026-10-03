/**
 * Stage 2: extract - pull the chosen audio track to a WAV the rest of the
 * pipeline can rely on (44.1 kHz stereo 16-bit by default).
 */

import { stat } from 'node:fs/promises';
import { loadConfig } from '../core/config.js';
import { duration, ffmpeg } from '../core/ffmpeg.js';
import { log } from '../core/log.js';
import { localMediaPath } from '../core/path-map.js';
import { Project, shouldSkip } from '../core/project.js';
import { fmtDuration } from './init.js';

export async function extractCommand(name: string, opts: { force?: boolean }): Promise<void> {
  const project = new Project(name);
  const state = await project.readState();
  const { config } = await loadConfig();

  if (await shouldSkip(project, 'extract', [project.audioPath], opts.force ?? false)) {
    log.info('extract already done, skipping', { hint: 'pass --force to redo' });
    return;
  }

  log.stage('extract', `${state.workingVideo} -> ${project.audioPath}`);

  const streamIndex = state.source.audio?.streamIndex;
  // When a trim clip was made with `-map 0`, stream indices are preserved, so
  // addressing the stream by its absolute index stays correct either way.
  const mapArg = streamIndex !== undefined ? `0:${streamIndex}` : '0:a:0';
  log.info('extracting stored audio track', {
    streamIndex: streamIndex ?? '0:a:0',
    map: mapArg,
    language: state.source.audio?.language ?? 'und',
    title: state.source.audio?.title ?? '',
  });

  const total = state.source.trim?.durationSeconds ?? state.source.durationSeconds;

  await ffmpeg(
    [
      '-y',
      '-i',
      localMediaPath(state.workingVideo),
      '-map',
      mapArg,
      '-vn',
      '-acodec',
      'pcm_s16le',
      '-ar',
      String(config.audio.extractSampleRate),
      '-ac',
      String(config.audio.extractChannels),
      project.audioPath,
    ],
    {
      cfg: config.ffmpeg,
      onStderr: (line) => {
        const m = /time=(\d+):(\d+):([\d.]+)/.exec(line);
        if (m && total > 0) {
          const secs = Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]);
          log.progress(`extracting ${((secs / total) * 100).toFixed(0)}% (${fmtDuration(secs)})`);
        }
      },
    },
  );
  log.progressDone();

  const audioDuration = await duration(project.audioPath, config.ffmpeg);
  const size = (await stat(project.audioPath)).size;

  await project.markStage('extract', {
    durationSeconds: Math.round(audioDuration * 100) / 100,
    sampleRate: config.audio.extractSampleRate,
    channels: config.audio.extractChannels,
    sizeBytes: size,
    audioStreamIndex: streamIndex ?? -1,
    map: mapArg,
  });

  log.info('audio extracted', {
    duration: audioDuration,
    mb: Math.round((size / 1e6) * 10) / 10,
    audioStreamIndex: streamIndex,
    map: mapArg,
  });
  process.stdout.write(
    `\nExtracted ${fmtDuration(audioDuration)} to ${project.audioPath}\n` +
      `  used audio stream ${streamIndex ?? '0:a:0'} (${state.source.audio?.language ?? 'und'})\n` +
      `\nNext: redub separate ${name}\n`,
  );
}

/**
 * Decode one audio stream to WAV with no resampling, EQ, or separation.
 * Used to keep an official English dub as a listening reference.
 */
export async function extractReferenceCommand(
  name: string,
  opts: { audioTrack: number; output?: string },
): Promise<void> {
  const project = new Project(name);
  const state = await project.readState();
  const { config } = await loadConfig();
  const dest = opts.output?.trim() ? opts.output : project.referenceEngPath;
  log.stage('extract-reference', `stream ${opts.audioTrack} -> ${dest}`);
  await ffmpeg(
    [
      '-y',
      '-i',
      localMediaPath(state.source.path),
      '-map',
      `0:${opts.audioTrack}`,
      '-vn',
      '-acodec',
      'pcm_s16le',
      dest,
    ],
    { cfg: config.ffmpeg },
  );
  const audioDuration = await duration(dest, config.ffmpeg);
  log.info('reference audio extracted (no processing)', {
    streamIndex: opts.audioTrack,
    duration: audioDuration,
    path: dest,
  });
  process.stdout.write(`\nWrote ${dest} (${fmtDuration(audioDuration)})\n\n`);
}
