/**
 * Stage 1: init - create the project directory and record source metadata.
 *
 * With --start/--duration this also cuts a working clip, which is the intended
 * way to try the pipeline on two minutes before committing to a whole film.
 * The clip becomes the project's working video, so every timestamp downstream
 * is relative to the clip rather than the original film.
 */

import { existsSync } from 'node:fs';
import { stat } from 'node:fs/promises';
import { duration, ffprobe, type ProbeStream } from '../core/ffmpeg.js';
import { audioTracksFromProbe, formatAudioTrackList, requireAudioTrack } from '../core/audio-tracks.js';
import { loadConfig } from '../core/config.js';
import { log, RedubError } from '../core/log.js';
import { Project, REDUB_VERSION, resolveInputPath } from '../core/project.js';
import type { SourceMeta, State } from '../schema/state.js';

export interface InitOptions {
  start?: string;
  duration?: string;
  force?: boolean;
  audioTrack?: number;
  audioStream?: number;
}

/** HH:MM:SS, MM:SS or plain seconds. */
const TIMECODE = /^(?:\d+:)?(?:[0-5]?\d:)?[0-5]?\d(?:\.\d+)?$|^\d+(?:\.\d+)?$/;

export function parseTimecode(tc: string): number {
  if (!TIMECODE.test(tc)) {
    throw new RedubError(
      `Invalid --start value ${JSON.stringify(tc)}.`,
      'Use HH:MM:SS, MM:SS or a number of seconds.',
    );
  }
  const parts = tc.split(':').map(Number);
  return parts.reduce((acc, p) => acc * 60 + p, 0);
}

/**
 * Pick the audio stream to dub.
 *
 * When the file has more than one audio stream, `--audio-track` is required so
 * a reference English dub cannot be selected by accident. A single-stream file
 * still works without the flag.
 */
export function pickAudioStream(
  streams: ProbeStream[],
  requested?: number,
): ProbeStream | undefined {
  const tracks = audioTracksFromProbe(streams);
  if (tracks.length === 0) return undefined;
  const chosen = requireAudioTrack(tracks, requested);
  return streams.find((s) => s.index === chosen.index && s.codec_type === 'audio');
}

export async function initCommand(
  name: string,
  videoPath: string,
  opts: InitOptions,
): Promise<void> {
  const project = new Project(name);
  const { config } = await loadConfig();

  if (project.exists() && !opts.force) {
    throw new RedubError(
      `Project ${JSON.stringify(name)} already exists at ${project.dir}.`,
      'Pass --force to reinitialize it, or pick another name.',
    );
  }

  const source = resolveInputPath(videoPath);
  log.stage('init', `probing ${source}`);

  const probed = await ffprobe(source, config.ffmpeg);
  const videoStream = probed.streams.find((s) => s.codec_type === 'video');
  const tracks = audioTracksFromProbe(probed.streams);
  process.stderr.write(`\nAudio streams:\n${formatAudioTrackList(tracks)}\n`);
  const requested = opts.audioTrack ?? opts.audioStream;
  const audioStream = pickAudioStream(probed.streams, requested);

  if (!audioStream) {
    throw new RedubError(`${source} has no audio stream, so there is nothing to dub.`);
  }

  log.info(`using audio stream index ${audioStream.index}`, {
    codec: audioStream.codec_name,
    channels: audioStream.channels,
    language: audioStream.tags?.language ?? 'und',
    title: audioStream.tags?.title ?? '',
  });

  const sourceDuration = await duration(source, config.ffmpeg);
  const sourceSize = (await stat(source)).size;

  await project.ensureDir();

  const meta: SourceMeta = {
    path: source,
    container: probed.format.format_name,
    durationSeconds: sourceDuration,
    sizeBytes: sourceSize,
    video: videoStream
      ? {
          codec: videoStream.codec_name,
          width: videoStream.width,
          height: videoStream.height,
          frameRate: videoStream.r_frame_rate,
        }
      : undefined,
    audio: {
      streamIndex: audioStream.index,
      codec: audioStream.codec_name,
      channels: audioStream.channels,
      sampleRate: audioStream.sample_rate,
      language: audioStream.tags?.language,
      title: audioStream.tags?.title,
    },
  };

  let workingVideo = source;

  if (opts.start !== undefined || opts.duration !== undefined) {
    const startSeconds = parseTimecode(opts.start ?? '0');
    const clipSeconds = Number.parseFloat(opts.duration ?? '');
    if (!Number.isFinite(clipSeconds) || clipSeconds <= 0) {
      throw new RedubError('--duration must be a positive number of seconds.');
    }
    if (startSeconds >= sourceDuration) {
      throw new RedubError(
        `--start ${opts.start} is at or past the end of the film (${sourceDuration.toFixed(1)}s).`,
      );
    }

    await cutClip(source, project.clipPath, startSeconds, clipSeconds, config.ffmpeg);
    const clipDuration = await duration(project.clipPath, config.ffmpeg);

    meta.trim = {
      start: opts.start ?? '0',
      durationSeconds: clipDuration,
      clipPath: project.clipPath,
    };
    workingVideo = project.clipPath;

    log.info('working clip created', {
      start: opts.start ?? '0',
      requested: clipSeconds,
      actual: clipDuration,
      path: project.clipPath,
    });
    log.info('all downstream timestamps are relative to this clip, not the original film');
  }

  const state: State = {
    name,
    createdAt: new Date().toISOString(),
    redubVersion: REDUB_VERSION,
    source: meta,
    workingVideo,
    targetLanguage: config.synthesize.languageType,
    stages: {},
  };
  await project.writeState(state);
  await project.markStage('init', {
    sourceDurationSeconds: Math.round(sourceDuration * 100) / 100,
    trimmed: meta.trim !== undefined,
    audioStreamIndex: audioStream.index,
  });

  log.info('project initialized', { dir: project.dir });
  process.stdout.write(
    `\nInitialized ${name} at ${project.dir}\n` +
      `  source     ${source}\n` +
      `  duration   ${fmtDuration(sourceDuration)}${meta.trim ? ` (clip: ${fmtDuration(meta.trim.durationSeconds)})` : ''}\n` +
      `  video      ${meta.video ? `${meta.video.codec} ${meta.video.width}x${meta.video.height}` : 'none'}\n` +
      `  audio      stream ${audioStream.index}, ${audioStream.codec_name}, ${audioStream.channels}ch, ${audioStream.tags?.language ?? 'und'}${audioStream.tags?.title ? `, ${audioStream.tags.title}` : ''}\n` +
      `\nNext: redub extract ${name}\n`,
  );
}

/**
 * Cut a clip without re-encoding.
 *
 * -ss before -i seeks by keyframe, which is fast and means the clip may begin
 * slightly before the requested time. That is harmless because the clip becomes
 * the working video and everything is timed relative to it.
 * -avoid_negative_ts make_zero rebases timestamps so the clip starts at zero.
 */
async function cutClip(
  source: string,
  dest: string,
  startSeconds: number,
  clipSeconds: number,
  cfg: { ffmpegPath?: string | null; ffprobePath?: string | null },
): Promise<void> {
  const { ffmpeg } = await import('../core/ffmpeg.js');
  log.info('cutting working clip', { start: startSeconds, duration: clipSeconds });
  await ffmpeg(
    [
      '-y',
      '-ss',
      String(startSeconds),
      '-i',
      source,
      '-t',
      String(clipSeconds),
      '-map',
      '0:v',
      '-map',
      '0:a',
      '-map',
      '0:s?',
      '-c',
      'copy',
      '-avoid_negative_ts',
      'make_zero',
      dest,
    ],
    { cfg },
  );
  if (!existsSync(dest)) {
    throw new RedubError('ffmpeg reported success but the clip was not written.');
  }
}

export function fmtDuration(seconds: number): string {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = seconds % 60;
  return h > 0
    ? `${h}:${String(m).padStart(2, '0')}:${s.toFixed(1).padStart(4, '0')}`
    : `${m}:${s.toFixed(1).padStart(4, '0')}`;
}
