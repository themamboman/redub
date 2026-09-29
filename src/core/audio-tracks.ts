/**
 * List and select source audio streams at init. A film often carries several
 * dubs; guessing the default track is how the English reference gets dubbed
 * by mistake.
 */

import type { ProbeStream } from './ffmpeg.js';
import { RedubError } from './log.js';

export interface AudioTrackInfo {
  index: number;
  codec: string;
  language: string;
  title: string;
  channels?: number;
  bitRate?: string;
}

export function audioTracksFromProbe(streams: readonly ProbeStream[]): AudioTrackInfo[] {
  return streams
    .filter((s) => s.codec_type === 'audio')
    .map((s) => ({
      index: s.index,
      codec: s.codec_name ?? 'unknown',
      language: s.tags?.language ?? 'und',
      title: s.tags?.title ?? s.tags?.NAME ?? s.tags?.name ?? '',
      channels: s.channels,
      bitRate: s.bit_rate,
    }));
}

export function formatAudioTrackList(tracks: readonly AudioTrackInfo[]): string {
  return tracks
    .map((t) => {
      const title = t.title ? ` title=${JSON.stringify(t.title)}` : '';
      const ch = t.channels ? ` ${t.channels}ch` : '';
      return `index=${t.index} codec=${t.codec} language=${t.language}${ch}${title}`;
    })
    .join('\n');
}

/**
 * Resolve the stream to extract. When more than one audio stream exists,
 * `--audio-track` (or `--audio-stream`) is required so a reference dub cannot
 * be selected by accident.
 */
export function requireAudioTrack(
  tracks: readonly AudioTrackInfo[],
  requested: number | undefined,
): AudioTrackInfo {
  if (tracks.length === 0) {
    throw new RedubError('Source has no audio stream, so there is nothing to dub.');
  }
  if (requested !== undefined) {
    const found = tracks.find((t) => t.index === requested);
    if (!found) {
      throw new RedubError(
        `No audio stream with index ${requested}.`,
        `Available:\n${formatAudioTrackList(tracks)}`,
      );
    }
    return found;
  }
  if (tracks.length > 1) {
    throw new RedubError(
      `Source has ${tracks.length} audio streams; pass --audio-track <index> to choose the source language track.`,
      `Available:\n${formatAudioTrackList(tracks)}`,
    );
  }
  return tracks[0]!;
}
