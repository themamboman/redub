/**
 * Preparing audio for the ASR APIs.
 *
 * Two constraints drive everything here. Speaker diarization is documented as
 * mono-only, so the stereo dialogue stem must be downmixed. And no ASR model
 * gains anything above 16 kHz, so sending 44.1 kHz just pays for bandwidth.
 *
 * Codec choice differs between the two paths, for a reason worth recording:
 *
 *  - filetrans (upload): FLAC. Lossless, so the codec cannot cost recognition
 *    accuracy. Measured on a dialogue stem: 34 MB per hour, about 19x smaller
 *    than the 44.1 kHz stereo source, which takes a 113-minute film from 1.2 GB
 *    - uncomfortably near the API's 2 GB cap - to roughly 65 MB. A separated
 *    dialogue stem is mostly silence, which is exactly what FLAC compresses best.
 *  - chunked (base64 inline): Opus, 10 MB per hour. Not a preference but a
 *    restriction: the synchronous model's required `format` parameter only
 *    accepts wav, mp3 or opus, so FLAC is not available there. At 32 kbps a full
 *    4.5-minute chunk is about 1 MB base64, comfortably inside the 10 MB cap.
 */

import { stat } from 'node:fs/promises';
import type { BinaryConfig } from '../core/binaries.js';
import { ffmpeg } from '../core/ffmpeg.js';
import { log, RedubError } from '../core/log.js';

/** Every ASR path uses this: mono, because diarization requires it. */
export const ASR_CHANNELS = 1;
export const ASR_SAMPLE_RATE = 16000;

export type AsrCodec = 'flac' | 'opus' | 'mp3' | 'wav';

export interface EncodeOptions {
  /** Seek into the source, for chunking. */
  startSeconds?: number;
  durationSeconds?: number;
  /** Bitrate for the lossy codecs. 32k is ample for 16 kHz mono speech. */
  bitrateKbps?: number;
  cfg?: BinaryConfig;
}

export function extensionFor(codec: AsrCodec): string {
  // Ogg-contained Opus, which is what ffmpeg's libopus encoder produces and
  // what "opus" means in every published example.
  return codec === 'opus' ? '.opus' : `.${codec}`;
}

/** MIME type for a base64 data URI. */
export function mimeFor(codec: AsrCodec): string {
  switch (codec) {
    case 'wav':
      return 'audio/wav';
    // Documented as audio/mp3 in one parameter description but audio/mpeg in the
    // base64 section and every code sample; the samples win.
    case 'mp3':
      return 'audio/mpeg';
    case 'opus':
      return 'audio/ogg';
    case 'flac':
      return 'audio/flac';
  }
}

/**
 * The `format` value the synchronous API requires. It is a closed set, which is
 * why the chunked path cannot use FLAC.
 */
export function syncFormatFor(codec: AsrCodec): string {
  if (codec === 'flac') {
    throw new RedubError(
      'The synchronous ASR model does not accept FLAC.',
      'Its `format` parameter only allows wav, mp3 or opus.',
    );
  }
  return codec;
}

function codecArgs(codec: AsrCodec, bitrateKbps: number): string[] {
  switch (codec) {
    case 'flac':
      // Level 8 is the slowest and smallest; the input is small enough that the
      // extra encode time is irrelevant next to the upload it saves.
      return ['-c:a', 'flac', '-compression_level', '8'];
    case 'opus':
      // voip tuning is optimised for speech intelligibility over music fidelity,
      // which is exactly the tradeoff wanted for a dialogue stem.
      return [
        '-c:a',
        'libopus',
        '-b:a',
        `${bitrateKbps}k`,
        '-application',
        'voip',
        '-vbr',
        'on',
      ];
    case 'mp3':
      return ['-c:a', 'libmp3lame', '-b:a', `${bitrateKbps}k`];
    case 'wav':
      return ['-c:a', 'pcm_s16le'];
  }
}

/**
 * Encode (a slice of) an audio file to mono 16 kHz in the given codec.
 *
 * Returns the output size so callers can check it against an API limit before
 * spending a request.
 */
export async function encodeForAsr(
  input: string,
  output: string,
  codec: AsrCodec,
  opts: EncodeOptions = {},
): Promise<{ path: string; bytes: number }> {
  const args: string[] = ['-y'];

  // -ss before -i seeks without decoding the skipped part. Accuracy is not a
  // concern for WAV input, which is uncompressed and therefore exactly seekable.
  if (opts.startSeconds !== undefined) args.push('-ss', opts.startSeconds.toFixed(3));
  args.push('-i', input);
  if (opts.durationSeconds !== undefined) args.push('-t', opts.durationSeconds.toFixed(3));

  args.push(
    '-vn',
    '-ac',
    String(ASR_CHANNELS),
    '-ar',
    String(ASR_SAMPLE_RATE),
    ...codecArgs(codec, opts.bitrateKbps ?? 32),
    output,
  );

  await ffmpeg(args, { cfg: opts.cfg });
  const bytes = (await stat(output)).size;

  log.debug('encoded for ASR', {
    codec,
    mb: Math.round((bytes / 1e6) * 100) / 100,
    seconds: opts.durationSeconds,
  });
  return { path: output, bytes };
}

/** Base64 inflates by 4/3, plus padding. Exact, so a limit check can be trusted. */
export function base64Size(bytes: number): number {
  return 4 * Math.ceil(bytes / 3);
}

/**
 * Confirm an encoded chunk will fit once base64'd.
 *
 * Checked before sending rather than after a rejection, because the limit
 * applies to the *encoded* payload and it is easy to build a chunk that looks
 * comfortably under 10 MB on disk and is not.
 */
export function assertFitsBase64(bytes: number, limitBytes: number, label: string): void {
  const encoded = base64Size(bytes);
  if (encoded > limitBytes) {
    throw new RedubError(
      `${label} is ${(bytes / 1e6).toFixed(1)} MB, which is ` +
        `${(encoded / 1e6).toFixed(1)} MB once base64 encoded, over the ` +
        `${(limitBytes / 1e6).toFixed(1)} MB request limit.`,
      'Lower asr.chunked.maxChunkSeconds or asr.chunked.bitrateKbps in config/models.json.',
    );
  }
}
