/**
 * Minimal PCM-to-WAV wrapper. The Qwen-Audio WebSocket synthesizer can emit
 * raw 16-bit little-endian PCM; later pipeline stages all expect a WAV file.
 */

export function pcmToWav(
  pcm: Buffer,
  sampleRate: number,
  opts: { channels?: number; bitDepth?: number } = {},
): Buffer {
  const channels = opts.channels ?? 1;
  const bitDepth = opts.bitDepth ?? 16;
  const blockAlign = (channels * bitDepth) / 8;
  const byteRate = sampleRate * blockAlign;
  const header = Buffer.alloc(44);
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write('WAVE', 8);
  header.write('fmt ', 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(channels, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(byteRate, 28);
  header.writeUInt16LE(blockAlign, 32);
  header.writeUInt16LE(bitDepth, 34);
  header.write('data', 36);
  header.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([header, pcm]);
}

export function isWav(bytes: Buffer): boolean {
  return bytes.length >= 12 && bytes.subarray(0, 4).toString('ascii') === 'RIFF';
}
