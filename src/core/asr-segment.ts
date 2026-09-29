/**
 * Re-recognise one already-timed segment with a synchronous ASR model.
 *
 * Used for the qwen-audio (zh, timing) vs qwen3-asr-flash (yue, text) A/B:
 * the segmenter stays on word timestamps; this call is text-only.
 */

import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { BinaryConfig } from './binaries.js';
import { postJson } from './dashscope.js';
import { withRetry } from './pool.js';
import { buildSyncAsrBody } from '../asr/chunked.js';
import { encodeForAsr, mimeFor } from '../asr/encode.js';
import { textFromQwen3Sync } from '../asr/types.js';

export async function recogniseSegment(opts: {
  audioPath: string;
  start: number;
  end: number;
  model: string;
  languageHints: string[];
  endpoint: string;
  cfg?: BinaryConfig;
}): Promise<string> {
  const duration = Math.max(0.08, opts.end - opts.start);
  const tmp = await mkdtemp(join(tmpdir(), 'redub-seg-asr-'));
  try {
    const encoded = join(tmp, 'slice.opus');
    await encodeForAsr(opts.audioPath, encoded, 'opus', {
      startSeconds: opts.start,
      durationSeconds: duration,
      cfg: opts.cfg,
    });
    const b64 = (await readFile(encoded)).toString('base64');
    const dataUri = `data:${mimeFor('opus')};base64,${b64}`;
    const body = buildSyncAsrBody({
      model: opts.model,
      dataUri,
      codec: 'opus',
      languageHints: opts.languageHints,
    });
    const raw = await withRetry(
      'asr-segment',
      () => postJson(opts.endpoint, body, { timeoutMs: 60_000 }),
      { maxRetries: 3, baseMs: 800, maxMs: 8_000 },
    );
    return textFromQwen3Sync(raw)?.trim() ?? '';
  } finally {
    await rm(tmp, { recursive: true, force: true });
  }
}

export function textsDiffer(a: string, b: string): boolean {
  const norm = (s: string) =>
    s
      .normalize('NFKC')
      .replace(/[\s.,!?~…·。！？、，；：""''「」『』（）()[\]【】—–\-_*]+/g, '')
      .trim();
  return norm(a) !== norm(b);
}
