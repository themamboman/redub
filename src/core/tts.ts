/**
 * Qwen-TTS (instruct-flash) over the DashScope multimodal HTTP endpoint.
 *
 * Audio comes back as a 24-hour URL, not inline. The URL is an Alibaba OSS
 * signed link; sending a bearer token to it makes it 403, so the download
 * goes out with no Authorization header.
 */

import { writeFile } from 'node:fs/promises';
import { fetchSignedBinary, logRequestId, postJson } from './dashscope.js';
import { log, RedubError } from './log.js';
import { withRetry, type RetryOptions } from './pool.js';

export interface TtsRequest {
  endpoint: string;
  model: string;
  text: string;
  voice: string;
  languageType: string;
  instructions?: string;
  optimizeInstructions?: boolean;
  retry: RetryOptions;
}

const TtsResponseShape = (raw: unknown): { url?: string } => {
  const out = (raw as { output?: { audio?: { url?: string } } } | null)?.output;
  return { url: out?.audio?.url };
};

export async function synthesizeLine(req: TtsRequest, outPath: string): Promise<{ url: string }> {
  const input: Record<string, unknown> = {
    text: req.text,
    voice: req.voice,
    language_type: req.languageType,
  };
  if (req.instructions?.trim()) {
    input.instructions = req.instructions.trim();
    if (req.optimizeInstructions) input.optimize_instructions = true;
  }

  const raw = await withRetry(
    'tts',
    () =>
      postJson(req.endpoint, { model: req.model, input }, { timeoutMs: 120_000 }),
    req.retry,
  );
  logRequestId('tts', raw);

  const url = TtsResponseShape(raw).url;
  if (!url) {
    throw new RedubError(`TTS returned no audio URL: ${JSON.stringify(raw).slice(0, 300)}`);
  }

  const bytes = await withRetry('tts download', () => fetchSignedBinary(url), req.retry);
  await writeFile(outPath, bytes);
  log.debug('tts line written', { path: outPath, bytes: bytes.length });
  return { url };
}
