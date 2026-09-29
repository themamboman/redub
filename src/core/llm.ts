/**
 * OpenAI-compatible chat calls against Model Studio, used by translation.
 */

import { z } from 'zod';
import { logRequestId, postJson } from './dashscope.js';
import { log, RedubError } from './log.js';
import { withRetry, type RetryOptions } from './pool.js';

const ChatResponseSchema = z
  .object({
    choices: z
      .array(
        z.object({
          message: z.object({ content: z.string().nullable().optional() }).passthrough(),
        }),
      )
      .min(1),
  })
  .passthrough();

export async function chatJson(opts: {
  endpoint: string;
  model: string;
  system: string;
  user: string;
  temperature: number;
  retry: RetryOptions;
  timeoutMs?: number;
}): Promise<unknown> {
  const body = {
    model: opts.model,
    temperature: opts.temperature,
    enable_thinking: false,
    response_format: { type: 'json_object' },
    messages: [
      { role: 'system', content: opts.system },
      { role: 'user', content: opts.user },
    ],
  };

  const raw = await withRetry('llm', () => postJson(`${opts.endpoint.replace(/\/+$/, '')}/chat/completions`, body, {
    timeoutMs: opts.timeoutMs ?? 300_000,
  }), opts.retry);
  logRequestId('llm', raw);

  const parsed = ChatResponseSchema.safeParse(raw);
  if (!parsed.success) {
    throw new RedubError(`Unexpected LLM response: ${JSON.stringify(raw).slice(0, 300)}`);
  }
  const content = parsed.data.choices[0]?.message.content?.trim();
  if (!content) throw new RedubError('The LLM returned an empty message.');

  try {
    return JSON.parse(content) as unknown;
  } catch {
    log.warn('LLM did not return JSON, wrapping the raw text');
    throw new RedubError(`The LLM returned non-JSON: ${content.slice(0, 200)}`);
  }
}
