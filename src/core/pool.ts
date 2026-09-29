/**
 * Bounded-concurrency task runner with exponential backoff.
 *
 * Used for TTS and translation calls. Retries are only attempted for errors the
 * caller marks retryable (rate limits and transient server errors); a bad
 * request is surfaced immediately rather than retried five times.
 */

import { log } from './log.js';

export interface RetryOptions {
  maxRetries: number;
  baseMs: number;
  maxMs: number;
  /** Return true when the error is worth retrying. */
  isRetryable?: (err: unknown) => boolean;
}

export function defaultIsRetryable(err: unknown): boolean {
  const e = err as { status?: number; statusCode?: number; code?: string; message?: string };
  const status = e.status ?? e.statusCode;
  if (typeof status === 'number') {
    if (status === 429) return true;
    if (status >= 500 && status < 600) return true;
    return false;
  }
  const code = e.code ?? '';
  if (['ECONNRESET', 'ETIMEDOUT', 'ECONNREFUSED', 'EAI_AGAIN', 'EPIPE'].includes(code)) {
    return true;
  }
  return /throttl|rate.?limit|timed?\s*out|timeout|temporarily|websocket|unexpected close|socket hang up|not established/i.test(
    e.message ?? '',
  );
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

export async function withRetry<T>(
  label: string,
  fn: (attempt: number) => Promise<T>,
  opts: RetryOptions,
): Promise<T> {
  const isRetryable = opts.isRetryable ?? defaultIsRetryable;
  let lastErr: unknown;

  for (let attempt = 0; attempt <= opts.maxRetries; attempt++) {
    try {
      return await fn(attempt);
    } catch (err) {
      lastErr = err;
      if (attempt === opts.maxRetries || !isRetryable(err)) throw err;

      // Exponential backoff with jitter, so parallel workers do not retry in lockstep.
      const backoff = Math.min(opts.baseMs * 2 ** attempt, opts.maxMs);
      const delay = Math.round(backoff * (0.5 + Math.random() * 0.5));
      log.warn('retrying after error', {
        label,
        attempt: attempt + 1,
        delayMs: delay,
        error: (err as Error).message?.slice(0, 200),
      });
      await sleep(delay);
    }
  }
  throw lastErr;
}

/**
 * Run tasks over items with at most `concurrency` in flight, preserving the
 * input order in the results array.
 */
export async function mapPool<T, R>(
  items: readonly T[],
  concurrency: number,
  worker: (item: T, index: number) => Promise<R>,
  onProgress?: (done: number, total: number) => void,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let next = 0;
  let done = 0;

  const runners = Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    for (;;) {
      const i = next++;
      if (i >= items.length) return;
      results[i] = await worker(items[i] as T, i);
      done++;
      onProgress?.(done, items.length);
    }
  });

  await Promise.all(runners);
  return results;
}
