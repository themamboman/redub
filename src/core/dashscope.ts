/**
 * Minimal HTTP client for Alibaba Cloud Model Studio (DashScope).
 *
 * Deliberately not the official SDK: redub only needs three verbs (submit a
 * task, poll a task, download a result), and the SDK does not support some
 * fields we rely on. Errors are surfaced with their HTTP status attached so
 * `defaultIsRetryable` in pool.ts can distinguish a rate limit from a bad
 * request without parsing message strings.
 */

import { log, RedubError } from './log.js';

export class DashScopeError extends Error {
  readonly status?: number;
  readonly code?: string;
  readonly requestId?: string;

  constructor(
    message: string,
    opts: { status?: number; code?: string; requestId?: string } = {},
  ) {
    super(message);
    this.name = 'DashScopeError';
    this.status = opts.status;
    this.code = opts.code;
    this.requestId = opts.requestId;
  }
}

/** Read the API key, failing with an actionable message rather than a 401. */
export function apiKey(): string {
  const key = process.env.DASHSCOPE_API_KEY?.trim();
  if (!key) {
    throw new RedubError(
      'DASHSCOPE_API_KEY is not set.',
      'Create a Singapore-region key at bailian.console.alibabacloud.com and put it in .env',
    );
  }
  return key;
}

interface DashScopeEnvelope {
  code?: string;
  message?: string;
  request_id?: string;
  output?: unknown;
}

/**
 * DashScope reports some failures with HTTP 200 and a top-level `code`, so the
 * status alone is not enough to tell success from failure.
 */
function raiseIfError(body: unknown, status: number, url: string): void {
  const env = body as DashScopeEnvelope | null;
  const code = env?.code;
  // An empty-string code appears on some successful responses.
  if (status >= 400 || (typeof code === 'string' && code.length > 0)) {
    const detail = env?.message ?? `HTTP ${status}`;
    throw new DashScopeError(`${code ? `${code}: ` : ''}${detail}`, {
      status,
      code,
      requestId: env?.request_id,
    });
  }
}

async function readBody(res: Response, url: string): Promise<unknown> {
  const text = await res.text();
  if (!text) return {};
  try {
    return JSON.parse(text) as unknown;
  } catch {
    // A non-JSON body means a gateway or proxy answered, not the API.
    throw new DashScopeError(
      `${url} returned non-JSON (HTTP ${res.status}): ${text.slice(0, 200)}`,
      { status: res.status },
    );
  }
}

export interface RequestOptions {
  /** Extra headers, e.g. X-DashScope-Async. */
  headers?: Record<string, string>;
  timeoutMs?: number;
}

export async function postJson(
  url: string,
  body: unknown,
  opts: RequestOptions = {},
): Promise<unknown> {
  const res = await fetchWithTimeout(url, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${apiKey()}`,
      'Content-Type': 'application/json',
      ...opts.headers,
    },
    body: JSON.stringify(body),
  }, opts.timeoutMs ?? 120_000);

  const parsed = await readBody(res, url);
  raiseIfError(parsed, res.status, url);
  return parsed;
}

export async function getJson(url: string, opts: RequestOptions = {}): Promise<unknown> {
  const res = await fetchWithTimeout(url, {
    method: 'GET',
    headers: { Authorization: `Bearer ${apiKey()}`, ...opts.headers },
  }, opts.timeoutMs ?? 60_000);

  const parsed = await readBody(res, url);
  raiseIfError(parsed, res.status, url);
  return parsed;
}

/**
 * Download a result document from a pre-signed URL.
 *
 * No Authorization header: the signature is already in the query string, and
 * sending a bearer token to an OSS URL makes it reject the request.
 */
export async function fetchSignedBinary(url: string, timeoutMs = 120_000): Promise<Buffer> {
  const res = await fetchWithTimeout(url, { method: 'GET' }, timeoutMs);
  if (!res.ok) {
    const text = (await res.text()).slice(0, 300);
    throw new DashScopeError(`audio download failed (HTTP ${res.status}): ${text}`, {
      status: res.status,
    });
  }
  return Buffer.from(await res.arrayBuffer());
}

export async function fetchSignedJson(url: string, timeoutMs = 120_000): Promise<unknown> {
  const res = await fetchWithTimeout(url, { method: 'GET' }, timeoutMs);
  if (!res.ok) {
    const text = (await res.text()).slice(0, 300);
    throw new DashScopeError(`result download failed (HTTP ${res.status}): ${text}`, {
      status: res.status,
    });
  }
  const text = await res.text();
  try {
    return JSON.parse(text) as unknown;
  } catch {
    throw new DashScopeError(`result document is not JSON: ${text.slice(0, 200)}`);
  }
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number,
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch (err) {
    if ((err as Error).name === 'AbortError') {
      // Marked retryable via its message; see defaultIsRetryable.
      throw new DashScopeError(`request to ${url} timed out after ${timeoutMs} ms`);
    }
    const e = err as NodeJS.ErrnoException;
    throw new DashScopeError(`request to ${url} failed: ${e.message}`, {
      code: e.code,
    });
  } finally {
    clearTimeout(timer);
  }
}

export function logRequestId(label: string, body: unknown): void {
  const id = (body as DashScopeEnvelope | null)?.request_id;
  if (id) log.debug('dashscope request', { label, requestId: id });
}
