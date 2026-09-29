/**
 * Qwen-Audio-TTS (`qwen-audio-3.0-tts-flash`) over the DashScope WebSocket
 * SpeechSynthesizer protocol.
 *
 * Session flow (Singapore, verified against the 2026-09-11 realtime TTS docs):
 *   1. Connect to wss://{host}/api-ws/v1/inference with bearer + DataInspection.
 *   2. Send run-task (duplex, function SpeechSynthesizer).
 *   3. On task-started, send one continue-task with the line text, then finish-task.
 *   4. Collect binary audio frames until task-finished.
 *
 * Instruction control uses the parameter `instruction` (singular). A dropped
 * socket is a retryable error; the caller reconnects by running this whole
 * sequence again rather than resuming a half-open task.
 */

import { randomUUID } from 'node:crypto';
import { writeFile } from 'node:fs/promises';
import WebSocket from 'ws';
import { apiKey, DashScopeError } from './dashscope.js';
import { log, RedubError } from './log.js';
import { withRetry, type RetryOptions } from './pool.js';
import { TTS_RATE_MAX, TTS_RATE_MIN } from './speaking-rate.js';
import { isWav, pcmToWav } from './wav.js';

export interface WsTtsRequest {
  url: string;
  model: string;
  text: string;
  voice: string;
  instruction?: string;
  /** SpeechSynthesizer `rate`. Default 1. Range [0.5, 2.0]. */
  rate?: number;
  format?: 'pcm' | 'wav' | 'mp3';
  sampleRate?: number;
  retry: RetryOptions;
}

interface TaskHeader {
  event?: string;
  error_message?: string;
  error_code?: string;
  task_id?: string;
}

interface TaskMessage {
  header?: TaskHeader;
}

const OPEN_TIMEOUT_MS = 20_000;
const TASK_TIMEOUT_MS = 90_000;

export async function synthesizeLineWs(req: WsTtsRequest, outPath: string): Promise<void> {
  const format = req.format ?? 'pcm';
  const sampleRate = req.sampleRate ?? 24000;
  const bytes = await withRetry('tts-ws', () => runSpeechTask(req, format, sampleRate), req.retry);
  if (bytes.length === 0) {
    throw new RedubError('WebSocket TTS returned no audio.');
  }
  const wav = format === 'pcm' && !isWav(bytes) ? pcmToWav(bytes, sampleRate) : bytes;
  await writeFile(outPath, wav);
  log.debug('tts-ws line written', { path: outPath, bytes: wav.length });
}

async function runSpeechTask(
  req: WsTtsRequest,
  format: 'pcm' | 'wav' | 'mp3',
  sampleRate: number,
): Promise<Buffer> {
  const taskId = randomUUID();
  const chunks: Buffer[] = [];
  let started = false;
  let finished = false;

  const ws = await openSocket(req.url);
  let closing = false;

  const result = new Promise<Buffer>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(
        new DashScopeError(`websocket TTS timed out after ${TASK_TIMEOUT_MS} ms`, {
          code: 'ETIMEDOUT',
        }),
      );
    }, TASK_TIMEOUT_MS);

    const fail = (err: Error) => {
      clearTimeout(timer);
      reject(err);
    };

    ws.on('message', (data, isBinary) => {
      if (isBinary) {
        const buf = Buffer.isBuffer(data) ? data : Buffer.from(data as ArrayBuffer);
        if (buf.length > 0) chunks.push(buf);
        return;
      }

      let parsed: TaskMessage;
      try {
        const text = typeof data === 'string' ? data : Buffer.from(data as Buffer).toString('utf8');
        parsed = JSON.parse(text) as TaskMessage;
      } catch {
        return;
      }

      const event = parsed.header?.event;
      if (event === 'task-started') {
        if (started) return;
        started = true;
        sendContinueAndFinish(ws, taskId, req.text).catch(fail);
        return;
      }
      if (event === 'task-finished') {
        finished = true;
        clearTimeout(timer);
        resolve(Buffer.concat(chunks));
        return;
      }
      if (event === 'task-failed') {
        const detail = parsed.header?.error_message ?? 'task-failed';
        fail(
          new DashScopeError(detail, {
            code: parsed.header?.error_code,
            requestId: parsed.header?.task_id,
          }),
        );
      }
    });

    ws.on('error', (err) => {
      if (closing || finished) return;
      fail(new DashScopeError(`websocket error: ${err.message}`, { code: 'ECONNRESET' }));
    });

    ws.on('close', (code, reason) => {
      if (finished || closing) return;
      const why = reason.toString() || `code ${code}`;
      fail(new DashScopeError(`websocket unexpected close (${why})`, { code: 'ECONNRESET' }));
    });
  });

  try {
    await sendJson(ws, {
      header: { action: 'run-task', task_id: taskId, streaming: 'duplex' },
      payload: {
        task_group: 'audio',
        task: 'tts',
        function: 'SpeechSynthesizer',
        model: req.model,
        parameters: {
          text_type: 'PlainText',
          voice: req.voice,
          format,
          sample_rate: sampleRate,
          volume: 50,
          rate: clampTtsRate(req.rate),
          pitch: 1,
          enable_ssml: false,
          ...(req.instruction?.trim() ? { instruction: req.instruction.trim() } : {}),
        },
        input: {},
      },
    });
    return await result;
  } finally {
    closing = true;
    closeQuietly(ws);
  }
}

function openSocket(url: string): Promise<WebSocket> {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(url, {
      headers: {
        Authorization: `bearer ${apiKey()}`,
        'X-DashScope-DataInspection': 'enable',
      },
    });
    const timer = setTimeout(() => {
      ws.terminate();
      reject(
        new DashScopeError(`websocket connect timed out after ${OPEN_TIMEOUT_MS} ms`, {
          code: 'ETIMEDOUT',
        }),
      );
    }, OPEN_TIMEOUT_MS);
    ws.once('open', () => {
      clearTimeout(timer);
      resolve(ws);
    });
    ws.once('error', (err) => {
      clearTimeout(timer);
      reject(new DashScopeError(`websocket connect failed: ${err.message}`, { code: 'ECONNRESET' }));
    });
  });
}

async function sendContinueAndFinish(ws: WebSocket, taskId: string, text: string): Promise<void> {
  await sendJson(ws, {
    header: { action: 'continue-task', task_id: taskId, streaming: 'duplex' },
    payload: { input: { text } },
  });
  await sendJson(ws, {
    header: { action: 'finish-task', task_id: taskId, streaming: 'duplex' },
    payload: { input: {} },
  });
}

function sendJson(ws: WebSocket, body: unknown): Promise<void> {
  return new Promise((resolve, reject) => {
    if (ws.readyState !== WebSocket.OPEN) {
      reject(new DashScopeError('websocket not established', { code: 'ECONNRESET' }));
      return;
    }
    ws.send(JSON.stringify(body), (err) => {
      if (err) reject(new DashScopeError(`websocket send failed: ${err.message}`, { code: 'EPIPE' }));
      else resolve();
    });
  });
}

function closeQuietly(ws: WebSocket): void {
  try {
    if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
      ws.close();
    }
  } catch {
    // already gone
  }
}

function clampTtsRate(rate: number | undefined): number {
  const n = typeof rate === 'number' && Number.isFinite(rate) ? rate : 1;
  return Math.min(TTS_RATE_MAX, Math.max(TTS_RATE_MIN, n));
}
