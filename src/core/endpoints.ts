/**
 * Endpoint resolution for Model Studio.
 *
 * One knob: DASHSCOPE_HOST, a bare hostname. Every URL is built as
 * `https://${host}${path}`, so switching regions or moving to a workspace-scoped
 * host is a single environment variable and no code change:
 *
 *   dashscope-intl.aliyuncs.com                     shared international host (default)
 *   {workspaceId}.ap-southeast-1.maas.aliyuncs.com  workspace-scoped Singapore host
 *
 * The paths themselves live in config/models.json, since they are API facts
 * rather than deployment choices, and they are identical across hosts.
 */

import { log, RedubError } from './log.js';
import type { EndpointPaths, Models } from '../schema/config.js';

/** Used when DASHSCOPE_HOST is unset. Documented as remaining fully functional. */
export const DEFAULT_HOST = 'dashscope-intl.aliyuncs.com';

/** A hostname, optionally with a port. No scheme, no path. */
const HOSTNAME = /^[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?(:\d+)?$/;

/**
 * Normalise a host value.
 *
 * Forgiving about a pasted `https://` prefix and a trailing slash, because
 * copying a hostname out of documentation or a console reliably brings those
 * along. Anything else that is not a plain hostname is rejected rather than
 * patched up, since a stray path segment would silently produce URLs like
 * `https://host/foo/api/v1/tasks` that 404 in a way that looks like an API fault.
 */
export function normaliseHost(raw: string): string {
  const stripped = raw
    .trim()
    .replace(/^https?:\/\//i, '')
    .replace(/\/+$/, '');

  if (!stripped || !HOSTNAME.test(stripped)) {
    throw new RedubError(
      `DASHSCOPE_HOST is not a bare hostname: ${JSON.stringify(raw)}`,
      'Give just the host, e.g. dashscope-intl.aliyuncs.com or ' +
        'llm-xxxxxxxx.ap-southeast-1.maas.aliyuncs.com. No scheme and no path.',
    );
  }
  return stripped;
}

/** The host every API call will use: DASHSCOPE_HOST, else the configured default. */
export function resolveHost(defaultHost: string = DEFAULT_HOST): string {
  const fromEnv = process.env.DASHSCOPE_HOST?.trim();
  if (fromEnv) return normaliseHost(fromEnv);
  return normaliseHost(defaultHost);
}

export function endpointUrl(host: string, path: string): string {
  return `https://${host}${path.startsWith('/') ? path : `/${path}`}`;
}

/** CosyVoice / Qwen-Audio-TTS realtime SpeechSynthesizer. */
export const TTS_WEBSOCKET_PATH = '/api-ws/v1/inference';

export function websocketUrl(host: string, path: string = TTS_WEBSOCKET_PATH): string {
  const p = path.startsWith('/') ? path : `/${path}`;
  return `wss://${host}${p}`;
}

export type ResolvedEndpoints = EndpointPaths & {
  host: string;
  /** True when the host came from the environment rather than the default. */
  fromEnv: boolean;
  /** WebSocket SpeechSynthesizer for qwen-audio-3.0-tts-flash. */
  ttsWebsocket: string;
};

/**
 * Expand the paths in models.json into full URLs.
 *
 * Resolved once per command so a run cannot mix hosts halfway through, and so
 * the host in use is logged exactly once.
 */
export function resolveEndpoints(endpoints: Models['endpoints']): ResolvedEndpoints {
  const host = resolveHost(endpoints.defaultHost);
  const fromEnv = Boolean(process.env.DASHSCOPE_HOST?.trim());

  const urls = Object.fromEntries(
    Object.entries(endpoints.paths).map(([name, path]) => [name, endpointUrl(host, path)]),
  ) as EndpointPaths;

  log.debug('resolved API host', { host, source: fromEnv ? 'DASHSCOPE_HOST' : 'default' });
  return { ...urls, host, fromEnv, ttsWebsocket: websocketUrl(host) };
}
