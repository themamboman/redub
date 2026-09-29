/**
 * Create a Qwen voice-design voice from a natural-language description.
 *
 * Designed voices bind only to qwen3-tts-vd-* (verified 2026-09-16 against the
 * international Voice Design API). qwen3-tts-instruct-flash supports
 * `instructions` but not designed or cloned voices, so a description in
 * speakers.json trades per-line delivery notes for a custom timbre.
 */

import { logRequestId, postJson } from './dashscope.js';
import { log, RedubError } from './log.js';
import { withRetry, type RetryOptions } from './pool.js';

export interface DesignVoiceRequest {
  endpoint: string;
  enrollmentModel: string;
  targetModel: string;
  voicePrompt: string;
  preferredName: string;
  language: string;
  previewText: string;
  sampleRate: number;
  responseFormat: string;
  retry: RetryOptions;
}

export interface DesignedVoice {
  voice: string;
  targetModel: string;
}

const NAME_SAFE = /[^A-Za-z0-9_]/g;

export function preferredNameFor(speaker: string): string {
  const cleaned = speaker.replace(NAME_SAFE, '_').replace(/_+/g, '_').replace(/^_|_$/g, '');
  const base = (cleaned || 'spk').slice(0, 16);
  return /^\d/.test(base) ? `v_${base}`.slice(0, 16) : base;
}

export function isDesignedVoiceId(voice: string): boolean {
  return /(?:^|-)vd-/.test(voice) || voice.startsWith('qwen-tts-vd-');
}

export async function createDesignedVoice(req: DesignVoiceRequest): Promise<DesignedVoice> {
  const prompt = req.voicePrompt.trim();
  if (!prompt) {
    throw new RedubError('Voice design needs a description on the speaker assignment.');
  }
  const raw = await withRetry(
    'voice-design',
    () =>
      postJson(
        req.endpoint,
        {
          model: req.enrollmentModel,
          input: {
            action: 'create',
            target_model: req.targetModel,
            voice_prompt: prompt.slice(0, 2048),
            preview_text: req.previewText.slice(0, 1024),
            preferred_name: preferredNameFor(req.preferredName),
            language: req.language,
          },
          parameters: {
            sample_rate: req.sampleRate,
            response_format: req.responseFormat,
          },
        },
        { timeoutMs: 120_000 },
      ),
    req.retry,
  );
  logRequestId('voice-design', raw);
  const out = (raw as { output?: { voice?: string; target_model?: string } }).output;
  const voice = out?.voice?.trim();
  if (!voice) {
    throw new RedubError(`Voice design returned no voice id: ${JSON.stringify(raw).slice(0, 300)}`);
  }
  log.info('designed a voice', { voice, targetModel: req.targetModel });
  return { voice, targetModel: out?.target_model ?? req.targetModel };
}
