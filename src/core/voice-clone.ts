/**
 * Qwen-Audio-TTS / CosyVoice voice cloning (`voice-enrollment`, action create_voice).
 *
 * Distinct from qwen-voice-enrollment used by qwen3-tts-vc-*: this path needs a
 * publicly fetchable URL, a 10-character alphanumeric prefix, and a target_model
 * of qwen-audio-3.0-tts-flash. After create, the voice may sit in DEPLOYING until
 * review returns OK.
 */

import { logRequestId, postJson } from './dashscope.js';
import { log, RedubError } from './log.js';
import { withRetry, type RetryOptions } from './pool.js';

export interface CloneVoiceRequest {
  endpoint: string;
  enrollmentModel: string;
  targetModel: string;
  prefix: string;
  url: string;
  language: string;
  maxPromptAudioLength: number;
  enablePreprocess: boolean;
  retry: RetryOptions;
}

export interface ClonedVoice {
  voice: string;
  targetModel: string;
}

const PREFIX_SAFE = /[^A-Za-z0-9]/g;

export function clonePrefixFor(speaker: string): string {
  const cleaned = speaker.replace(PREFIX_SAFE, '').slice(0, 10);
  if (!cleaned) return 'voice';
  return /^\d/.test(cleaned) ? `v${cleaned}`.slice(0, 10) : cleaned;
}

export function isCloneInstructVoiceId(voice: string): boolean {
  return /^qwen-audio-3\.0-tts-(?:flash|plus)-/i.test(voice);
}

export async function listEnrolledVoices(req: {
  endpoint: string;
  enrollmentModel: string;
  retry: RetryOptions;
}): Promise<Array<{ voiceId: string; status: string }>> {
  const found: Array<{ voiceId: string; status: string }> = [];
  for (let page = 0; page < 20; page++) {
    const raw = await withRetry(
      'voice-list',
      () =>
        postJson(
          req.endpoint,
          {
            model: req.enrollmentModel,
            input: { action: 'list_voice', page_index: page, page_size: 100 },
          },
          { timeoutMs: 60_000 },
        ),
      req.retry,
    );
    const list = (raw as { output?: { voice_list?: Array<{ voice_id?: string; voice?: string; status?: string }> } })
      .output?.voice_list;
    if (!list || list.length === 0) break;
    for (const row of list) {
      const voiceId = (row.voice_id ?? row.voice)?.trim();
      if (voiceId) found.push({ voiceId, status: row.status ?? '' });
    }
    if (list.length < 100) break;
  }
  return found;
}

export interface VoiceDetails {
  voiceId: string;
  status: string;
  resourceLink?: string;
  targetModel?: string;
  gmtCreate?: string;
  gmtModified?: string;
  /** Full `output` object from query_voice, for rejection reporting. */
  output: Record<string, unknown>;
}

export async function queryVoiceDetails(req: {
  endpoint: string;
  enrollmentModel: string;
  voiceId: string;
}): Promise<VoiceDetails> {
  const raw = await postJson(
    req.endpoint,
    {
      model: req.enrollmentModel,
      input: { action: 'query_voice', voice_id: req.voiceId },
    },
    { timeoutMs: 30_000 },
  );
  const output = ((raw as { output?: Record<string, unknown> }).output ?? {}) as Record<
    string,
    unknown
  >;
  const status = typeof output.status === 'string' ? output.status : '';
  return {
    voiceId: req.voiceId,
    status,
    resourceLink: typeof output.resource_link === 'string' ? output.resource_link : undefined,
    targetModel: typeof output.target_model === 'string' ? output.target_model : undefined,
    gmtCreate: typeof output.gmt_create === 'string' ? output.gmt_create : undefined,
    gmtModified: typeof output.gmt_modified === 'string' ? output.gmt_modified : undefined,
    output,
  };
}

export async function deleteEnrolledVoice(req: {
  endpoint: string;
  enrollmentModel: string;
  voiceId: string;
  retry: RetryOptions;
}): Promise<void> {
  await withRetry(
    'voice-delete',
    () =>
      postJson(
        req.endpoint,
        {
          model: req.enrollmentModel,
          input: { action: 'delete_voice', voice_id: req.voiceId },
        },
        { timeoutMs: 60_000 },
      ),
    req.retry,
  );
  log.info('deleted enrolled voice', { voice: req.voiceId });
}

export async function createClonedVoice(req: CloneVoiceRequest): Promise<ClonedVoice> {
  const prefix = clonePrefixFor(req.prefix);
  const raw = await withRetry(
    'voice-clone',
    () =>
      postJson(
        req.endpoint,
        {
          model: req.enrollmentModel,
          input: {
            action: 'create_voice',
            target_model: req.targetModel,
            prefix,
            url: req.url,
            language_hints: [req.language],
            max_prompt_audio_length: req.maxPromptAudioLength,
            enable_preprocess: req.enablePreprocess,
            enable_volume_normalization: 'false',
          },
        },
        { timeoutMs: 180_000 },
      ),
    req.retry,
  );
  logRequestId('voice-clone', raw);
  const out = (raw as { output?: { voice_id?: string; voice?: string; target_model?: string } })
    .output;
  const voice = (out?.voice_id ?? out?.voice)?.trim();
  if (!voice) {
    throw new RedubError(`Voice clone returned no voice id: ${JSON.stringify(raw).slice(0, 300)}`);
  }
  log.info('cloned a voice', { voice, targetModel: req.targetModel });
  await waitUntilReady(req, voice);
  return { voice, targetModel: out?.target_model ?? req.targetModel };
}

async function waitUntilReady(req: CloneVoiceRequest, voiceId: string): Promise<void> {
  const deadline = Date.now() + 120_000;
  while (Date.now() < deadline) {
    const details = await queryVoiceDetails({
      endpoint: req.endpoint,
      enrollmentModel: req.enrollmentModel,
      voiceId,
    });
    if (details.status === 'OK' || details.status === '') return;
    if (details.status === 'UNDEPLOYED') {
      throw new RedubError(
        `Cloned voice ${voiceId} was rejected (UNDEPLOYED): ${JSON.stringify(details.output)}`,
        'Enrollment failed. clone-sample will not reuse an older voice. Delete this id with: redub clone-delete <voice-id>',
      );
    }
    log.info('cloned voice still deploying', { voice: voiceId, status: details.status });
    await new Promise((r) => setTimeout(r, 3000));
  }
  const last = await queryVoiceDetails({
    endpoint: req.endpoint,
    enrollmentModel: req.enrollmentModel,
    voiceId,
  });
  throw new RedubError(
    `Cloned voice ${voiceId} did not become OK within 120 s (status ${last.status || 'unknown'}): ${JSON.stringify(last.output)}`,
  );
}
