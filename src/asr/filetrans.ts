/**
 * Asynchronous file transcription via `qwen-audio-3.0-asr-flash-filetrans`.
 *
 * Shape of the exchange: POST the job with `X-DashScope-Async: enable`, get a
 * task id, poll `/tasks/{id}` every few seconds, then download a JSON document
 * from the pre-signed `transcription_url` in the result. The transcript is never
 * inline in the poll response.
 *
 * This is the only provider that gives speaker labels, which is why it is the
 * default when OSS credentials exist. Its constraints shape the rest of stage 4:
 * mono audio only, one URL per request, and audio kept under two hours.
 */

import { fetchSignedJson, getJson, logRequestId, postJson } from '../core/dashscope.js';
import { log, RedubError } from '../core/log.js';
import { withRetry } from '../core/pool.js';
import {
  SubmitResponseSchema,
  TaskOutputSchema,
  TERMINAL_STATUSES,
  TranscriptionDocSchema,
  type RawSentence,
  type TaskOutput,
  type TranscriptionDoc,
} from './types.js';

export interface FiletransRequest {
  audioUrl: string;
  model: string;
  languageHints: string[];
  diarizationEnabled: boolean;
  /** Hint only; the service may still return a different number of speakers. */
  speakerCount?: number;
  /** Inline hotwords: source-language word to weight. */
  vocabulary?: Record<string, number>;
  endpoints: { asrTranscription: string; tasks: string };
  /**
   * Called with the downloaded document before it is parsed, so the response is
   * on disk even if validation then rejects it.
   */
  onRawResult?: (raw: unknown) => Promise<void>;
}

export interface FiletransResult {
  doc: TranscriptionDoc;
  taskId: string;
  /** Billed audio seconds, as reported by the service. */
  billedSeconds?: number;
  transcriptionUrl: string;
}

const POLL_INTERVAL_MS = 3000;
const RETRY = { maxRetries: 4, baseMs: 1000, maxMs: 30_000 };

/** Submit the job and return its task id. */
async function submit(req: FiletransRequest): Promise<string> {
  const parameters: Record<string, unknown> = {
    // Mono input, so only track 0 exists. Each requested channel is billed
    // separately, so never ask for more than we need.
    channel_id: [0],
  };
  if (req.languageHints.length > 0) {
    // The model accepts at most four hints and ignores extras.
    parameters.language_hints = req.languageHints.slice(0, 4);
  }
  if (req.diarizationEnabled) {
    parameters.diarization_enabled = true;
    // Omitted unless asked for: auto-detection beats a guess, and the parameter
    // only guides the algorithm rather than pinning the count.
    if (req.speakerCount !== undefined) parameters.speaker_count = req.speakerCount;
  }
  if (req.vocabulary && Object.keys(req.vocabulary).length > 0) {
    parameters.vocabulary = req.vocabulary;
  }

  const body = {
    model: req.model,
    // Always an array, but exactly one URL is allowed per request.
    input: { file_urls: [req.audioUrl] },
    // Must always be present. A missing `parameters` object submits fine and
    // then fails recognition, which is a nasty way to lose a long job.
    parameters,
  };

  log.debug('submitting transcription task', {
    model: req.model,
    diarization: req.diarizationEnabled,
    speakerCount: req.speakerCount ?? 'auto',
    languageHints: parameters.language_hints ?? 'auto',
  });

  const raw = await withRetry('asr submit', () =>
    postJson(req.endpoints.asrTranscription, body, {
      headers: { 'X-DashScope-Async': 'enable' },
    }),
  RETRY);
  logRequestId('asr submit', raw);

  const parsed = SubmitResponseSchema.safeParse(raw);
  if (!parsed.success) {
    throw new RedubError(
      `Unexpected transcription submit response: ${JSON.stringify(raw).slice(0, 300)}`,
    );
  }
  return parsed.data.output.task_id;
}

/** Poll until the task reaches a terminal state, or the deadline passes. */
async function pollUntilDone(
  taskId: string,
  tasksEndpoint: string,
  timeoutMs: number,
): Promise<{ output: TaskOutput; billedSeconds?: number }> {
  const url = `${tasksEndpoint.replace(/\/+$/, '')}/${encodeURIComponent(taskId)}`;
  const deadline = Date.now() + timeoutMs;
  let lastStatus = '';

  for (;;) {
    const raw = await withRetry('asr poll', () => getJson(url), RETRY);
    const envelope = raw as { output?: unknown; usage?: { duration?: number } };

    // The docs' failure example prints these fields at the top level while the
    // success example nests them under `output`, so accept either.
    const outParsed = TaskOutputSchema.safeParse(envelope.output ?? raw);
    if (!outParsed.success) {
      throw new RedubError(
        `Unexpected transcription poll response: ${JSON.stringify(raw).slice(0, 300)}`,
      );
    }
    const out = outParsed.data;

    if (out.task_status !== lastStatus) {
      log.debug('task status', { taskId, status: out.task_status });
      lastStatus = out.task_status;
    }

    if (TERMINAL_STATUSES.has(out.task_status)) {
      return { output: out, billedSeconds: envelope.usage?.duration };
    }

    if (Date.now() >= deadline) {
      throw new RedubError(
        `Transcription task ${taskId} was still ${out.task_status} after ` +
          `${Math.round(timeoutMs / 60_000)} minutes.`,
        'The task keeps running server-side; rerun the stage to resume polling ' +
          'within 24 hours, or check the Model Studio console.',
      );
    }

    const waited = Math.round((timeoutMs - (deadline - Date.now())) / 1000);
    log.progress(`transcribing, ${out.task_status.toLowerCase()} (${waited}s elapsed)`);
    await new Promise((r) => setTimeout(r, POLL_INTERVAL_MS));
  }
}

/**
 * Turn a terminal task output into the transcription URL, with the failure modes
 * separated out because they need very different responses from the user.
 */
function resultUrl(out: TaskOutput, taskId: string): string {
  if (out.task_status === 'UNKNOWN') {
    throw new RedubError(
      `Transcription task ${taskId} is unknown to the service.`,
      'Tasks are only queryable for 24 hours. Rerun with --force to submit a new one.',
    );
  }
  if (out.task_status === 'CANCELED') {
    throw new RedubError(`Transcription task ${taskId} was canceled.`);
  }

  const first = out.results?.[0];

  // A whole-task failure with no per-file result: bad request, quota, auth.
  if (!first) {
    throw new RedubError(
      `Transcription task ${taskId} failed: ${out.code ?? ''} ${out.message ?? out.task_status}`.trim(),
    );
  }

  // The overall status goes SUCCEEDED when *any* subtask succeeds, so the
  // per-file status is the one that matters even with a single file.
  if (first.subtask_status !== 'SUCCEEDED' || !first.transcription_url) {
    throw new RedubError(
      `Transcription failed: ${first.code ?? 'unknown'} ${first.message ?? ''}`.trim(),
      subtaskHint(first.code),
    );
  }
  return first.transcription_url;
}

function subtaskHint(code?: string): string | undefined {
  switch (code) {
    case 'FILE_DOWNLOAD_FAILED':
    case 'FILE_404_NOT_FOUND':
    case 'FILE_403_FORBIDDEN':
      return 'The service could not fetch the URL. Check that the uploaded object still ' +
        'exists, that its signed URL has not expired, and that Alibaba can reach the host ' +
        '(OSS or R2). FILE_403_FORBIDDEN usually means the URL was unsigned or the signature rejected.';
    case 'FILE_TOO_LARGE':
      return 'The limit is 2 GB. Trim the working clip with `redub init --start/--duration`.';
    case 'AUDIO_DURATION_TOO_LONG':
      return 'The limit is 12 hours, and 2 hours with diarization enabled.';
    case 'NO_INPUT_AUDIO_ERROR':
    case 'NO_VALID_AUDIO_ERROR':
      return 'No speech was detected. Check that dialogue.wav is not silent - ' +
        'listen to it, and confirm stage 3 separated the right stem.';
    case 'FILE_CHECK_FAILED':
    case 'FILE_PARSE_FAILED':
      return 'The service rejected the audio format. Report this: redub uploads ' +
        '16-bit PCM mono WAV, which is documented as supported.';
    default:
      return undefined;
  }
}

export async function transcribeFile(
  req: FiletransRequest,
  opts: { timeoutMs?: number } = {},
): Promise<FiletransResult> {
  const taskId = await submit(req);
  log.info('transcription task submitted', { taskId });

  const { output, billedSeconds } = await pollUntilDone(
    taskId,
    req.endpoints.tasks,
    opts.timeoutMs ?? 4 * 3600_000,
  );
  log.progressDone();

  const url = resultUrl(output, taskId);
  const rawDoc = await withRetry('asr result download', () => fetchSignedJson(url), RETRY);

  // Archive before parsing. The URL is valid for 24 hours and the job is already
  // paid for, so losing the response to a schema mismatch would be careless.
  await req.onRawResult?.(rawDoc);

  const parsed = TranscriptionDocSchema.safeParse(rawDoc);
  if (!parsed.success) {
    const issues = parsed.error.issues
      .slice(0, 5)
      .map((i) => `  ${i.path.join('.')}: ${i.message}`)
      .join('\n');
    throw new RedubError(`Transcription result failed validation:\n${issues}`);
  }

  return { doc: parsed.data, taskId, billedSeconds, transcriptionUrl: url };
}

/** A sentence plus its word timings, which stage 4 needs to split long lines. */
export interface ExtractedSentence extends RawSentence {
  words: Array<{ start: number; end: number; text: string; confidence?: number }>;
}

/**
 * Flatten a transcription document to the pipeline's sentence shape, converting
 * milliseconds to seconds.
 *
 * Only channel 0 is read: the upload is mono by construction, because
 * diarization is documented as unsupported for multi-channel audio.
 */
export function docToSentences(doc: TranscriptionDoc): ExtractedSentence[] {
  const track = doc.transcripts.find((t) => t.channel_id === 0) ?? doc.transcripts[0];
  if (!track) return [];

  return track.sentences
    .map((s) => ({
      start: s.begin_time / 1000,
      end: s.end_time / 1000,
      text: s.text.trim(),
      speakerId: s.speaker_id,
      words: (s.words ?? []).map((w) => ({
        start: w.begin_time / 1000,
        end: w.end_time / 1000,
        // Keep the predicted punctuation: it is what makes a split line read as
        // a complete thought, and the translator sees this text.
        text: `${w.text}${w.punctuation}`,
        confidence: typeof w.confidence === 'number' ? w.confidence : undefined,
      })),
    }))
    .filter((s) => s.text.length > 0 && s.end > s.start);
}
