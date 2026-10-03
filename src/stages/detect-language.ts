/**
 * 60-second language probe: qwen3-asr-flash with no language hint, then store
 * Mandarin vs Cantonese on the project so full transcription is pinned.
 */

import { existsSync } from 'node:fs';
import { mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { encodeForAsr, mimeFor } from '../asr/encode.js';
import { buildSyncAsrBody, isQwen3SyncModel } from '../asr/chunked.js';
import { textFromQwen3Sync } from '../asr/types.js';
import { loadConfig } from '../core/config.js';
import { resolveEndpoints } from '../core/endpoints.js';
import { ffmpeg } from '../core/ffmpeg.js';
import { classifySiniticLanguage, languageFromQwen3Sync } from '../core/language-id.js';
import { log, RedubError } from '../core/log.js';
import { localMediaPath } from '../core/path-map.js';
import { withRetry } from '../core/pool.js';
import { Project } from '../core/project.js';
import { postJson } from '../core/dashscope.js';

export const DETECT_SAMPLE_SECONDS = 60;
export const DETECT_MODEL = 'qwen3-asr-flash';

export async function detectLanguageCommand(
  name: string,
  opts: { force?: boolean } = {},
): Promise<void> {
  const project = new Project(name);
  const state = await project.readState();
  if (state.asr?.detectedLanguage && !opts.force) {
    log.info('language already detected, skipping', {
      language: state.asr.detectedLanguage,
      label: state.asr.detectedLanguageLabel,
      hint: 'pass --force to probe again',
    });
    process.stdout.write(
      `\nDetected language: ${state.asr.detectedLanguageLabel ?? state.asr.detectedLanguage}\n\n`,
    );
    return;
  }

  const { config, models } = await loadConfig();
  const source =
    existsSync(project.audioPath)
      ? project.audioPath
      : existsSync(project.dialoguePath)
        ? project.dialoguePath
        : localMediaPath(state.workingVideo);
  if (!source) {
    throw new RedubError('Nothing to sample. Run extract first, or keep the working video on disk.');
  }

  await mkdir(project.asrDir, { recursive: true });
  const wav = join(project.asrDir, 'detect-60s.wav');
  const opus = join(project.asrDir, 'detect-60s.opus');
  const streamIndex = state.source.audio?.streamIndex;
  const mapArg = !existsSync(project.audioPath) && streamIndex !== undefined ? `0:${streamIndex}` : '0:a:0';

  log.stage('detect-language', `60s sample from ${source} (no language hint)`);
  await ffmpeg(
    [
      '-y',
      '-t',
      String(DETECT_SAMPLE_SECONDS),
      '-i',
      source,
      '-map',
      mapArg,
      '-vn',
      '-acodec',
      'pcm_s16le',
      wav,
    ],
    { cfg: config.ffmpeg },
  );
  await encodeForAsr(wav, opus, 'opus', { bitrateKbps: 32, cfg: config.ffmpeg });
  const b64 = (await readFile(opus)).toString('base64');
  const dataUri = `data:${mimeFor('opus')};base64,${b64}`;

  if (!isQwen3SyncModel(DETECT_MODEL)) {
    throw new RedubError(`detect-language requires ${DETECT_MODEL}.`);
  }

  const endpoints = resolveEndpoints(models.endpoints);
  const body = buildSyncAsrBody({
    model: DETECT_MODEL,
    dataUri,
    codec: 'opus',
    languageHints: [],
  });
  const retry = {
    maxRetries: config.synthesize.maxRetries,
    baseMs: config.synthesize.backoffBaseMs,
    maxMs: config.synthesize.backoffMaxMs,
  };
  const raw = await withRetry('asr language-detect', () => postJson(endpoints.asrSync, body), retry);
  await writeFile(join(project.asrDir, 'detect-raw.json'), `${JSON.stringify(raw, null, 2)}\n`, 'utf8');

  const transcript = textFromQwen3Sync(raw) ?? '';
  const asrLang = languageFromQwen3Sync(raw);
  const decision = classifySiniticLanguage(asrLang, transcript);
  const latest = await project.readState();
  await project.writeState({
    ...latest,
    asr: {
      ...latest.asr,
      detectedLanguage: decision.code,
      detectedLanguageLabel: decision.label,
      languageHints: [decision.code],
    },
  });

  await rm(wav, { force: true });
  await rm(opus, { force: true });

  log.info('detected source language', {
    label: decision.label,
    code: decision.code,
    asrLanguage: asrLang ?? 'none',
    source: decision.source,
    sample: transcript.slice(0, 80),
  });
  process.stdout.write(
    `\nDetected language: ${decision.label} (${decision.code})\n` +
      `  ASR annotation: ${asrLang ?? 'none'}  via ${decision.source}\n` +
      `  sample: ${transcript.slice(0, 160)}\n\n`,
  );
}
