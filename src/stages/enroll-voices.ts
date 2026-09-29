/**
 * Build clone samples for every clone-instruct speaker and enroll them.
 * UNDEPLOYED fails the command; no older voice is reused.
 */

import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { log, RedubError } from '../core/log.js';
import { Project } from '../core/project.js';
import { isCloneInstructVoiceId } from '../core/voice-clone.js';
import { cloneSampleCommand } from './clone-sample.js';
import { needsCloneEnrollment, SpeakersFileSchema } from './voices.js';

export function cloneLanguageHint(languageHints: string[] | undefined): string {
  const hints = languageHints ?? [];
  if (hints.some((h) => h === 'en')) return 'en';
  if (hints.some((h) => ['zh', 'yue', 'cmn', 'zh-cn', 'zh-hk'].includes(h.toLowerCase()))) return 'zh';
  return 'zh';
}

export async function enrollVoicesCommand(name: string): Promise<void> {
  const project = new Project(name);
  const state = await project.readState();
  if (!existsSync(project.speakersPath)) {
    throw new RedubError(`No speakers.json.`, `Run: redub plan-voices ${name}`);
  }
  const file = SpeakersFileSchema.parse(JSON.parse(await readFile(project.speakersPath, 'utf8')));
  const pending = file.assignments.filter(needsCloneEnrollment);
  const already = file.assignments.filter(
    (a) => a.mode === 'clone-instruct' && isCloneInstructVoiceId(a.voice),
  );
  if (pending.length === 0) {
    process.stdout.write(
      `\nNo clone speakers waiting to enroll` +
        (already.length ? ` (${already.map((a) => a.speaker).join(', ')} already have voice ids).` : '.') +
        `\n\n`,
    );
    return;
  }

  const language = cloneLanguageHint(state.asr?.languageHints);
  for (const a of pending) {
    const ids = a.cloneSampleIds;
    log.info('enrolling clone-instruct voice', {
      speaker: a.speaker,
      lines: ids?.join(',') ?? 'auto',
      language,
    });
    await cloneSampleCommand(name, {
      speaker: a.speaker,
      ids,
      name: a.speaker.replace(/[^A-Za-z0-9._-]/g, '_'),
      language,
      enroll: true,
    });
  }

  const after = SpeakersFileSchema.parse(JSON.parse(await readFile(project.speakersPath, 'utf8')));
  for (const a of after.assignments.filter((x) => x.mode === 'clone-instruct')) {
    if (!isCloneInstructVoiceId(a.voice)) {
      throw new RedubError(
        `Clone enrollment for ${a.speaker} did not produce a usable voice id (status ${a.voice}).`,
        'Fix the sample or delete the rejected id with redub clone-delete, then retry enroll-voices.',
      );
    }
    process.stdout.write(
      `  ${a.speaker}: ${a.voice}  sample lines ${(a.cloneSampleIds ?? []).join(',') || a.samplePath}\n`,
    );
  }
  process.stdout.write(`\nNext: redub translate ${name}\n\n`);
}
