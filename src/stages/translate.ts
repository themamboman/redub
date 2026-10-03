/**
 * Stage 6: translate - source-language lines to spoken English plus delivery notes.
 *
 * Batches of `translate.batchSize` go to the LLM with `contextSize` neighbouring
 * lines so pronouns and names stay consistent. Glossary entries and styleNotes
 * are in the system prompt. Already-English lines are still sent: the model is
 * told to return them unchanged rather than "translate" them into something else.
 *
 * Names must come out in Latin letters. Glossary spellings win; anything new is
 * Cantonese-romanized and appended to config/glossary.suggestions.json.
 */

import { existsSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { configDir, loadConfig } from '../core/config.js';
import { resolveEndpoints } from '../core/endpoints.js';
import { chatJson } from '../core/llm.js';
import { log, RedubError } from '../core/log.js';
import {
  containsCjk,
  glossaryLatinMap,
  mergeFoundNames,
  missingVerbatimNames,
  nameCatalog,
  requiredNamesForLine,
  type FoundName,
  type NameSuggestionFile,
} from '../core/names.js';
import { Project, shouldSkip } from '../core/project.js';
import { SegmentsFileSchema, TranslatedFileSchema, type TranslatedSegment, type Segment } from '../schema/segments.js';
import type { Glossary } from '../schema/config.js';
import { assignmentForSpeaker, SpeakersFileSchema, wordsPerSecondFor, type SpeakersFile } from './voices.js';
import { isGroupKind, isGroupSynth, isPassThrough } from '../core/group.js';
import {
  clusterCallResponseExchanges,
  fillRepeatOfInExchanges,
} from '../core/review-split.js';
import { copyRepeatTranslations } from '../core/translated.js';
import { targetWordCount } from '../core/speaking-rate.js';
import { recordFailure } from '../core/failures.js';
import { z } from 'zod';

const LineOutSchema = z.object({
  id: z.number().int(),
  text_en: z.string().default(''),
  delivery: z.string().default(''),
  nonverbal: z.boolean().optional(),
});

const BatchSchema = z.object({
  lines: z.array(LineOutSchema),
  names: z
    .array(
      z.object({
        source: z.string(),
        latin: z.string(),
        kind: z.string().optional(),
      }),
    )
    .optional(),
});

export async function translateCommand(
  name: string,
  opts: { force?: boolean; missing?: boolean },
): Promise<void> {
  const project = new Project(name);
  await project.readState();
  const { config, models, glossary } = await loadConfig();

  if (opts.force && opts.missing) {
    throw new RedubError('Pass --force or --missing, not both.');
  }
  if (
    !opts.missing &&
    (await shouldSkip(project, 'translate', [project.translatedPath], opts.force ?? false))
  ) {
    log.info('translate already done, skipping', { hint: 'pass --force to redo' });
    return;
  }

  if (!existsSync(project.segmentsPath)) {
    throw new RedubError(`No segments.json.`, `Run: redub transcribe ${name} && redub review ${name}`);
  }

  const segments = fillRepeatOfInExchanges(
    [...SegmentsFileSchema.parse(JSON.parse(await readFile(project.segmentsPath, 'utf8')))].sort(
      (a, b) => a.start - b.start || a.id - b.id,
    ),
  );
  const endpoints = resolveEndpoints(models.endpoints);
  const retry = {
    maxRetries: models.llm.maxRetries + 2,
    baseMs: config.synthesize.backoffBaseMs,
    maxMs: config.synthesize.backoffMaxMs,
  };

  const suggestions = await loadProjectSuggestions(project.name);
  const catalog = nameCatalog(glossary, suggestions);
  const speakers = existsSync(project.speakersPath)
    ? SpeakersFileSchema.parse(JSON.parse(await readFile(project.speakersPath, 'utf8')))
    : undefined;
  const defaultWps = config.translate.wordsPerSecond;
  const system = buildSystemPrompt(glossary, defaultWps, catalog);
  const translated: TranslatedSegment[] = [];
  const foundNames: FoundName[] = [];
  const batchSize = config.translate.batchSize;
  const contextSize = config.translate.contextSize;
  const exchanges = clusterCallResponseExchanges(segments);
  const exchangeIds = new Set(exchanges.flatMap((ex) => ex.map((s) => s.id)));
  const leftover = segments.filter((s) => !exchangeIds.has(s.id));

  const existingById = new Map<number, TranslatedSegment>();
  if (!opts.force && existsSync(project.translatedPath)) {
    try {
      const prev = TranslatedFileSchema.parse(JSON.parse(await readFile(project.translatedPath, 'utf8')));
      for (const line of prev) {
        // --missing keeps deliberately silent lines too; only absent ids are redone.
        if (opts.missing || line.text_en.trim()) existingById.set(line.id, line);
      }
      log.info(
        opts.missing
          ? 'translate --missing: keeping every line already in translated.json'
          : 'translate resume: keeping lines that already have English',
        { kept: existingById.size },
      );
    } catch {
      log.warn('translated.json unreadable; translating from scratch');
    }
  }

  const runOpts = {
    endpoints,
    model: models.llm.model,
    system,
    temperature: models.llm.temperature,
    retry,
    speakers,
    defaultWps,
    catalog,
    glossary,
  };

  async function flush(): Promise<void> {
    const snapshot = [...translated].sort((a, b) => a.start - b.start || a.id - b.id);
    await writeFile(project.translatedPath, `${JSON.stringify(snapshot, null, 2)}\n`, 'utf8');
  }

  for (const ex of exchanges) {
    if (ex.every((s) => existingById.has(s.id) || isPassThrough(s))) {
      translated.push(
        ...ex.map((s) => existingById.get(s.id) ?? passThroughLine(s)),
      );
      continue;
    }
    log.progress(`translating exchange ${ex[0]!.id}–${ex[ex.length - 1]!.id} (${ex.length} children)`);
    try {
      const { lines, names } = await translateExchange(ex, segments, contextSize, runOpts);
      translated.push(...lines);
      foundNames.splice(0, foundNames.length, ...mergeFoundNames(foundNames, names, glossary));
    } catch (err) {
      for (const s of ex) await recordFailure(project, 'translate', s.id, err);
      translated.push(...ex.map((s) => existingById.get(s.id) ?? passThroughLine({ ...s, kind: s.kind ?? 'speech' })));
    }
    await flush();
  }

  for (let i = 0; i < leftover.length; i += batchSize) {
    const slice = leftover.slice(i, i + batchSize);
    const pending = slice.filter((s) => !existingById.has(s.id));
    const kept = slice.filter((s) => existingById.has(s.id));
    translated.push(...kept.map((s) => existingById.get(s.id)!));
    if (pending.length === 0) continue;
    const contextBefore = leftover.slice(Math.max(0, i - contextSize), i);
    log.progress(`translating ${Math.min(i + slice.length, leftover.length)}/${leftover.length} leftover`);
    try {
      const { lines, names } = await translateSlice(pending, contextBefore, undefined, runOpts);
      translated.push(...lines);
      foundNames.splice(0, foundNames.length, ...mergeFoundNames(foundNames, names, glossary));
    } catch (err) {
      for (const s of pending) await recordFailure(project, 'translate', s.id, err);
      translated.push(...pending.map((s) => existingById.get(s.id) ?? passThroughLine(s)));
    }
    await flush();
  }
  const filled = copyRepeatTranslations(translated);
  for (const line of filled) {
    if (line.repeat_of === undefined || line.nonverbal) continue;
    if (!line.text_en.trim()) {
      throw new RedubError(
        `repeat_of=${line.repeat_of} on id ${line.id} has no English from the leader.`,
        'Translate the leader row first, or clear repeat_of.',
      );
    }
  }
  filled.sort((a, b) => a.start - b.start || a.id - b.id);
  log.progressDone();

  const validated = TranslatedFileSchema.parse(filled);
  await writeFile(project.translatedPath, `${JSON.stringify(validated, null, 2)}\n`, 'utf8');
  await writeNameSuggestions(project.name, foundNames, glossary);
  await project.markStage('translate', {
    segments: validated.length,
    names: foundNames.length,
    newNames: foundNames.filter((n) => !n.inGlossary).length,
  });
  log.info('translated', {
    segments: validated.length,
    names: foundNames.length,
    newNames: foundNames.filter((n) => !n.inGlossary).length,
  });
  process.stdout.write(`\nNext: redub voices ${project.name}\n\n`);
}

function placeholderRepeat(seg: Segment): TranslatedSegment {
  return {
    ...seg,
    text_en: '',
    delivery: '',
    nonverbal: false,
    kind: isGroupSynth(seg) ? 'group' : (seg.kind ?? 'speech'),
    flag: seg.flag ?? '',
    mode: isGroupSynth(seg) ? 'group-synth' : (seg.mode ?? ''),
    voices: isGroupSynth(seg) ? (seg.voices ?? '') : '',
  };
}

function passThroughLine(seg: Segment): TranslatedSegment {
  return {
    ...seg,
    text_en: '',
    delivery: '',
    nonverbal: seg.kind === 'nonverbal',
    kind: seg.kind === 'group' ? 'group' : 'nonverbal',
    flag: seg.flag ?? '',
    mode: seg.kind === 'group' ? (seg.mode ?? '') : '',
    voices: seg.kind === 'group' ? (seg.voices ?? '') : '',
  };
}

interface TranslateRunOpts {
  endpoints: { compatibleMode: string };
  model: string;
  system: string;
  temperature: number;
  retry: { maxRetries: number; baseMs: number; maxMs: number };
  speakers: SpeakersFile | undefined;
  defaultWps: number;
  catalog: ReturnType<typeof nameCatalog>;
  glossary: Glossary;
}

async function translateExchange(
  exchange: Segment[],
  all: Segment[],
  contextSize: number,
  opts: TranslateRunOpts,
): Promise<{ lines: TranslatedSegment[]; names: Array<{ source: string; latin: string; kind?: string; id?: number }> }> {
  const first = exchange[0]!;
  const contextBefore = all.filter((s) => s.end <= first.start).slice(-contextSize);
  return translateSlice(exchange, contextBefore, exchange, opts);
}

async function translateSlice(
  slice: Segment[],
  contextBefore: Segment[],
  exchange: Segment[] | undefined,
  opts: TranslateRunOpts,
): Promise<{ lines: TranslatedSegment[]; names: Array<{ source: string; latin: string; kind?: string; id?: number }> }> {
  const already = slice.filter((s) => isPassThrough(s));
  const repeats = slice.filter((s) => !isPassThrough(s) && s.repeat_of !== undefined);
  const batch = slice.filter((s) => !isPassThrough(s) && s.repeat_of === undefined);
  const lines: TranslatedSegment[] = already.map(passThroughLine);
  for (const seg of repeats) lines.push(placeholderRepeat(seg));
  if (batch.length === 0) return { lines, names: [] };

  const userObj: Record<string, unknown> = {
    context_before: contextBefore.map((s) => ({
      id: s.id,
      speaker: s.speaker,
      text: s.text_original,
      kind: s.kind,
    })),
    translate: batch.map((s) => exchangeAwarePayload(s, exchange, opts)),
  };
  if (exchange) {
    userObj.exchange = {
      full_source: exchange.map((s) => s.text_original).join(''),
      children: exchange.map((s) => ({
        id: s.id,
        speaker: s.speaker,
        kind: s.kind,
        text_original: s.text_original,
        repeat_of: s.repeat_of,
        duration_seconds: Math.round((s.end - s.start) * 100) / 100,
      })),
    };
  }

  const parsed = await requestBatch({
    endpoint: opts.endpoints.compatibleMode,
    model: opts.model,
    system: opts.system,
    user: JSON.stringify(userObj),
    temperature: opts.temperature,
    retry: opts.retry,
    label: exchange
      ? `exchange ${exchange[0]!.id}–${exchange[exchange.length - 1]!.id}`
      : `batch starting at id ${batch[0]!.id}`,
  });

  const byId = new Map(parsed.lines.map((l) => [l.id, l]));
  for (const seg of batch) {
    let hit = byId.get(seg.id);
    if (!hit) {
      throw new RedubError(`Translation missing line id ${seg.id}.`);
    }
    let nonverbal = hit.nonverbal === true;
    if (!nonverbal && !hit.text_en.trim()) {
      throw new RedubError(`Translation missing line id ${seg.id}.`);
    }
    if (!nonverbal && containsCjk(hit.text_en)) {
      log.warn('translation contained CJK; retrying the line', { id: seg.id });
      const retried = await requestBatch({
        endpoint: opts.endpoints.compatibleMode,
        model: opts.model,
        system: opts.system,
        user: JSON.stringify({
          retry: true,
          reason: 'text_en contained CJK characters. Render every name in Latin letters.',
          ...(exchange
            ? {
                exchange: userObj.exchange,
                translate: batch.map((s) => exchangeAwarePayload(s, exchange, opts)),
              }
            : { translate: [translatePayload(seg, opts.speakers, opts.defaultWps)] }),
        }),
        temperature: opts.temperature,
        retry: opts.retry,
        label: `CJK retry id ${seg.id}`,
      });
      const again = retried.lines.find((l) => l.id === seg.id);
      if (!again || containsCjk(again.text_en)) {
        throw new RedubError(
          `Line ${seg.id} still contains CJK after retry: ${JSON.stringify(again?.text_en ?? hit.text_en)}`,
          'Add the name to config/glossary.json in Latin letters and rerun translate --force.',
        );
      }
      hit = again;
      nonverbal = again.nonverbal === true;
      if (retried.names) parsed.names = [...(parsed.names ?? []), ...retried.names];
    }
    if (!nonverbal) {
      const required = requiredNamesForLine(seg.text_original, opts.catalog);
      const missing = missingVerbatimNames(hit.text_en, required);
      if (missing.length) {
        log.warn('translation paraphrased a required name; retrying the line', {
          id: seg.id,
          missing: missing.map((n) => `${n.source} → ${n.latin}`),
        });
        const retried = await requestBatch({
          endpoint: opts.endpoints.compatibleMode,
          model: opts.model,
          system: opts.system,
          user: JSON.stringify({
            retry: true,
            reason:
              'text_en must use these names verbatim, with the given Latin spelling, not a translation or paraphrase: ' +
              missing.map((n) => `${n.source} → ${n.latin}`).join('; ') +
              '.',
            required_names: missing.map((n) => ({ source: n.source, latin: n.latin })),
            ...(exchange
              ? {
                  exchange: userObj.exchange,
                  translate: batch.map((s) => exchangeAwarePayload(s, exchange, opts)),
                }
              : { translate: [translatePayload(seg, opts.speakers, opts.defaultWps)] }),
          }),
          temperature: opts.temperature,
          retry: opts.retry,
          label: `name retry id ${seg.id}`,
        });
        const again = retried.lines.find((l) => l.id === seg.id);
        const stillMissing = missingVerbatimNames(again?.text_en ?? '', required);
        if (!again || containsCjk(again.text_en) || stillMissing.length) {
          throw new RedubError(
            `Line ${seg.id} still missing required names after retry: ${stillMissing.map((n) => n.latin).join(', ') || 'CJK'}. Got ${JSON.stringify(again?.text_en ?? hit.text_en)}`,
            'Use the glossary/suggestion Latin forms verbatim in text_en.',
          );
        }
        hit = again;
        nonverbal = again.nonverbal === true;
        if (retried.names) parsed.names = [...(parsed.names ?? []), ...retried.names];
      }
    }
    lines.push({
      ...seg,
      text_en: nonverbal ? '' : hit.text_en.trim(),
      delivery: nonverbal ? '' : hit.delivery.trim(),
      nonverbal,
      kind: nonverbal ? 'nonverbal' : isGroupSynth(seg) ? 'group' : 'speech',
      flag: seg.flag ?? '',
      mode: isGroupSynth(seg) ? 'group-synth' : '',
      voices: isGroupSynth(seg) ? (seg.voices ?? '') : '',
    });
  }

  const incoming: Array<{ source: string; latin: string; kind?: string; id?: number }> = [];
  for (const n of parsed.names ?? []) {
    const ids = batch.filter((s) => s.text_original.includes(n.source)).map((s) => s.id);
    if (ids.length === 0) incoming.push(n);
    else for (const id of ids) incoming.push({ ...n, id });
  }
  const known = glossaryLatinMap(opts.glossary);
  for (const seg of batch) {
    for (const [source, latin] of known) {
      if (seg.text_original.includes(source)) incoming.push({ source, latin, kind: 'character', id: seg.id });
    }
  }
  return { lines, names: incoming };
}

function exchangeAwarePayload(
  s: Segment,
  exchange: Segment[] | undefined,
  opts: TranslateRunOpts,
): Record<string, unknown> {
  const p = translatePayload(s, opts.speakers, opts.defaultWps);
  if (exchange && s.kind === 'speech') {
    p.target_words = Math.max(Number(p.target_words ?? 0), 5);
  }
  return p;
}

function translatePayload(
  s: Segment,
  speakers: SpeakersFile | undefined,
  defaultWps: number,
): Record<string, unknown> {
  const durationSeconds = Math.round((s.end - s.start) * 100) / 100;
  const wps = wordsPerSecondFor(
    speakers ? assignmentForSpeaker(speakers, s.speaker) : undefined,
    defaultWps,
  );
  return {
    id: s.id,
    speaker: s.speaker,
    duration_seconds: durationSeconds,
    target_words: targetWordCount(durationSeconds, wps),
    words_per_second: wps,
    text_original: s.text_original,
    notes: s.notes,
    kind: s.kind,
  };
}

export async function rewriteLineTranslation(
  project: Project,
  line: TranslatedSegment,
  opts: { reason: string; targetWords: number },
): Promise<TranslatedSegment> {
  const { config, models, glossary } = await loadConfig();
  const catalog = nameCatalog(glossary, await loadProjectSuggestions(project.name));
  const speakers = existsSync(project.speakersPath)
    ? SpeakersFileSchema.parse(JSON.parse(await readFile(project.speakersPath, 'utf8')))
    : undefined;
  const defaultWps = config.translate.wordsPerSecond;
  const endpoints = resolveEndpoints(models.endpoints);
  const retry = {
    maxRetries: models.llm.maxRetries + 2,
    baseMs: config.synthesize.backoffBaseMs,
    maxMs: config.synthesize.backoffMaxMs,
  };
  const system = buildSystemPrompt(glossary, defaultWps, catalog);
  const parsed = await requestBatch({
    endpoint: endpoints.compatibleMode,
    model: models.llm.model,
    system,
    user: JSON.stringify({
      retry: true,
      reason: opts.reason,
      max_words: opts.targetWords,
      current_text_en: line.text_en,
      translate: [
        {
          ...translatePayload(line, speakers, defaultWps),
          target_words: opts.targetWords,
        },
      ],
    }),
    temperature: models.llm.temperature,
    retry,
    label: `shorten id ${line.id}`,
  });
  const hit = parsed.lines.find((l) => l.id === line.id);
  if (!hit || !hit.text_en.trim()) {
    throw new RedubError(`Shorten retry missing line ${line.id}.`);
  }
  if (containsCjk(hit.text_en)) {
    throw new RedubError(`Shorten retry for line ${line.id} still contains CJK.`);
  }
  const required = requiredNamesForLine(line.text_original, catalog);
  const missing = missingVerbatimNames(hit.text_en, required);
  if (missing.length) {
    throw new RedubError(
      `Shorten retry for line ${line.id} dropped required names: ${missing.map((n) => n.latin).join(', ')}.`,
    );
  }
  return {
    ...line,
    text_en: hit.text_en.trim(),
    delivery: hit.delivery.trim() || line.delivery,
    nonverbal: false,
    kind: isGroupKind(line) ? 'group' : 'speech',
  };
}

async function requestBatch(opts: {
  endpoint: string;
  model: string;
  system: string;
  user: string;
  temperature: number;
  retry: { maxRetries: number; baseMs: number; maxMs: number };
  label: string;
}): Promise<z.infer<typeof BatchSchema>> {
  const raw = await chatJson({
    endpoint: opts.endpoint,
    model: opts.model,
    system: opts.system,
    user: opts.user,
    temperature: opts.temperature,
    retry: opts.retry,
  });
  const parsed = BatchSchema.safeParse(raw);
  if (!parsed.success) {
    throw new RedubError(`Translation ${opts.label} was not the expected JSON.`);
  }
  return parsed.data;
}

async function writeNameSuggestions(
  project: string,
  names: FoundName[],
  glossary: Glossary,
): Promise<void> {
  const path = join(configDir(), 'glossary.suggestions.json');
  let previous: FoundName[] = [];
  if (existsSync(path)) {
    try {
      const raw = JSON.parse(await readFile(path, 'utf8')) as NameSuggestionFile;
      previous = Array.isArray(raw.names) ? raw.names : [];
    } catch {
      previous = [];
    }
  }
  const merged = mergeFoundNames(
    previous,
    names.flatMap((n) =>
      n.seenIn.length ? n.seenIn.map((id) => ({ ...n, id })) : [{ ...n }],
    ),
    glossary,
  );
  const payload: NameSuggestionFile = {
    generatedAt: new Date().toISOString(),
    project,
    names: merged,
  };
  await writeFile(path, `${JSON.stringify(payload, null, 2)}\n`, 'utf8');
  const unknown = payload.names.filter((n) => !n.inGlossary);
  if (unknown.length) {
    log.info('wrote glossary suggestions for unknown names', {
      path,
      count: unknown.length,
    });
  }
}

async function loadProjectSuggestions(project: string): Promise<FoundName[]> {
  const path = join(configDir(), 'glossary.suggestions.json');
  if (!existsSync(path)) return [];
  try {
    const raw = JSON.parse(await readFile(path, 'utf8')) as NameSuggestionFile;
    if (raw.project && raw.project !== project) return [];
    return Array.isArray(raw.names) ? raw.names : [];
  } catch {
    return [];
  }
}

export function buildSystemPrompt(
  glossary: Glossary,
  wordsPerSecond: number,
  suggestions: FoundName[] = [],
): string {
  const flatten = (entries: Record<string, unknown>): string[] => {
    const out: string[] = [];
    for (const [k, v] of Object.entries(entries)) {
      if (k.startsWith('$')) continue;
      if (typeof v === 'string') out.push(`${k} → ${v}`);
      else if (v && typeof v === 'object' && 'en' in (v as object)) {
        const en = String((v as { en?: string }).en ?? k);
        const zh = (v as { zh?: string }).zh;
        out.push(zh ? `${zh} → ${en}` : `${k} → ${en}`);
      }
    }
    return out;
  };

  const parts = [
    'You translate film dialogue into spoken English for dubbing.',
    'Return ONLY JSON of the form {"lines":[{"id":0,"text_en":"...","delivery":"...","nonverbal":false}],"names":[{"source":"小花","latin":"Siu Fa","kind":"character"}]}.',
    'text_en must be speakable: short clauses, contractions, no added content.',
    `A line of D seconds should be roughly ${wordsPerSecond} English words per second; shorten rather than overflow.`,
    'If a line includes target_words, text_en must be at most that many words so the dubbed take can fit the slot.',
    'When the user sends an "exchange" object, the children are one call-and-response or a split of one original line. Read full_source as a single utterance. Return one lines[] entry per id listed under translate. Leader fragments are parallel clauses of that one English sentence, in source order — keep the same grammatical frame (e.g. "those who …") so concatenating them is readable as one chant, not unrelated captions. Group refrain children that share source text must use identical English; only the first such id is in translate. For exchange leaders, target_words is a fit hint, not a caption cap: prefer a clause that keeps the meaning.',
    'delivery is a brief performance note (pace, emotion, who they are talking to) and MUST mention that the line has to fit duration_seconds. Empty is allowed.',
    'Do not ask for sobbing, lamenting, drawn-out, or slow pacing when duration_seconds is under 2.5. Prefer brisk, clipped, or urgent on short slots.',
    'If text_original is already English, copy it into text_en unchanged and still fill delivery.',
    'If the line is only a non-verbal vocalization (shout, grunt, kiai, scream, laugh, particle such as 啊/呀/哈/嘿) set nonverbal to true and leave text_en empty. Do not invent words for it.',
    'Every proper name in text_en MUST be Latin letters. No CJK characters are allowed in text_en.',
    'Use glossary and suggested names verbatim in text_en. Never invent a different English name (Siu Fa, not Little Fa or Xiao Hua).',
    'Names not in the glossary: romanize from Cantonese, not Mandarin pinyin. Prefer established Hong Kong spellings (Cheung not Zhang, Wong not Wang, Chan not Chen, Siu not Xiao, Fa not Hua). Jyutping-based Latin is the fallback.',
    'Kinship titles may stay English (Aunt, Uncle, Brother) but the personal name part is still Latin.',
    'Exclamations are idioms, not kinship. 我的妈呀 / 我的妈妈 / 妈呀 / 我的天 / 天啊 / 天哪 used as interjections mean "oh my god" or "oh no", never "my mother". 媳妇 in a panic cry is not "my wife" unless someone is clearly addressing a spouse. Only render 妈/妈妈/媳妇 as family when the line is actually talking about or to that person.',
    'Common Cantonese/Mandarin interjections, natural English (not literal): 造孽/造孽呀 → poor thing / what a shame (never "what a sin"); 倒霉/真倒霉 → just my luck; 哎呀 → oh / oops; 糟了/惨了 → oh no; 完了 → we\'re done for; 罪过 → what a shame; 快点 → hurry up; 真是的 → honestly; 得了 → enough; 不行了 → I can\'t go on; 死定了 → we\'re dead.',
    'List every name you used in "names" with the source-language spelling and the Latin form. kind is character, place, or term.',
  ];
  if (suggestions.length) {
    parts.push(
      `Suggested names (use the Latin form verbatim in text_en):\n${suggestions
        .map((n) => `- ${n.source} → ${n.latin}`)
        .join('\n')}`,
    );
  }
  const chars = flatten(glossary.characters as Record<string, unknown>);
  const places = flatten(glossary.places as Record<string, unknown>);
  const terms = [
    ...flatten(glossary.techniques as Record<string, unknown>),
    ...flatten(glossary.terms as Record<string, unknown>),
  ];
  if (chars.length) parts.push(`Characters:\n${chars.map((s) => `- ${s}`).join('\n')}`);
  if (places.length) parts.push(`Places:\n${places.map((s) => `- ${s}`).join('\n')}`);
  if (terms.length) parts.push(`Terms:\n${terms.map((s) => `- ${s}`).join('\n')}`);
  if (glossary.styleNotes.length) {
    parts.push(`Style:\n${glossary.styleNotes.map((s) => `- ${s}`).join('\n')}`);
  }
  return parts.join('\n\n');
}
