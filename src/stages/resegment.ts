/**
 * Split ASR segments at pyannote change points. Writes asr/resegmented.json
 * and cluster audition clips. Does not touch segments.review.csv or import-review.
 */

import { existsSync } from 'node:fs';
import { mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { exportPerLineSamples } from '../asr/speakers.js';
import { buildSyncAsrBody, parseChunkResponse } from '../asr/chunked.js';
import { encodeForAsr, mimeFor } from '../asr/encode.js';
import { getToolchain } from '../core/binaries.js';
import { loadConfig, resolveEmbedPython, resolvePyannotePython } from '../core/config.js';
import { postJson } from '../core/dashscope.js';
import { resolveEndpoints } from '../core/endpoints.js';
import { log, RedubError } from '../core/log.js';
import { withRetry } from '../core/pool.js';
import { Project } from '../core/project.js';
import { runPython, setupVenvCommand } from '../core/python.js';
import {
  childrenForSegment,
  majorityTurnSpeaker,
  type PyannoteTurn,
  type WordStamp,
} from '../core/resegment.js';
import { SegmentsFileSchema, type Segment } from '../schema/segments.js';

export interface ResegmentedRow {
  id: string;
  parent_id: number;
  start: number;
  end: number;
  text_original: string;
  text_parent: string;
  text_source: 'filetrans-words' | 'qwen-audio-sync';
  pyannote_speaker: string;
  speaker: string;
  ecapa_cluster: string;
  diarized_speaker: string;
  kind: Segment['kind'];
  flag: string;
  notes: string;
  mode: string;
  voices: string;
  split: boolean;
}

interface PyannoteFile {
  model?: string;
  turns: PyannoteTurn[];
}

interface WordsFileEntry {
  id: number;
  words?: WordStamp[];
}

interface EmbedFile {
  model?: string;
  threshold?: number | null;
  silhouette?: number | null;
  clusterCount?: number;
  assignments?: Array<{ id: number | string; cluster: string }>;
  skipped?: Array<{ id: number | string; reason: string }>;
}

async function transcribeChildClip(opts: {
  audioPath: string;
  start: number;
  end: number;
  model: string;
  endpoint: string;
  cfg: { ffmpegPath: string | null; ffprobePath: string | null };
}): Promise<string> {
  const tmp = join(tmpdir(), `redub-reseg-${opts.start.toFixed(3)}`);
  await mkdir(tmp, { recursive: true });
  const encoded = join(tmp, 'slice.opus');
  try {
    await encodeForAsr(opts.audioPath, encoded, 'opus', {
      startSeconds: opts.start,
      durationSeconds: Math.max(0.08, opts.end - opts.start),
      cfg: opts.cfg,
    });
    const b64 = (await readFile(encoded)).toString('base64');
    const body = buildSyncAsrBody({
      model: opts.model,
      dataUri: `data:${mimeFor('opus')};base64,${b64}`,
      codec: 'opus',
      languageHints: ['zh'],
    });
    const raw = await withRetry(
      'reseg-asr',
      () => postJson(opts.endpoint, body, { timeoutMs: 60_000 }),
      { maxRetries: 2, baseMs: 800, maxMs: 8_000 },
    );
    const sentences = parseChunkResponse(raw, { index: 0, start: opts.start, end: opts.end }, {
      minSegmentSeconds: 0.1,
      maxSegmentSeconds: 60,
      mergeGapSeconds: 0.05,
    });
    return sentences.map((s) => s.text).join('').trim();
  } finally {
    await rm(tmp, { recursive: true, force: true });
  }
}

export async function resegmentCommand(
  name: string,
  opts: { skipPyannote?: boolean; force?: boolean } = {},
): Promise<void> {
  const project = new Project(name);
  await project.readState();
  if (!existsSync(project.segmentsPath)) {
    throw new RedubError(`No segments.json.`, `Run: redub transcribe ${name}`);
  }
  const { config, models } = await loadConfig();
  const pyPython = resolvePyannotePython(config);
  const embedPython = resolveEmbedPython(config);
  if (!embedPython) {
    throw new RedubError('Speaker-embedding venv is missing.', `Build it with: ${setupVenvCommand('embed')}`);
  }

  const audioForPyannote = existsSync(project.asrInputPath) ? project.asrInputPath : project.dialoguePath;
  if (!opts.skipPyannote && (!existsSync(project.pyannotePath) || opts.force)) {
    if (!pyPython) {
      throw new RedubError(
        'No Python with pyannote.audio.',
        'Install pyannote.audio into python/.venv-embed or python/.venv-pyannote.',
      );
    }
    log.stage('resegment', 'pyannote diarization');
    const tc = await getToolchain(config.ffmpeg);
    await runPython(
      'pyannote_turns.py',
      ['--audio', audioForPyannote, '--out', project.pyannotePath],
      {
        pythonPath: pyPython,
        onEvent: (ev) => {
          if (ev.event === 'info') log.info(String(ev.msg ?? 'pyannote'), ev);
        },
      },
    );
  }
  if (!existsSync(project.pyannotePath)) {
    throw new RedubError(`No ${project.pyannotePath}.`, 'Run without --skip-pyannote.');
  }

  const py = JSON.parse(await readFile(project.pyannotePath, 'utf8')) as PyannoteFile;
  const turns = py.turns ?? [];
  const segments = SegmentsFileSchema.parse(JSON.parse(await readFile(project.segmentsPath, 'utf8')));
  const wordsFile: WordsFileEntry[] = existsSync(project.wordsPath)
    ? (JSON.parse(await readFile(project.wordsPath, 'utf8')) as WordsFileEntry[])
    : [];
  const wordsById = new Map(wordsFile.map((e) => [e.id, e.words ?? []]));
  const hasWordTimes = wordsFile.some((e) => (e.words ?? []).length > 0);
  const textSource: ResegmentedRow['text_source'] = hasWordTimes ? 'filetrans-words' : 'qwen-audio-sync';

  const endpoints = resolveEndpoints(models.endpoints);
  const rows: ResegmentedRow[] = [];
  let splitCount = 0;

  for (const seg of segments) {
    const words = wordsById.get(seg.id) ?? [];
    const kids = childrenForSegment(seg, turns, words);
    const parentHasWords = words.length > 0;
    const rowSource: ResegmentedRow['text_source'] = parentHasWords ? 'filetrans-words' : 'qwen-audio-sync';
    if (kids.length >= 2 && !parentHasWords) {
      for (const kid of kids) {
        kid.text_original =
          (await transcribeChildClip({
            audioPath: project.dialoguePath,
            start: kid.start,
            end: kid.end,
            model: models.asr.chunked.model,
            endpoint: endpoints.asrSync,
            cfg: config.ffmpeg,
          })) || seg.text_original;
      }
    }
    if (kids.length >= 2) {
      splitCount++;
      for (const kid of kids) {
        rows.push({
          id: kid.id,
          parent_id: seg.id,
          start: kid.start,
          end: kid.end,
          text_original: kid.text_original,
          text_parent: seg.text_original,
          text_source: rowSource,
          pyannote_speaker: kid.pyannote_speaker,
          speaker: kid.pyannote_speaker,
          ecapa_cluster: '',
          diarized_speaker: seg.diarized_speaker || seg.speaker,
          kind: seg.kind,
          flag: seg.flag ?? '',
          notes: seg.notes ?? '',
          mode: seg.mode ?? '',
          voices: seg.voices ?? '',
          split: true,
        });
      }
    } else {
      const py = majorityTurnSpeaker(seg, turns);
      rows.push({
        id: String(seg.id),
        parent_id: seg.id,
        start: seg.start,
        end: seg.end,
        text_original: seg.text_original,
        text_parent: seg.text_original,
        text_source: rowSource,
        pyannote_speaker: py,
        speaker: py || seg.speaker,
        ecapa_cluster: '',
        diarized_speaker: seg.diarized_speaker || seg.speaker,
        kind: seg.kind,
        flag: seg.flag ?? '',
        notes: seg.notes ?? '',
        mode: seg.mode ?? '',
        voices: seg.voices ?? '',
        split: false,
      });
    }
  }

  const tc = await getToolchain(config.ffmpeg);
  log.stage('resegment', 'ECAPA embeddings on whole lines');
  const embedSegs = rows.map((r, i) => ({
    id: i,
    csv_id: r.id,
    start: r.start,
    end: r.end,
    text_original: r.text_original,
    speaker: r.diarized_speaker,
    diarized_speaker: r.diarized_speaker,
    kind: r.kind,
  }));
  const embedSegPath = project.path('asr', 'reseg-segments.json');
  await writeFile(embedSegPath, `${JSON.stringify(embedSegs, null, 2)}\n`, 'utf8');
  await runPython(
    'speaker_embed.py',
    [
      '--dialogue',
      project.dialoguePath,
      '--segments',
      embedSegPath,
      '--out',
      project.resegEmbeddingsPath,
      '--ffmpeg',
      tc.ffmpeg.path,
      '--all-kinds',
    ],
    {
      pythonPath: embedPython,
      onEvent: (ev) => {
        if (ev.event === 'progress') log.progress(`reseg embed ${ev.done}/${ev.total}`);
        else if (ev.event === 'info') log.info(String(ev.msg ?? 'embed'), ev);
      },
    },
  );
  log.progressDone();

  const embed = JSON.parse(await readFile(project.resegEmbeddingsPath, 'utf8')) as EmbedFile;
  const clusterByIndex = new Map((embed.assignments ?? []).map((a) => [a.id, a.cluster]));
  for (const [i, row] of rows.entries()) {
    const cluster = clusterByIndex.get(i);
    row.ecapa_cluster = cluster ?? '';
    row.speaker = row.pyannote_speaker || row.speaker;
  }

  const report = {
    note: 'Voice groups are pyannote labels, not ECAPA clusters and not characters. One studio actor may cover several roles.',
    text_source: textSource,
    pyannote: { model: py.model, turns: turns.length, speakers: [...new Set(turns.map((t) => t.speaker))].sort() },
    splitParents: splitCount,
    rows: rows.length,
    embeddings: {
      model: embed.model,
      threshold: embed.threshold,
      silhouette: embed.silhouette,
      clusterCount: embed.clusterCount,
      embedded: embed.assignments?.length ?? 0,
      skipped: embed.skipped?.length ?? 0,
    },
    segments: rows,
  };
  await writeFile(project.resegmentedPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');

  const ecapaGroups = new Map<string, Array<{ id: string; start: number; end: number }>>();
  const pyGroups = new Map<string, Array<{ id: string; start: number; end: number }>>();
  for (const row of rows) {
    if (row.ecapa_cluster) {
      const list = ecapaGroups.get(row.ecapa_cluster) ?? [];
      list.push({ id: row.id, start: row.start, end: row.end });
      ecapaGroups.set(row.ecapa_cluster, list);
    }
    const pyKey = row.pyannote_speaker || row.speaker;
    const pyList = pyGroups.get(pyKey) ?? [];
    pyList.push({ id: row.id, start: row.start, end: row.end });
    pyGroups.set(pyKey, pyList);
  }
  log.stage('resegment', 'ECAPA cluster sample wavs');
  if (ecapaGroups.size > 0) {
    await exportPerLineSamples(project.dialoguePath, project.resegSamplesDir, ecapaGroups, config.ffmpeg);
  }
  log.stage('resegment', 'pyannote voice-group sample wavs');
  await exportPerLineSamples(project.dialoguePath, project.pyannoteSamplesDir, pyGroups, config.ffmpeg);

  const perCluster = [...pyGroups.entries()]
    .map(([cluster, list]) => ({ cluster, lines: list.length }))
    .sort((a, b) => b.lines - a.lines || a.cluster.localeCompare(b.cluster));

  const focus = [60, 90, 114].map((parent) => {
    const kids = rows.filter((r) => r.parent_id === parent);
    return {
      parent,
      split: kids.some((k) => k.split),
      rows: kids.map((k) => ({
        id: k.id,
        start: k.start,
        end: k.end,
        pyannote_speaker: k.pyannote_speaker,
        speaker: k.speaker,
        ecapa_cluster: k.ecapa_cluster,
        text: k.text_original,
      })),
    };
  });

  process.stdout.write(
    `\nResegment ${project.name} (voice groups, not characters)\n` +
      `text: ${textSource}\n` +
      `pyannote ${py.model ?? ''}  ${turns.length} turns, ${[...new Set(turns.map((t) => t.speaker))].length} speakers\n` +
      `split ${splitCount} ASR segments -> ${rows.length} rows\n` +
      `ECAPA clusters=${embed.clusterCount} silhouette=${embed.silhouette} threshold=${embed.threshold}\n` +
      perCluster.map((c) => `${c.cluster}: ${c.lines} lines`).join('\n') +
      `\npyannote samples: ${project.pyannoteSamplesDir}\\<label>.wav\n` +
      `ECAPA samples: ${project.resegSamplesDir}\\<cluster>.wav\n` +
      `wrote ${project.resegmentedPath}\n` +
      `Did not modify segments.review.csv or import-review.\n\n`,
  );
  log.info('focus segments 60/90/114', { focus });
}

export async function adoptPyannoteVoiceGroups(project: Project): Promise<{
  rows: ResegmentedRow[];
  groups: Map<string, Array<{ id: string; start: number; end: number }>>;
}> {
  if (!existsSync(project.resegmentedPath)) {
    throw new RedubError(`No ${project.resegmentedPath}.`, `Run: redub resegment ${project.name}`);
  }
  const report = JSON.parse(await readFile(project.resegmentedPath, 'utf8')) as {
    note?: string;
    segments: ResegmentedRow[];
    [k: string]: unknown;
  };
  const segments = existsSync(project.segmentsPath)
    ? SegmentsFileSchema.parse(JSON.parse(await readFile(project.segmentsPath, 'utf8')))
    : [];
  const parentById = new Map(segments.map((s) => [s.id, s]));
  const turns: PyannoteTurn[] = existsSync(project.pyannotePath)
    ? ((JSON.parse(await readFile(project.pyannotePath, 'utf8')) as PyannoteFile).turns ?? [])
    : [];
  const rows: ResegmentedRow[] = report.segments.map((row) => {
    const parent = parentById.get(row.parent_id);
    const ecapa =
      row.ecapa_cluster ||
      (/^cluster_\d+$/.test(row.speaker) ? row.speaker : '');
    const py = row.pyannote_speaker || majorityTurnSpeaker(row, turns);
    return {
      ...row,
      pyannote_speaker: py,
      ecapa_cluster: ecapa,
      speaker: py || row.speaker,
      flag: row.flag ?? parent?.flag ?? '',
      notes: row.notes ?? parent?.notes ?? '',
      mode: row.mode ?? parent?.mode ?? '',
      voices: row.voices ?? parent?.voices ?? '',
    };
  });
  report.segments = rows;
  report.note =
    'Voice groups are pyannote labels, not ECAPA clusters and not characters. One studio actor may cover several roles.';
  await writeFile(project.resegmentedPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');

  const groups = new Map<string, Array<{ id: string; start: number; end: number }>>();
  for (const row of rows) {
    const key = row.pyannote_speaker || row.speaker;
    const list = groups.get(key) ?? [];
    list.push({ id: row.id, start: row.start, end: row.end });
    groups.set(key, list);
  }
  return { rows, groups };
}
