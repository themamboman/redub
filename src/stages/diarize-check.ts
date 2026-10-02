/**
 * Independent speaker check: optional filetrans speaker_count probes plus local
 * ECAPA embeddings. Writes a cluster-keyed speakers.map.csv and audition clips.
 * Does not import-review.
 */

import { existsSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { loadConfig, resolveEmbedPython } from '../core/config.js';
import { getToolchain } from '../core/binaries.js';
import { encodeForAsr } from '../asr/encode.js';
import { docToSentences, transcribeFile } from '../asr/filetrans.js';
import { TranscriptionDocSchema, type TranscriptionDoc } from '../asr/types.js';
import { exportSpeakerSamples, summariseSpeakers, writeSpeakerMap } from '../asr/speakers.js';
import { speakerLabel } from '../core/segments.js';
import { proposeSpeakerFromClusters, type EmbedAssignment } from '../core/cluster-speakers.js';
import { resolveEndpoints } from '../core/endpoints.js';
import { meanVolumeDb } from '../core/ffmpeg.js';
import { log, RedubError } from '../core/log.js';
import { Project } from '../core/project.js';
import { runPython, setupVenvCommand } from '../core/python.js';
import { asrObjectKey, missingStorageVars, openStorage } from '../core/storage.js';
import { parseKind } from '../core/nonverbal.js';
import { SegmentsFileSchema, type Segment } from '../schema/segments.js';
import { reviewCommand } from './review.js';

export interface SpeakerCountSummary {
  speakerCountHint: number;
  speakers: number;
  lines: number;
  perSpeaker: Array<{ speaker: string; lines: number; seconds: number }>;
  billedSeconds?: number;
  path: string;
}

export function summarizeDiarizationDoc(doc: TranscriptionDoc): {
  speakers: number;
  lines: number;
  perSpeaker: Array<{ speaker: string; lines: number; seconds: number }>;
} {
  const sentences = docToSentences(doc);
  const by = new Map<string, { lines: number; seconds: number }>();
  for (const s of sentences) {
    const id = speakerLabel(s.speakerId);
    const cur = by.get(id) ?? { lines: 0, seconds: 0 };
    cur.lines += 1;
    cur.seconds += Math.max(0, s.end - s.start);
    by.set(id, cur);
  }
  const perSpeaker = [...by.entries()]
    .map(([speaker, v]) => ({
      speaker,
      lines: v.lines,
      seconds: Math.round(v.seconds * 10) / 10,
    }))
    .sort((a, b) => b.seconds - a.seconds);
  return { speakers: perSpeaker.length, lines: sentences.length, perSpeaker };
}

export async function probeFiletransSpeakerCounts(
  project: Project,
  counts: number[],
  opts: { force?: boolean } = {},
): Promise<SpeakerCountSummary[]> {
  const { config, models } = await loadConfig();
  const storage = openStorage();
  if (!storage) {
    throw new RedubError(
      `filetrans probes need ${missingStorageVars().join(', ')}.`,
      'Set STORAGE_PROVIDER and the matching credentials.',
    );
  }
  if (!existsSync(project.dialoguePath)) {
    throw new RedubError(`No dialogue stem at ${project.dialoguePath}.`);
  }

  await mkdir(project.asrDir, { recursive: true });
  if (!existsSync(project.asrInputPath)) {
    await encodeForAsr(project.dialoguePath, project.asrInputPath, 'flac', { cfg: config.ffmpeg });
  }

  const endpoints = resolveEndpoints(models.endpoints);
  const state = await project.readState();
  const languageHints = (state.asr?.languageHints ?? ['zh']).map((h) => (h === 'yue' ? 'zh' : h));
  const key = asrObjectKey(config.oss.prefix, project.name, 'input.flac');
  const { url } = await storage.upload(project.asrInputPath, key, {
    expiresSeconds: 6 * 3600,
    contentType: 'audio/flac',
  });

  const out: SpeakerCountSummary[] = [];
  try {
    for (const n of counts) {
      const dest = project.rawSpeakersPath(n);
      if (!opts.force && existsSync(dest)) {
        const raw = JSON.parse(await readFile(dest, 'utf8')) as unknown;
        const parsed = TranscriptionDocSchema.safeParse(raw);
        if (parsed.success) {
          const summary = summarizeDiarizationDoc(parsed.data);
          out.push({ speakerCountHint: n, ...summary, path: dest });
          log.info('reusing filetrans speaker_count probe', { speakerCount: n, speakers: summary.speakers });
          continue;
        }
      }
      log.stage('diarize-check', `filetrans speaker_count=${n}`);
      const result = await transcribeFile({
        audioUrl: url,
        model: models.asr.filetrans.model,
        languageHints,
        diarizationEnabled: true,
        speakerCount: n,
        endpoints: { asrTranscription: endpoints.asrTranscription, tasks: endpoints.tasks },
        onRawResult: async (raw) => {
          await writeFile(dest, `${JSON.stringify(raw, null, 2)}\n`, 'utf8');
        },
      });
      const summary = summarizeDiarizationDoc(result.doc);
      out.push({
        speakerCountHint: n,
        ...summary,
        billedSeconds: result.billedSeconds,
        path: dest,
      });
      log.info('filetrans speaker_count probe', {
        speakerCount: n,
        speakers: summary.speakers,
        lines: summary.lines,
        billedSpeechSeconds: result.billedSeconds,
      });
    }
  } finally {
    if (!config.oss.keepUploads) {
      try {
        await storage.remove(key);
      } catch {
        // probe audio can stay; it is not a secret
      }
    }
  }
  return out;
}

interface EmbedFile {
  model?: string;
  threshold?: number | null;
  silhouette?: number | null;
  clusterCount?: number;
  assignments: EmbedAssignment[];
  skipped?: Array<{ id: number; reason: string }>;
}

async function runEmbeddings(project: Project): Promise<EmbedFile> {
  const { config } = await loadConfig();
  const python = resolveEmbedPython(config);
  if (!python) {
    throw new RedubError(
      'Speaker-embedding venv is missing.',
      `Build it with: ${setupVenvCommand('embed')}`,
    );
  }
  const tc = await getToolchain(config.ffmpeg);
  log.stage('diarize-check', 'ECAPA embeddings + agglomerative clustering');
  await runPython(
    'speaker_embed.py',
    [
      '--dialogue',
      project.dialoguePath,
      '--segments',
      project.segmentsPath,
      '--out',
      project.embeddingsPath,
      '--ffmpeg',
      tc.ffmpeg.path,
    ],
    {
      pythonPath: python,
      onEvent: (ev) => {
        if (ev.event === 'progress') {
          log.progress(`embedding ${ev.done}/${ev.total}`);
        } else if (ev.event === 'info') {
          log.info(String(ev.msg ?? 'embed'), ev);
        }
      },
    },
  );
  log.progressDone();
  return JSON.parse(await readFile(project.embeddingsPath, 'utf8')) as EmbedFile;
}

async function pickCalmSamples(
  segs: Segment[],
  dialoguePath: string,
  cfg: { ffmpegPath: string | null; ffprobePath: string | null },
): Promise<Segment[]> {
  const speech = segs.filter(
    (s) => parseKind(s.kind) === 'speech' && s.end - s.start >= 1 && !s.flag.includes('role=crowd'),
  );
  const scored: Array<{ s: Segment; db: number; dur: number }> = [];
  for (const s of speech) {
    try {
      const db = await meanVolumeDb(dialoguePath, {
        start: s.start,
        duration: s.end - s.start,
        cfg,
      });
      scored.push({ s, db, dur: s.end - s.start });
    } catch {
      scored.push({ s, db: -20, dur: s.end - s.start });
    }
  }
  const calm = scored.filter((x) => x.db <= -8);
  const pool = (calm.length >= 3 ? calm : scored).sort((a, b) => b.dur - a.dur);
  const picked = pool.slice(0, 3).map((x) => x.s);
  if (picked.length > 0) return picked.sort((a, b) => a.start - b.start);
  return segs
    .filter((s) => parseKind(s.kind) === 'speech')
    .sort((a, b) => b.end - b.start - (a.end - a.start))
    .slice(0, 3)
    .sort((a, b) => a.start - b.start);
}

export async function diarizeCheckCommand(
  name: string,
  opts: { speakers?: string; skipFiletrans?: boolean; force?: boolean } = {},
): Promise<void> {
  const project = new Project(name);
  await project.readState();
  if (!existsSync(project.segmentsPath)) {
    throw new RedubError(`No segments.json.`, `Run: redub transcribe ${name}`);
  }
  const { config } = await loadConfig();
  const counts = (opts.speakers ?? '4,6,8')
    .split(',')
    .map((s) => Number(s.trim()))
    .filter((n) => Number.isInteger(n) && n >= 2 && n <= 100);

  const probes = opts.skipFiletrans ? [] : await probeFiletransSpeakerCounts(project, counts, opts);
  const embed = await runEmbeddings(project);
  const segments = SegmentsFileSchema.parse(JSON.parse(await readFile(project.segmentsPath, 'utf8')));
  const { segments: proposed, splits } = proposeSpeakerFromClusters(segments, embed.assignments ?? []);
  await writeFile(project.segmentsPath, `${JSON.stringify(proposed, null, 2)}\n`, 'utf8');

  const summaries = summariseSpeakers(proposed, (s) => s.speaker);
  for (const sum of summaries) {
    const members = proposed.filter((s) => s.speaker === sum.speaker_id);
    sum.sampleSegments = await pickCalmSamples(members, project.dialoguePath, config.ffmpeg);
  }
  await writeSpeakerMap(project.speakerMapPath, summaries);
  await exportSpeakerSamples(project.dialoguePath, project.speakerSamplesDir, summaries, config.ffmpeg);

  const alibaba = summariseSpeakers(segments);
  const cross: Record<string, Record<string, number>> = {};
  for (const a of embed.assignments ?? []) {
    const row = (cross[a.alibaba] ??= {});
    row[a.cluster] = (row[a.cluster] ?? 0) + 1;
  }

  const report = {
    probes,
    embeddings: {
      model: embed.model,
      threshold: embed.threshold,
      silhouette: embed.silhouette,
      clusterCount: embed.clusterCount,
      embedded: embed.assignments?.length ?? 0,
      skipped: embed.skipped?.length ?? 0,
    },
    splits,
    cross,
    proposed: summaries.map((s) => ({
      speaker_id: s.speaker_id,
      lines: s.line_count,
      seconds: s.totalSeconds,
      sample: `${s.speaker_id}.wav`,
    })),
  };
  await writeFile(project.diarizeCheckPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');
  await reviewCommand(name, { force: true });

  const probeLines = probes.flatMap((p) => [
    `speaker_count=${p.speakerCountHint} -> ${p.speakers} speakers, ${p.lines} lines` +
      (p.billedSeconds ? ` billed=${p.billedSeconds}s` : ''),
    ...p.perSpeaker.map((s) => `${s.speaker}: ${s.lines} lines, ${s.seconds}s`),
  ]);
  const clusterLines = summaries.map(
    (s) => `${s.speaker_id}: ${s.line_count} lines, ${s.totalSeconds}s  sample=${project.speakerSamplesDir}\\${s.speaker_id}.wav`,
  );
  const crossLines = Object.entries(cross).map(([alb, clusters]) => {
    const parts = Object.entries(clusters)
      .sort((a, b) => b[1] - a[1])
      .map(([c, n]) => `${c}=${n}`);
    return `${alb} -> ${parts.join(', ')}`;
  });

  process.stdout.write(
    `\nDiarize-check ${project.name}\n` +
      (probeLines.length ? `${probeLines.join('\n')}\n` : '') +
      `embeddings: ${embed.clusterCount} clusters, threshold=${embed.threshold}, silhouette=${embed.silhouette}\n` +
      `Alibaba vs clusters:\n${crossLines.join('\n')}\n` +
      `proposal (speakers.map.csv keyed by cluster):\n${clusterLines.join('\n')}\n` +
      `Name the clusters in ${project.speakerMapPath}, then import-review.\n\n`,
  );
  log.info('alibaba auto diarization for comparison', {
    speakers: alibaba.length,
    counts: alibaba.map((s) => `${s.speaker_id}:${s.line_count}`).join(','),
  });
}
