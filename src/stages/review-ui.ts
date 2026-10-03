/**
 * Localhost review UI over resegmented.json. Save writes segments.review.csv.
 * Does not run import-review.
 */

import { createReadStream, existsSync, statSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import http from 'node:http';
import { dirname } from 'node:path';
import { exportPerLineSamples } from '../asr/speakers.js';
import { loadConfig } from '../core/config.js';
import { ffmpeg } from '../core/ffmpeg.js';
import { log, RedubError } from '../core/log.js';
import { localMediaPath } from '../core/path-map.js';
import { Project } from '../core/project.js';
import {
  applyPyannoteVoiceGroups,
  MIX_PAD_SECONDS,
  reviewUiRowsToCsv,
  speakerPalette,
  splitRowAtTime,
  type ReviewUiRow,
} from '../core/review-ui-rows.js';
import type { WordStamp } from '../core/resegment.js';
import { adoptPyannoteVoiceGroups, type ResegmentedRow } from './resegment.js';
import { REVIEW_UI_PAGE } from './review-ui-page.js';

interface WordsFileEntry {
  id: number;
  words?: WordStamp[];
}

function toUiRow(row: ResegmentedRow): ReviewUiRow {
  return {
    id: String(row.id),
    parent_id: row.parent_id,
    start: row.start,
    end: row.end,
    text_original: row.text_original,
    text_parent: row.text_parent,
    text_source: row.text_source,
    pyannote_speaker: row.pyannote_speaker,
    speaker: row.speaker,
    ecapa_cluster: row.ecapa_cluster ?? '',
    diarized_speaker: row.diarized_speaker,
    kind: row.kind,
    flag: row.flag ?? '',
    notes: row.notes ?? '',
    mode: row.mode ?? '',
    voices: row.voices ?? '',
    split: Boolean(row.split),
  };
}

async function readJsonBody(req: http.IncomingMessage, limit = 8_000_000): Promise<unknown> {
  const chunks: Buffer[] = [];
  let n = 0;
  for await (const chunk of req) {
    n += (chunk as Buffer).length;
    if (n > limit) throw new RedubError('Request body too large.');
    chunks.push(chunk as Buffer);
  }
  const raw = Buffer.concat(chunks).toString('utf8');
  if (!raw.trim()) return {};
  return JSON.parse(raw) as unknown;
}

function sendJson(res: http.ServerResponse, status: number, body: unknown): void {
  const buf = Buffer.from(`${JSON.stringify(body)}\n`, 'utf8');
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': buf.length,
    'cache-control': 'no-store',
  });
  res.end(buf);
}

function sendText(res: http.ServerResponse, status: number, body: string, type: string): void {
  const buf = Buffer.from(body, 'utf8');
  res.writeHead(status, {
    'content-type': type,
    'content-length': buf.length,
    'cache-control': 'no-store',
  });
  res.end(buf);
}

function serveMedia(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  filePath: string,
  mime: string,
): void {
  if (!existsSync(filePath)) {
    sendText(res, 404, 'not found', 'text/plain');
    return;
  }
  const size = statSync(filePath).size;
  const range = req.headers.range;
  res.setHeader('accept-ranges', 'bytes');
  res.setHeader('content-type', mime);
  res.setHeader('cache-control', 'private, max-age=60');
  if (range) {
    const m = /^bytes=(\d*)-(\d*)$/.exec(range);
    if (!m) {
      res.writeHead(416, { 'content-range': `bytes */${size}` });
      res.end();
      return;
    }
    const start = m[1] ? Number(m[1]) : 0;
    const end = m[2] ? Number(m[2]) : size - 1;
    if (start >= size || end >= size || start > end) {
      res.writeHead(416, { 'content-range': `bytes */${size}` });
      res.end();
      return;
    }
    res.writeHead(206, {
      'content-range': `bytes ${start}-${end}/${size}`,
      'content-length': end - start + 1,
    });
    createReadStream(filePath, { start, end }).pipe(res);
    return;
  }
  res.writeHead(200, { 'content-length': size });
  createReadStream(filePath).pipe(res);
}

async function listenLocal(server: http.Server, port: number): Promise<number> {
  const max = port + 20;
  for (let p = port; p <= max; p++) {
    try {
      await new Promise<void>((resolve, reject) => {
        const onErr = (err: Error) => reject(err);
        server.once('error', onErr);
        server.listen(p, '127.0.0.1', () => {
          server.off('error', onErr);
          resolve();
        });
      });
      return p;
    } catch (err) {
      const code = (err as NodeJS.ErrnoException).code;
      if (code !== 'EADDRINUSE') throw err;
    }
  }
  throw new RedubError(`Could not bind 127.0.0.1 from port ${port}.`);
}

async function ensurePreviewMp4(project: Project, cfg: { ffmpegPath?: string | null }): Promise<string> {
  const out = project.reviewPreviewPath;
  if (existsSync(out)) return out;
  const src = existsSync(project.clipPath)
    ? project.clipPath
    : localMediaPath((await project.readState()).workingVideo);
  if (!existsSync(src)) {
    throw new RedubError(`No video at ${src}.`);
  }
  await mkdir(dirname(out), { recursive: true });
  log.info('remuxing review preview mp4', { src, out });
  try {
    await ffmpeg(
      ['-y', '-i', src, '-c', 'copy', '-movflags', '+faststart', out],
      { cfg },
    );
  } catch {
    log.info('copy remux failed, transcoding preview');
    await ffmpeg(
      ['-y', '-i', src, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-movflags', '+faststart', out],
      { cfg },
    );
  }
  return out;
}

export async function reviewUiCommand(
  name: string,
  opts: { port?: number; skipSamples?: boolean } = {},
): Promise<void> {
  const project = new Project(name);
  await project.readState();
  const { config } = await loadConfig();
  const { rows: adopted, groups } = await adoptPyannoteVoiceGroups(project);
  const rows = applyPyannoteVoiceGroups(adopted.map(toUiRow));

  if (!opts.skipSamples) {
    const have = existsSync(project.pyannoteSamplesDir);
    if (!have) {
      log.stage('review-ui', 'pyannote combined review wavs');
      await exportPerLineSamples(project.dialoguePath, project.pyannoteSamplesDir, groups, config.ffmpeg);
    }
  }

  const preview = await ensurePreviewMp4(project, config.ffmpeg);
  const wordsFile: WordsFileEntry[] = existsSync(project.wordsPath)
    ? (JSON.parse(await readFile(project.wordsPath, 'utf8')) as WordsFileEntry[])
    : [];
  const words: Record<string, WordStamp[]> = {};
  for (const e of wordsFile) words[String(e.id)] = e.words ?? [];

  const dialogue = project.dialoguePath;
  const mix = existsSync(project.audioPath) ? project.audioPath : dialogue;

  const server = http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url ?? '/', 'http://127.0.0.1');
      if (req.method === 'GET' && url.pathname === '/') {
        sendText(res, 200, REVIEW_UI_PAGE, 'text/html; charset=utf-8');
        return;
      }
      if (req.method === 'GET' && url.pathname === '/api/project') {
        sendJson(res, 200, {
          name: project.name,
          padSeconds: MIX_PAD_SECONDS,
          speakers: speakerPalette(rows),
          rows,
          words,
          note: 'Voice groups are pyannote labels, not characters.',
        });
        return;
      }
      if (req.method === 'GET' && url.pathname === '/media/dialogue') {
        serveMedia(req, res, dialogue, 'audio/wav');
        return;
      }
      if (req.method === 'GET' && url.pathname === '/media/mix') {
        serveMedia(req, res, mix, 'audio/wav');
        return;
      }
      if (req.method === 'GET' && url.pathname === '/media/video') {
        serveMedia(req, res, preview, 'video/mp4');
        return;
      }
      if (req.method === 'POST' && url.pathname === '/api/split') {
        const body = (await readJsonBody(req)) as { id?: string; time?: number; rows?: ReviewUiRow[] };
        const current = Array.isArray(body.rows) ? body.rows : rows;
        const wordsByParent = new Map<number, WordStamp[]>();
        for (const [k, v] of Object.entries(words)) wordsByParent.set(Number(k), v);
        try {
          const next = splitRowAtTime(current, String(body.id ?? ''), Number(body.time), wordsByParent);
          sendJson(res, 200, { rows: next });
        } catch (err) {
          sendJson(res, 400, { error: err instanceof Error ? err.message : String(err) });
        }
        return;
      }
      if (req.method === 'POST' && url.pathname === '/api/save') {
        const body = (await readJsonBody(req)) as { rows?: ReviewUiRow[] };
        const current = Array.isArray(body.rows) ? body.rows : rows;
        const csv = reviewUiRowsToCsv(current);
        await writeFile(project.reviewCsvPath, csv, 'utf8');
        log.info('review CSV written from review-ui', { path: project.reviewCsvPath, rows: current.length });
        sendJson(res, 200, { path: project.reviewCsvPath, rows: current.length });
        return;
      }
      sendText(res, 404, 'not found', 'text/plain');
    } catch (err) {
      log.error('review-ui request failed', { err: (err as Error).message });
      if (!res.headersSent) sendJson(res, 500, { error: (err as Error).message });
    }
  });

  const port = await listenLocal(server, opts.port ?? 8765);
  const href = `http://127.0.0.1:${port}/`;
  process.stdout.write(
    `\nReview UI for ${project.name} (localhost only)\n` +
      `${href}\n` +
      `Reads ${project.resegmentedPath}\n` +
      `Save writes ${project.reviewCsvPath} (does not import-review).\n` +
      `Voice groups are pyannote labels, not characters.\n` +
      `Ctrl+C to stop.\n\n`,
  );
  await new Promise<void>((resolve) => {
    const stop = () => {
      server.close(() => resolve());
    };
    process.once('SIGINT', stop);
    process.once('SIGTERM', stop);
  });
}
