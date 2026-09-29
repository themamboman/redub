/**
 * One JSONL log file per invocation, so a 98-minute run can be tailed and
 * `redub status` can summarise the latest attempt.
 */

import { existsSync } from 'node:fs';
import { appendFile, mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { Project } from './project.js';

export interface RunLogEvent {
  t: string;
  event: 'run-start' | 'run-end' | 'stage-start' | 'stage-end' | 'info' | 'warn' | 'error';
  stage?: string;
  msg?: string;
  counts?: Record<string, string | number | boolean>;
  failures?: number;
  etaSeconds?: number;
  elapsedMs?: number;
  rssMb?: number;
  peakRssMb?: number;
}

let active: { project: Project; path: string; startedAt: number; peakRss: number } | undefined;
let rssTimer: ReturnType<typeof setInterval> | undefined;

export function activeRunLogPath(): string | undefined {
  return active?.path;
}

export function rssMb(): number {
  return Math.round((process.memoryUsage().rss / 1e6) * 10) / 10;
}

export async function openRunLog(project: Project, command: string): Promise<string> {
  await mkdir(project.logsDir, { recursive: true });
  const stamp = new Date().toISOString().replace(/[:.]/g, '-');
  const path = join(project.logsDir, `${stamp}-${command}.jsonl`);
  active = { project, path, startedAt: Date.now(), peakRss: rssMb() };
  await appendEvent({ event: 'run-start', msg: command, rssMb: active.peakRss });
  await writeFile(join(project.logsDir, 'latest.path'), `${path}\n`, 'utf8');
  rssTimer = setInterval(() => {
    if (!active) return;
    active.peakRss = Math.max(active.peakRss, rssMb());
  }, 2000);
  rssTimer.unref?.();
  return path;
}

export async function closeRunLog(ok: boolean): Promise<void> {
  if (!active) return;
  if (rssTimer) {
    clearInterval(rssTimer);
    rssTimer = undefined;
  }
  const peakRssMb = Math.max(active.peakRss, rssMb());
  await appendEvent({
    event: 'run-end',
    msg: ok ? 'ok' : 'failed',
    elapsedMs: Date.now() - active.startedAt,
    peakRssMb,
    rssMb: rssMb(),
  });
  active = undefined;
}

export async function logStageStart(stage: string, msg?: string): Promise<void> {
  await appendEvent({ event: 'stage-start', stage, msg, rssMb: rssMb() });
}

export async function logStageEnd(
  stage: string,
  counts: Record<string, string | number | boolean> = {},
  extra: { failures?: number; etaSeconds?: number } = {},
): Promise<void> {
  await appendEvent({
    event: 'stage-end',
    stage,
    counts,
    failures: extra.failures,
    etaSeconds: extra.etaSeconds,
    rssMb: rssMb(),
    peakRssMb: active ? Math.max(active.peakRss, rssMb()) : rssMb(),
  });
}

export async function appendRunInfo(level: 'info' | 'warn' | 'error', msg: string): Promise<void> {
  await appendEvent({ event: level, msg });
}

async function appendEvent(event: Omit<RunLogEvent, 't'>): Promise<void> {
  if (!active) return;
  const line: RunLogEvent = { t: new Date().toISOString(), ...event };
  try {
    await appendFile(active.path, `${JSON.stringify(line)}\n`, 'utf8');
  } catch {
    // Logging must never kill a stage.
  }
}

export async function latestRunLogPath(project: Project): Promise<string | undefined> {
  const pointer = join(project.logsDir, 'latest.path');
  if (existsSync(pointer)) {
    const p = (await readFile(pointer, 'utf8')).trim();
    if (p && existsSync(p)) return p;
  }
  if (!existsSync(project.logsDir)) return undefined;
  const files = (await readdir(project.logsDir))
    .filter((f) => f.endsWith('.jsonl'))
    .sort();
  return files.length ? join(project.logsDir, files[files.length - 1]!) : undefined;
}

export async function readRunLog(path: string): Promise<RunLogEvent[]> {
  const text = await readFile(path, 'utf8');
  const events: RunLogEvent[] = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue;
    try {
      events.push(JSON.parse(line) as RunLogEvent);
    } catch {
      // skip a truncated last line
    }
  }
  return events;
}

export function summariseRunLog(events: RunLogEvent[]): string {
  const lines: string[] = [];
  const start = events.find((e) => e.event === 'run-start');
  const end = [...events].reverse().find((e) => e.event === 'run-end');
  if (start) lines.push(`run ${start.msg ?? ''}  started ${start.t}`);
  for (const e of events) {
    if (e.event === 'stage-start') {
      lines.push(`  ${e.stage} start  ${e.t}${e.msg ? `  ${e.msg}` : ''}`);
    } else if (e.event === 'stage-end') {
      const counts = e.counts
        ? Object.entries(e.counts)
            .map(([k, v]) => `${k}=${v}`)
            .join(' ')
        : '';
      const fail = e.failures ? `  failures=${e.failures}` : '';
      const eta = e.etaSeconds ? `  eta=${Math.round(e.etaSeconds)}s` : '';
      lines.push(`  ${e.stage} end    ${e.t}  ${counts}${fail}${eta}`);
    }
  }
  const fails = events.filter((e) => e.event === 'error' || (e.failures ?? 0) > 0);
  if (fails.length) lines.push(`failures noted: ${fails.length}`);
  if (end) {
    lines.push(
      `run ${end.msg}  elapsed=${((end.elapsedMs ?? 0) / 1000).toFixed(1)}s  peakRss=${end.peakRssMb ?? '?'}MB`,
    );
  }
  return lines.join('\n');
}
