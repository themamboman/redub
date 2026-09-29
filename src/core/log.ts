/**
 * Structured logging. Everything goes to stderr so stdout stays clean for any
 * command that wants to emit machine-readable output. When a run log is open,
 * info/warn/error/stage lines are also appended as JSONL.
 */

let verbose = false;

export function setVerbose(v: boolean): void {
  verbose = v;
}

export function isVerbose(): boolean {
  return verbose;
}

type Fields = Record<string, unknown> | undefined;

/** Keys whose values are never printed, whatever the log level. */
const REDACT = /key|secret|token|password|authorization/i;

function fmtFields(fields: Fields): string {
  if (!fields) return '';
  const parts: string[] = [];
  for (const [k, v] of Object.entries(fields)) {
    if (v === undefined) continue;
    parts.push(`${k}=${REDACT.test(k) ? '<redacted>' : fmtValue(v)}`);
  }
  return parts.length ? ` ${parts.join(' ')}` : '';
}

function fmtValue(v: unknown): string {
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(3);
  if (typeof v === 'string') return /\s/.test(v) ? JSON.stringify(v) : v;
  if (v instanceof Error) return JSON.stringify(v.message);
  return JSON.stringify(v);
}

function emit(level: string, msg: string, fields: Fields): void {
  process.stderr.write(`${level} ${msg}${fmtFields(fields)}\n`);
  const run = level.includes('warn') ? 'warn' : level.includes('error') ? 'error' : 'info';
  void import('./run-log.js')
    .then((m) => m.appendRunInfo(run, `${msg}${fmtFields(fields)}`))
    .catch(() => undefined);
}

export const log = {
  debug(msg: string, fields?: Fields): void {
    if (verbose) emit('   debug', msg, fields);
  },
  info(msg: string, fields?: Fields): void {
    emit('    info', msg, fields);
  },
  warn(msg: string, fields?: Fields): void {
    emit('    warn', msg, fields);
  },
  error(msg: string, fields?: Fields): void {
    emit('   error', msg, fields);
  },
  /** Stage banner, so a long run is readable when scrolling back. */
  stage(name: string, msg: string): void {
    process.stderr.write(`\n== ${name}: ${msg}\n`);
    void import('./run-log.js')
      .then((m) => m.logStageStart(name, msg))
      .catch(() => undefined);
  },
  /** Single-line progress that overwrites itself when attached to a TTY. */
  progress(msg: string): void {
    if (process.stderr.isTTY && !verbose) {
      process.stderr.write(`\r  ${msg.padEnd(78).slice(0, 78)}`);
    } else {
      process.stderr.write(`  ${msg}\n`);
    }
  },
  progressDone(): void {
    if (process.stderr.isTTY && !verbose) process.stderr.write('\n');
  },
};

/** Thrown for expected failures; the CLI prints these without a stack trace. */
export class RedubError extends Error {
  readonly hint?: string;
  constructor(message: string, hint?: string) {
    super(message);
    this.name = 'RedubError';
    this.hint = hint;
  }
}
