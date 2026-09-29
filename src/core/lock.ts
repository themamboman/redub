/**
 * Per-project advisory lock.
 *
 * Two stages running against one project will fight over the same output files.
 * That showed up in practice as an opaque Windows "file is being used by another
 * process" error partway through separation, with both runs having already
 * written partial output. A lock turns that into a clear message up front.
 *
 * Advisory and best-effort: it uses exclusive file creation, records the owning
 * pid, and treats a lock whose process is gone as stale.
 */

import { open, readFile, unlink } from 'node:fs/promises';
import { log, RedubError } from './log.js';

interface LockData {
  pid: number;
  stage: string;
  startedAt: string;
}

function isProcessAlive(pid: number): boolean {
  try {
    // Signal 0 checks for existence without actually signalling.
    process.kill(pid, 0);
    return true;
  } catch (err) {
    // EPERM means it exists but belongs to another user.
    return (err as NodeJS.ErrnoException).code === 'EPERM';
  }
}

export class ProjectLock {
  private readonly path: string;
  private held = false;

  constructor(lockPath: string) {
    this.path = lockPath;
  }

  async acquire(stage: string): Promise<void> {
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        // 'wx' fails if the file already exists, which makes this atomic.
        const handle = await open(this.path, 'wx');
        const data: LockData = {
          pid: process.pid,
          stage,
          startedAt: new Date().toISOString(),
        };
        await handle.writeFile(JSON.stringify(data), 'utf8');
        await handle.close();
        this.held = true;
        return;
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code !== 'EEXIST') throw err;

        const existing = await this.read();
        if (existing && isProcessAlive(existing.pid)) {
          throw new RedubError(
            `Another redub process (pid ${existing.pid}) is already running ` +
              `stage "${existing.stage}" on this project, started ${existing.startedAt}.`,
            'Wait for it to finish, or stop it and delete ' + this.path,
          );
        }

        log.warn('clearing a stale lock', {
          pid: existing?.pid ?? 'unknown',
          stage: existing?.stage ?? 'unknown',
        });
        await unlink(this.path).catch(() => undefined);
        // Loop once more to retake it.
      }
    }
    throw new RedubError(`Could not acquire the project lock at ${this.path}.`);
  }

  private async read(): Promise<LockData | undefined> {
    try {
      return JSON.parse(await readFile(this.path, 'utf8')) as LockData;
    } catch {
      return undefined;
    }
  }

  async release(): Promise<void> {
    if (!this.held) return;
    this.held = false;
    await unlink(this.path).catch(() => undefined);
  }
}

/** Run a stage while holding the project lock, releasing it even on failure. */
export async function withProjectLock<T>(
  lockPath: string,
  stage: string,
  fn: () => Promise<T>,
): Promise<T> {
  const lock = new ProjectLock(lockPath);
  await lock.acquire(stage);

  // Release on abnormal termination too, so Ctrl-C does not leave a stale lock
  // that outlives the process.
  const onExit = (): void => {
    void lock.release();
  };
  process.once('SIGINT', onExit);
  process.once('SIGTERM', onExit);

  try {
    return await fn();
  } finally {
    process.off('SIGINT', onExit);
    process.off('SIGTERM', onExit);
    await lock.release();
  }
}
