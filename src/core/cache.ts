/**
 * Content-addressed cache for paid API results.
 *
 * The key is a hash of everything that affects the output (text, voice,
 * instruction, model, provider), so an unchanged line is never re-billed, and
 * changing any input naturally produces a new key rather than a stale hit.
 */

import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { copyFile, mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { log } from './log.js';

export function hashKey(parts: Record<string, unknown>): string {
  // Sort keys so the hash does not depend on property insertion order.
  const canonical = JSON.stringify(parts, Object.keys(parts).sort());
  return createHash('sha256').update(canonical).digest('hex').slice(0, 32);
}

export class FileCache {
  private readonly dir: string;

  constructor(dir: string) {
    this.dir = dir;
  }

  async init(): Promise<void> {
    await mkdir(this.dir, { recursive: true });
  }

  entryPath(key: string, ext: string): string {
    return join(this.dir, `${key}${ext}`);
  }

  has(key: string, ext: string): boolean {
    return existsSync(this.entryPath(key, ext));
  }

  /** Copy a cached entry to its destination. Returns false on a miss. */
  async restore(key: string, ext: string, dest: string): Promise<boolean> {
    const src = this.entryPath(key, ext);
    if (!existsSync(src)) return false;
    await copyFile(src, dest);
    log.debug('cache hit', { key });
    return true;
  }

  /** Store a produced file under its key. */
  async store(key: string, ext: string, src: string): Promise<void> {
    await this.init();
    await copyFile(src, this.entryPath(key, ext));
    log.debug('cache store', { key });
  }
}
