/**
 * TTS take files are named by segment id. After a reshape, leftover ids from an
 * older transcript would otherwise sit in lines/ and fitted/ and confuse a
 * later mix. Delete those orphans and say so.
 */

import { existsSync } from 'node:fs';
import { readdir, unlink } from 'node:fs/promises';
import { join } from 'node:path';
import { log } from './log.js';

const TAKE_FILE = /^(\d+)\.(wav|json)$/;

export async function removeOrphanTakes(
  dir: string,
  liveIds: ReadonlySet<number>,
  label: string,
): Promise<string[]> {
  if (!existsSync(dir)) return [];
  const names = await readdir(dir);
  const removed: string[] = [];
  for (const name of names) {
    const m = TAKE_FILE.exec(name);
    if (!m) continue;
    const id = Number(m[1]);
    if (liveIds.has(id)) continue;
    const path = join(dir, name);
    await unlink(path);
    removed.push(path);
  }
  if (removed.length) {
    log.info(`removed orphan ${label} takes`, { count: removed.length, dir });
  }
  return removed;
}
