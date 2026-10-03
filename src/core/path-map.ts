/**
 * Map media paths recorded on another OS (state.json keeps the path given to
 * `redub init`) onto this machine. Never write the mapped path back to state.
 *
 * REDUB_PATH_MAP is a semicolon-separated list of from=to prefixes, e.g.
 *   REDUB_PATH_MAP="J:=/media/david/TWOTB"
 */

import { existsSync } from 'node:fs';

export function parsePathMap(spec: string | undefined): Array<[string, string]> {
  if (!spec?.trim()) return [];
  return spec
    .split(';')
    .map((pair) => pair.trim())
    .filter(Boolean)
    .map((pair) => {
      const eq = pair.indexOf('=');
      return eq > 0 ? ([pair.slice(0, eq).trim(), pair.slice(eq + 1).trim()] as [string, string]) : undefined;
    })
    .filter((p): p is [string, string] => p !== undefined && p[1] !== '');
}

export function mapPath(path: string, map: Array<[string, string]>, sep = '/'): string {
  for (const [from, to] of map) {
    const isWindowsFrom = /^[A-Za-z]:/.test(from) || from.includes('\\');
    const matches = isWindowsFrom
      ? path.toLowerCase().startsWith(from.toLowerCase())
      : path.startsWith(from);
    if (!matches) continue;
    const rest = path.slice(from.length).replace(/[\\/]+/g, sep).replace(new RegExp(`^\\${sep}*`), '');
    return rest ? `${to.replace(/[\\/]+$/, '')}${sep}${rest}` : to;
  }
  return path;
}

/** The path as given when it exists here; otherwise its REDUB_PATH_MAP rewrite. */
export function localMediaPath(path: string): string {
  if (existsSync(path)) return path;
  return mapPath(path, parsePathMap(process.env.REDUB_PATH_MAP), process.platform === 'win32' ? '\\' : '/');
}
