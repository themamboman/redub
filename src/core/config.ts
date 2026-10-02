/**
 * Loads and validates config/config.json, config/models.json and
 * config/glossary.json, and locates the repository root.
 */

import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { z } from 'zod';
import {
  ConfigSchema,
  GlossarySchema,
  ModelsSchema,
  stripComments,
  type Config,
  type Glossary,
  type Models,
} from '../schema/config.js';
import { RedubError } from './log.js';

let repoRootCache: string | undefined;

/**
 * Repository root, found by walking up from this module until package.json
 * appears. Works both from src (tsx) and dist (compiled).
 */
export function repoRoot(): string {
  if (repoRootCache) return repoRootCache;
  let dir = dirname(fileURLToPath(import.meta.url));
  for (let i = 0; i < 8; i++) {
    if (existsSync(join(dir, 'package.json'))) {
      repoRootCache = dir;
      return dir;
    }
    const parent = dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  repoRootCache = process.cwd();
  return repoRootCache;
}

export function configDir(): string {
  return join(repoRoot(), 'config');
}

// Generic over the schema rather than its output type: inferring T from
// z.ZodType<T> picks up the input type, which for schemas using .default()
// differs from the parsed output.
async function loadJson<S extends z.ZodTypeAny>(
  path: string,
  schema: S,
  label: string,
): Promise<z.infer<S>> {
  let raw: string;
  try {
    raw = await readFile(path, 'utf8');
  } catch {
    throw new RedubError(`Could not read ${label} at ${path}.`);
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    throw new RedubError(`${label} is not valid JSON: ${(err as Error).message}`);
  }

  const result = schema.safeParse(stripComments(parsed));
  if (!result.success) {
    const issues = result.error.issues
      .map((i) => `  ${i.path.join('.') || '(root)'}: ${i.message}`)
      .join('\n');
    throw new RedubError(`${label} failed validation:\n${issues}`);
  }
  return result.data;
}

export interface LoadedConfig {
  config: Config;
  models: Models;
  glossary: Glossary;
}

let cache: LoadedConfig | undefined;

export async function loadConfig(): Promise<LoadedConfig> {
  if (cache) return cache;
  const dir = configDir();
  const [config, models, glossary] = await Promise.all([
    loadJson(join(dir, 'config.json'), ConfigSchema, 'config/config.json'),
    loadJson(join(dir, 'models.json'), ModelsSchema, 'config/models.json'),
    loadJson(join(dir, 'glossary.json'), GlossarySchema, 'config/glossary.json'),
  ]);
  const loaded: LoadedConfig = { config, models, glossary };
  cache = loaded;
  return loaded;
}

export function resetConfigCache(): void {
  cache = undefined;
}

/**
 * Directories that may hold the venv for this platform, preferred first.
 *
 * The repo is shared with Windows on an NTFS drive, so off Windows the
 * configured directory (python/.venv) is usually the Windows environment.
 * setup_venv.sh builds the Linux one beside it with a -linux suffix.
 */
export function venvDirCandidates(venvDir: string): string[] {
  const venv = resolve(repoRoot(), venvDir);
  return process.platform === 'win32' ? [venv] : [`${venv}-linux`, venv];
}

/** The interpreter inside a venv directory, if that venv exists. */
export function venvPython(venvDir: string): string | undefined {
  for (const venv of venvDirCandidates(venvDir)) {
    const candidates =
      process.platform === 'win32'
        ? [join(venv, 'Scripts', 'python.exe')]
        : [join(venv, 'bin', 'python3'), join(venv, 'bin', 'python')];
    const found = candidates.find((c) => existsSync(c));
    if (found) return found;
  }
  return undefined;
}

/** Resolve the Python interpreter: env, then config, then the venv, then PATH. */
export function resolvePython(config: Config): string {
  const fromEnv = process.env.PYTHON_PATH?.trim();
  if (fromEnv) return fromEnv;
  if (config.python.pythonPath?.trim()) return config.python.pythonPath.trim();

  const fromVenv = venvPython(config.python.venvDir);
  if (fromVenv) return fromVenv;

  return process.platform === 'win32' ? 'python' : 'python3';
}

/**
 * Resolve the interpreter for the optional local ASR fallback.
 *
 * A separate environment from the separation one, because faster-whisper depends
 * on plain onnxruntime and that cannot coexist with onnxruntime-directml. Returns
 * undefined when it has not been created, so callers can point at
 * `setup_venv.ps1 -Whisper` rather than failing obscurely inside Python.
 */
export function resolveWhisperPython(config: Config): string | undefined {
  const fromEnv = process.env.WHISPER_PYTHON_PATH?.trim();
  if (fromEnv) return fromEnv;
  return venvPython(config.python.whisperVenvDir);
}

/** Interpreter for local speaker embeddings. Isolated CPU-torch environment. */
export function resolveEmbedPython(config: Config): string | undefined {
  const fromEnv = process.env.EMBED_PYTHON_PATH?.trim();
  if (fromEnv) return fromEnv;
  return venvPython(config.python.embedVenvDir);
}

/** Interpreter that can import pyannote.audio. Prefer a dedicated venv. */
export function resolvePyannotePython(config: Config): string | undefined {
  const fromEnv = process.env.PYANNOTE_PYTHON_PATH?.trim();
  if (fromEnv) return fromEnv;
  return venvPython('python/.venv-pyannote') ?? resolveEmbedPython(config);
}
