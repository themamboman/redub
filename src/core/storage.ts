/**
 * Object storage used only to give the file-transcription API a URL it can
 * fetch. That API accepts a URL and nothing else, so the dialogue stem has to
 * live somewhere reachable for a few hours.
 *
 * Two backends, selected by STORAGE_PROVIDER (default `oss`):
 *
 *  - oss: Alibaba Cloud OSS via ali-oss
 *  - r2:  Cloudflare R2 via the S3 API
 *
 * Uploads are pre-signed rather than public-read. The bucket stays private and
 * the URL carries its own short-lived signature, so nothing is left world
 * readable if a cleanup is missed.
 */

import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { RedubError } from './log.js';
import { OssStorage, ossConfigured, ossMissingVars } from './oss.js';
import { R2Storage, r2Configured, r2MissingVars } from './r2.js';

export type StorageKind = 'oss' | 'r2';

export interface UploadResult {
  url: string;
  objectKey: string;
  bytes: number;
}

export interface StorageProvider {
  readonly kind: StorageKind;
  readonly bucket: string;
  /** Human-readable location, for logs (region or account endpoint). */
  readonly location: string;
  upload(
    localPath: string,
    objectKey: string,
    opts?: { expiresSeconds?: number; contentType?: string },
  ): Promise<UploadResult>;
  remove(objectKey: string): Promise<void>;
  /**
   * The same object without a signature. Used by doctor to confirm the bucket
   * is not world-readable: Alibaba fetches the presigned URL, not this one.
   */
  unsignedObjectUrl(objectKey: string): string;
}

export function storageKind(): StorageKind {
  const raw = (process.env.STORAGE_PROVIDER ?? 'oss').trim().toLowerCase();
  if (raw === 'r2' || raw === 'oss') return raw;
  throw new RedubError(
    `STORAGE_PROVIDER must be "oss" or "r2", not ${JSON.stringify(process.env.STORAGE_PROVIDER)}.`,
  );
}

export function storageConfigured(kind: StorageKind = storageKind()): boolean {
  return kind === 'r2' ? r2Configured() : ossConfigured();
}

export function missingStorageVars(kind: StorageKind = storageKind()): string[] {
  return kind === 'r2' ? r2MissingVars() : ossMissingVars();
}

/** Open the selected backend, or undefined when its credentials are incomplete. */
export function openStorage(kind: StorageKind = storageKind()): StorageProvider | undefined {
  if (kind === 'r2') {
    return r2Configured() ? new R2Storage() : undefined;
  }
  return ossConfigured() ? new OssStorage() : undefined;
}

/**
 * Doctor copy. Never claims a named bucket exists: a placeholder OSS_BUCKET
 * with empty keys is not a bucket, and R2 is independent of that placeholder.
 */
export function describeStorageStatus(models: {
  filetrans: string;
  chunked: string;
}): { name: string; ok: true; detail: string } {
  const kind = storageKind();
  const configured = storageConfigured(kind);
  const other: StorageKind = kind === 'r2' ? 'oss' : 'r2';
  const otherReady = storageConfigured(other);

  if (!configured) {
    const missing = missingStorageVars(kind);
    const hint = otherReady
      ? ` ${other.toUpperCase()} credentials are set; STORAGE_PROVIDER=${other} would use them.`
      : '';
    return {
      name: `diarization (${kind})`,
      ok: true,
      detail:
        `unavailable — ${kind.toUpperCase()} is selected but ${missing.join(', ') || 'credentials'} ` +
        `not set, so filetrans (${models.filetrans}) will not run and no bucket is used. ` +
        `Stage 4 uses ${models.chunked} and labels every speaker UNKNOWN.` +
        hint,
    };
  }

  const bucket =
    kind === 'r2' ? (process.env.R2_BUCKET?.trim() || '(unset)') : (process.env.OSS_BUCKET?.trim() || '(unset)');

  return {
    name: `diarization (${kind})`,
    ok: true,
    detail:
      `${kind.toUpperCase()} credentials present (bucket ${bucket}) — filetrans (${models.filetrans}) is eligible. ` +
      'A live probe follows; doctor does not assume the named bucket exists until that probe runs.',
  };
}

/**
 * Upload a tiny object, fetch it via the presigned URL with no extra credentials,
 * confirm the unsigned URL is rejected, then delete. Proves the selected backend
 * can actually host a file Alibaba could fetch.
 */
export async function probeStorage(
  storage: StorageProvider,
  prefix: string,
): Promise<{ ok: boolean; detail: string; hint?: string }> {
  const key = `${prefix.replace(/^\/+|\/+$/g, '')}/_doctor/probe-${Date.now()}.txt`;
  const dir = await mkdtemp(join(tmpdir(), 'redub-probe-'));
  const local = join(dir, 'probe.txt');
  await writeFile(local, 'redub storage probe\n', 'utf8');

  try {
    const { url } = await storage.upload(local, key, {
      expiresSeconds: 120,
      contentType: 'text/plain',
    });

    const signed = await fetch(url, { method: 'GET' });
    const signedBody = await signed.text();
    if (!signed.ok) {
      return {
        ok: false,
        detail: `presigned GET returned HTTP ${signed.status}`,
        hint: `The signed URL could not be fetched. ${signedBody.slice(0, 160)}`,
      };
    }
    if (!signedBody.includes('redub storage probe')) {
      return {
        ok: false,
        detail: 'presigned GET succeeded but the body was not the uploaded object',
      };
    }

    const unsigned = storage.unsignedObjectUrl(key);
    const naked = await fetch(unsigned, { method: 'GET' });
    if (naked.ok) {
      return {
        ok: false,
        detail: `unsigned GET returned HTTP ${naked.status} — the bucket is world-readable`,
        hint:
          'redub uses presigned URLs and expects the bucket to stay private. ' +
          'Turn off public access; Alibaba fetches the signed URL, not this one.',
      };
    }

    await storage.remove(key);
    return {
      ok: true,
      detail:
        `${storage.kind} probe passed (bucket ${storage.bucket}, ${storage.location}): ` +
        `presigned GET 200, unsigned GET ${naked.status}, object deleted`,
    };
  } catch (err) {
    try {
      await storage.remove(key);
    } catch {
      // Best-effort cleanup; the probe failure is the one to report.
    }
    return {
      ok: false,
      detail: (err as Error).message.slice(0, 240),
      hint: (err as RedubError).hint,
    };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

/** Object key for a project's ASR upload, under the configured prefix. */
export function asrObjectKey(prefix: string, project: string, fileName: string): string {
  const clean = prefix.replace(/^\/+|\/+$/g, '');
  return `${clean}/${project}/${fileName}`;
}
