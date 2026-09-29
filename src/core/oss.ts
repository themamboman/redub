/**
 * Alibaba Cloud OSS backend for the file-transcription upload.
 */

import { stat } from 'node:fs/promises';
import OSS from 'ali-oss';
import { log, RedubError } from './log.js';
import type { StorageKind, StorageProvider, UploadResult } from './storage.js';

export interface OssSettings {
  accessKeyId: string;
  accessKeySecret: string;
  bucket: string;
  region: string;
}

export function ossConfigured(): boolean {
  return Boolean(
    process.env.OSS_ACCESS_KEY_ID?.trim() &&
      process.env.OSS_ACCESS_KEY_SECRET?.trim() &&
      process.env.OSS_BUCKET?.trim(),
  );
}

export function ossMissingVars(): string[] {
  return (['OSS_ACCESS_KEY_ID', 'OSS_ACCESS_KEY_SECRET', 'OSS_BUCKET'] as const).filter(
    (k) => !process.env[k]?.trim(),
  );
}

export function ossSettings(): OssSettings | undefined {
  const accessKeyId = process.env.OSS_ACCESS_KEY_ID?.trim();
  const accessKeySecret = process.env.OSS_ACCESS_KEY_SECRET?.trim();
  const bucket = process.env.OSS_BUCKET?.trim();
  const region = process.env.OSS_REGION?.trim() || 'oss-ap-southeast-1';
  if (!accessKeyId || !accessKeySecret || !bucket) return undefined;
  return { accessKeyId, accessKeySecret, bucket, region };
}

const MULTIPART_THRESHOLD = 20 * 1024 * 1024;

export class OssStorage implements StorageProvider {
  readonly kind: StorageKind = 'oss';
  readonly bucket: string;
  readonly location: string;
  private readonly client: OSS;
  private readonly settings: OssSettings;

  constructor(settings: OssSettings = requiredOss()) {
    this.settings = settings;
    this.bucket = settings.bucket;
    this.location = settings.region;
    this.client = new OSS({
      accessKeyId: settings.accessKeyId,
      accessKeySecret: settings.accessKeySecret,
      bucket: settings.bucket,
      region: settings.region,
      secure: true,
    });
  }

  async upload(
    localPath: string,
    objectKey: string,
    opts: { expiresSeconds?: number; contentType?: string } = {},
  ): Promise<UploadResult> {
    const bytes = (await stat(localPath)).size;
    const expiresSeconds = opts.expiresSeconds ?? 24 * 3600;
    log.info('uploading to OSS', {
      bucket: this.bucket,
      key: objectKey,
      mb: Math.round((bytes / 1e6) * 10) / 10,
    });

    const headers = opts.contentType ? { 'Content-Type': opts.contentType } : undefined;
    try {
      if (bytes >= MULTIPART_THRESHOLD) {
        await this.client.multipartUpload(objectKey, localPath, {
          headers,
          progress: async (p: number) => {
            log.progress(`uploading ${(p * 100).toFixed(0)}%`);
          },
        });
        log.progressDone();
      } else {
        await this.client.put(objectKey, localPath, { headers });
      }
    } catch (err) {
      throw wrapOssError(err, `upload to ${this.bucket}/${objectKey}`);
    }

    const url = this.client.signatureUrl(objectKey, { expires: expiresSeconds });
    return { url, objectKey, bytes };
  }

  async remove(objectKey: string): Promise<void> {
    try {
      await this.client.delete(objectKey);
      log.info('deleted OSS upload', { key: objectKey });
    } catch (err) {
      log.warn('could not delete the OSS upload, remove it by hand', {
        key: objectKey,
        error: (err as Error).message?.slice(0, 200),
      });
    }
  }

  unsignedObjectUrl(objectKey: string): string {
    const encoded = objectKey
      .split('/')
      .map((p) => encodeURIComponent(p))
      .join('/');
    return `https://${this.bucket}.${this.settings.region}.aliyuncs.com/${encoded}`;
  }
}

function requiredOss(): OssSettings {
  const settings = ossSettings();
  if (!settings) {
    throw new RedubError(
      `OSS credentials are incomplete; missing ${ossMissingVars().join(', ')}.`,
    );
  }
  return settings;
}

function wrapOssError(err: unknown, what: string): Error {
  const e = err as { code?: string; message?: string };
  const hints: Record<string, string> = {
    AccessDenied: 'Check that the key has PutObject rights on this bucket.',
    NoSuchBucket: 'Check OSS_BUCKET and that OSS_REGION matches where it was created.',
    InvalidAccessKeyId: 'Check OSS_ACCESS_KEY_ID.',
    SignatureDoesNotMatch: 'Check OSS_ACCESS_KEY_SECRET.',
    RequestTimeTooSkewed: "Fix this machine's clock; OSS rejects skewed timestamps.",
  };
  return new RedubError(
    `${what} failed: ${e.code ?? ''} ${e.message ?? 'unknown error'}`.trim(),
    e.code ? hints[e.code] : undefined,
  );
}

/** @deprecated Use OssStorage. Kept so existing imports of OssClient still typecheck during the move. */
export class OssClient extends OssStorage {}
