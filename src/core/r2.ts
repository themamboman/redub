/**
 * Cloudflare R2 backend for the file-transcription upload.
 *
 * R2 speaks the S3 API. The endpoint is account-scoped
 * (`https://<account_id>.r2.cloudflarestorage.com`) and the region is the
 * literal string "auto", which is what Cloudflare documents and what the
 * signer must hash.
 */

import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import {
  DeleteObjectCommand,
  GetObjectCommand,
  HeadBucketCommand,
  ListBucketsCommand,
  PutObjectCommand,
  S3Client,
} from '@aws-sdk/client-s3';
import { getSignedUrl } from '@aws-sdk/s3-request-presigner';
import { log, RedubError } from './log.js';
import { withRetry } from './pool.js';
import type { StorageKind, StorageProvider, UploadResult } from './storage.js';

export interface R2Settings {
  accountId: string;
  accessKeyId: string;
  secretAccessKey: string;
  bucket: string;
}

export function r2Configured(): boolean {
  return r2MissingVars().length === 0;
}

export function r2MissingVars(): string[] {
  return (
    ['R2_ACCOUNT_ID', 'R2_ACCESS_KEY_ID', 'R2_SECRET_ACCESS_KEY', 'R2_BUCKET'] as const
  ).filter((k) => !process.env[k]?.trim());
}

export function r2Settings(): R2Settings | undefined {
  const accountId = process.env.R2_ACCOUNT_ID?.trim();
  const accessKeyId = process.env.R2_ACCESS_KEY_ID?.trim();
  const secretAccessKey = process.env.R2_SECRET_ACCESS_KEY?.trim();
  const bucket = process.env.R2_BUCKET?.trim();
  if (!accountId || !accessKeyId || !secretAccessKey || !bucket) return undefined;
  return { accountId, accessKeyId, secretAccessKey, bucket };
}

export function r2Endpoint(accountId: string): string {
  return `https://${accountId}.r2.cloudflarestorage.com`;
}

export interface R2Inspect {
  configuredBucket: string;
  headOk: boolean;
  headDetail: string;
  listedBuckets: string[] | null;
  listDetail: string;
  configuredBucketVisible: boolean | null;
}

export async function inspectR2(settings: R2Settings = requiredR2()): Promise<R2Inspect> {
  const client = r2Client(settings);
  const configuredBucket = settings.bucket;

  let headOk = false;
  let headDetail = '';
  try {
    await client.send(new HeadBucketCommand({ Bucket: configuredBucket }));
    headOk = true;
    headDetail = `HeadBucket ${configuredBucket}: ok`;
  } catch (err) {
    const wrapped = wrapR2Error(err, `HeadBucket ${configuredBucket}`);
    headDetail = wrapped.message;
  }

  let listedBuckets: string[] | null = null;
  let listDetail = '';
  try {
    const out = await client.send(new ListBucketsCommand({}));
    listedBuckets = (out.Buckets ?? [])
      .map((b) => b.Name)
      .filter((n): n is string => Boolean(n));
    listDetail =
      listedBuckets.length === 0
        ? 'ListBuckets: token sees no buckets'
        : `ListBuckets: ${listedBuckets.join(', ')}`;
  } catch (err) {
    const wrapped = wrapR2Error(err, 'ListBuckets');
    listDetail = wrapped.message;
  }

  const configuredBucketVisible =
    listedBuckets === null ? null : listedBuckets.includes(configuredBucket);

  return {
    configuredBucket,
    headOk,
    headDetail,
    listedBuckets,
    listDetail,
    configuredBucketVisible,
  };
}

function r2Client(settings: R2Settings): S3Client {
  return new S3Client({
    region: 'auto',
    endpoint: r2Endpoint(settings.accountId),
    credentials: {
      accessKeyId: settings.accessKeyId,
      secretAccessKey: settings.secretAccessKey,
    },
    requestChecksumCalculation: 'WHEN_REQUIRED',
    responseChecksumValidation: 'WHEN_REQUIRED',
  });
}

export class R2Storage implements StorageProvider {
  readonly kind: StorageKind = 'r2';
  readonly bucket: string;
  readonly location: string;
  private readonly client: S3Client;
  private readonly settings: R2Settings;

  constructor(settings: R2Settings = requiredR2()) {
    this.settings = settings;
    this.bucket = settings.bucket;
    this.location = r2Endpoint(settings.accountId);
    this.client = r2Client(settings);
  }

  async upload(
    localPath: string,
    objectKey: string,
    opts: { expiresSeconds?: number; contentType?: string } = {},
  ): Promise<UploadResult> {
    const bytes = (await stat(localPath)).size;
    const expiresSeconds = opts.expiresSeconds ?? 24 * 3600;
    log.info('uploading to R2', {
      bucket: this.bucket,
      key: objectKey,
      mb: Math.round((bytes / 1e6) * 10) / 10,
    });

    try {
      await withRetry(
        'r2-upload',
        async () => {
          await this.client.send(
            new PutObjectCommand({
              Bucket: this.bucket,
              Key: objectKey,
              Body: createReadStream(localPath),
              ContentType: opts.contentType,
              ContentLength: bytes,
            }),
          );
        },
        { maxRetries: 4, baseMs: 1000, maxMs: 20_000 },
      );
    } catch (err) {
      throw wrapR2Error(err, `upload to ${this.bucket}/${objectKey}`);
    }

    try {
      const url = await getSignedUrl(
        this.client,
        new GetObjectCommand({ Bucket: this.bucket, Key: objectKey }),
        { expiresIn: expiresSeconds },
      );
      return { url, objectKey, bytes };
    } catch (err) {
      throw wrapR2Error(err, `presign ${this.bucket}/${objectKey}`);
    }
  }

  async remove(objectKey: string): Promise<void> {
    try {
      await this.client.send(
        new DeleteObjectCommand({ Bucket: this.bucket, Key: objectKey }),
      );
      log.info('deleted R2 upload', { key: objectKey });
    } catch (err) {
      log.warn('could not delete the R2 upload, remove it by hand', {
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
    return `${this.location}/${this.bucket}/${encoded}`;
  }
}

function requiredR2(): R2Settings {
  const settings = r2Settings();
  if (!settings) {
    throw new RedubError(
      `R2 credentials are incomplete; missing ${r2MissingVars().join(', ')}.`,
    );
  }
  return settings;
}

function wrapR2Error(err: unknown, what: string): Error {
  const e = err as { name?: string; Code?: string; message?: string; $metadata?: { httpStatusCode?: number } };
  const code = e.Code ?? e.name;
  const hints: Record<string, string> = {
    NoSuchBucket: 'Check R2_BUCKET.',
    AccessDenied: 'Check that the R2 API token has Object Read and Write on this bucket.',
    InvalidAccessKeyId: 'Check R2_ACCESS_KEY_ID.',
    SignatureDoesNotMatch: 'Check R2_SECRET_ACCESS_KEY and R2_ACCOUNT_ID.',
    UnknownError: 'Check R2_ACCOUNT_ID; a wrong account produces a host that does not exist.',
    TimeoutError: 'Transient; uploads retry with backoff. If it persists, check the network path to R2.',
  };
  const status = e.$metadata?.httpStatusCode;
  return new RedubError(
    `${what} failed: ${code ?? ''} ${e.message ?? 'unknown error'}${status ? ` (HTTP ${status})` : ''}`.trim(),
    code ? hints[code] : undefined,
  );
}
