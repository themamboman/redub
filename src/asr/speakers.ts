/**
 * Diarization output is anonymous: the service says "speaker 0" and "speaker 1",
 * not "Wong" and "Chan". Turning those indices into names is a listening task,
 * so this module produces the two things that make it quick:
 *
 *  - `speakers.map.csv`, one row per detected speaker with a blank `name` column
 *  - `review/samples/SPK_n.wav`, a few of that speaker's lines back to back
 *
 * Fill in the names, run `redub import-review`, and every segment inherits the
 * right name. Nothing here calls a paid API.
 */

import { copyFile, mkdir, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { BinaryConfig } from '../core/binaries.js';
import { concatListEntry, ffmpeg, ffprobe } from '../core/ffmpeg.js';
import { toCsv } from '../core/csv.js';
import { log } from '../core/log.js';
import { lineSampleBasename } from '../core/windows.js';
import type { Segment, SpeakerMapRow } from '../schema/segments.js';

/** Marker between consecutive lines in a group audition clip. */
export const SAMPLE_BEEP_SECONDS = 0.3;

/** How many of a speaker's lines to include in their audition clip. */
const SAMPLE_LINES = 3;
/** Silence between sampled lines, so they are audibly separate. */
const SAMPLE_GAP_SECONDS = 0.4;

export function formatTimestamp(seconds: number): string {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = seconds % 60;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${s.toFixed(2).padStart(5, '0')}`;
}

export interface SpeakerSummary extends SpeakerMapRow {
  /** Total speaking time, used to order the rows by importance. */
  totalSeconds: number;
  /** The segments chosen for the audition clip. */
  sampleSegments: Segment[];
}

/**
 * Summarise each speaker, ordered by total speaking time.
 *
 * Most-talkative-first matters: it puts the leads at the top of the CSV, and
 * those are the ones worth naming. A film's diarization usually has a long tail
 * of one-line speakers that can be left as crowd.
 */
export function summariseSpeakers(
  segments: readonly Segment[],
  label: (seg: Segment) => string = (s) => s.diarized_speaker || s.speaker,
): SpeakerSummary[] {
  const byId = new Map<string, Segment[]>();
  for (const seg of segments) {
    const key = label(seg);
    const list = byId.get(key);
    if (list) list.push(seg);
    else byId.set(key, [seg]);
  }

  const summaries: SpeakerSummary[] = [];
  for (const [speakerId, segs] of byId) {
    const ordered = [...segs].sort((a, b) => a.start - b.start);
    const first = ordered[0] as Segment;
    const totalSeconds = ordered.reduce((sum, s) => sum + (s.end - s.start), 0);

    // Sample the longest lines: they carry the most voice to judge, where the
    // first lines of a role are often a single word.
    const sampleSegments = [...ordered]
      .sort((a, b) => b.end - b.start - (a.end - a.start))
      .slice(0, SAMPLE_LINES)
      .sort((a, b) => a.start - b.start);

    summaries.push({
      speaker_id: speakerId,
      line_count: ordered.length,
      first_timestamp: formatTimestamp(first.start),
      sample_text: sampleSegments.map((s) => s.text_original).join(' / ').slice(0, 120),
      name: '',
      totalSeconds: Math.round(totalSeconds * 10) / 10,
      sampleSegments,
    });
  }

  return summaries.sort((a, b) => b.totalSeconds - a.totalSeconds);
}

export async function writeSpeakerMap(
  path: string,
  speakers: readonly SpeakerSummary[],
): Promise<void> {
  const csv = toCsv(
    ['speaker_id', 'line_count', 'speaking_seconds', 'first_timestamp', 'sample_text', 'name'],
    speakers.map((s) => [
      s.speaker_id,
      s.line_count,
      s.totalSeconds,
      s.first_timestamp,
      s.sample_text,
      s.name,
    ]),
  );
  await writeFile(path, csv, 'utf8');
}

/**
 * Cut each speaker's sample lines out of the dialogue stem and join them.
 *
 * Cut from the separated dialogue stem rather than the original mix so the clip
 * is the voice alone, which is what makes two similar speakers distinguishable.
 */
export async function exportSpeakerSamples(
  dialogueWav: string,
  outDir: string,
  speakers: readonly SpeakerSummary[],
  cfg?: BinaryConfig,
): Promise<number> {
  await mkdir(outDir, { recursive: true });
  const tmpDir = join(outDir, '.tmp');
  await mkdir(tmpDir, { recursive: true });

  let written = 0;
  try {
    for (const speaker of speakers) {
      if (speaker.sampleSegments.length === 0) continue;

      const parts: string[] = [];
      for (const [i, seg] of speaker.sampleSegments.entries()) {
        const part = join(tmpDir, `${speaker.speaker_id}-${i}.wav`);
        await ffmpeg(
          [
            '-y',
            // -ss before -i seeks fast; accuracy is re-established by the
            // decoder for WAV, which is uncompressed and so exactly seekable.
            '-ss',
            seg.start.toFixed(3),
            '-i',
            dialogueWav,
            '-t',
            (seg.end - seg.start).toFixed(3),
            '-c:a',
            'pcm_s16le',
            // Pad each excerpt with trailing silence to separate the lines.
            '-af',
            `apad=pad_dur=${SAMPLE_GAP_SECONDS}`,
            part,
          ],
          { cfg },
        );
        parts.push(part);
      }

      const listPath = join(tmpDir, `${speaker.speaker_id}.txt`);
      await writeFile(listPath, `${parts.map(concatListEntry).join('\n')}\n`, 'utf8');

      // The concat demuxer takes paths from a list file, so no Windows path ever
      // has to survive filter-graph escaping.
      await ffmpeg(
        [
          '-y',
          '-f',
          'concat',
          '-safe',
          '0',
          '-i',
          listPath,
          '-c:a',
          'pcm_s16le',
          join(outDir, `${speaker.speaker_id}.wav`),
        ],
        { cfg },
      );
      written++;
      log.progress(`speaker samples ${written}/${speakers.length}`);
    }
    log.progressDone();
  } finally {
    await rm(tmpDir, { recursive: true, force: true });
  }

  return written;
}

export function sampleGroups(segments: readonly Segment[]): Map<string, Segment[]> {
  const groups = new Map<string, Segment[]>();
  const add = (key: string, seg: Segment) => {
    const id = key.trim();
    if (!id) return;
    const list = groups.get(id);
    if (list) list.push(seg);
    else groups.set(id, [seg]);
  };
  for (const seg of segments) {
    add(seg.speaker, seg);
    if (seg.diarized_speaker && seg.diarized_speaker !== seg.speaker) {
      add(seg.diarized_speaker, seg);
    }
  }
  for (const list of groups.values()) list.sort((a, b) => a.start - b.start || Number(a.id) - Number(b.id));
  return groups;
}

export type SampleClip = {
  id: number | string;
  start: number;
  end: number;
};

/**
 * Cut every line in each group to samples/<group>/<id>_<start>.wav and join
 * them with a 300ms beep into samples/<group>.wav.
 */
export async function exportPerLineSamples(
  dialogueWav: string,
  outDir: string,
  groups: ReadonlyMap<string, readonly SampleClip[]>,
  cfg?: BinaryConfig,
): Promise<{ groups: number; lines: number }> {
  await mkdir(outDir, { recursive: true });
  const cacheDir = join(outDir, '.line-cache');
  await mkdir(cacheDir, { recursive: true });
  const unique = new Map<string, SampleClip>();
  for (const segs of groups.values()) {
    for (const s of segs) unique.set(String(s.id), s);
  }

  try {
    let cut = 0;
    for (const seg of unique.values()) {
      const dest = join(cacheDir, `${seg.id}.wav`);
      await ffmpeg(
        [
          '-y',
          '-ss',
          seg.start.toFixed(3),
          '-i',
          dialogueWav,
          '-t',
          Math.max(0.05, seg.end - seg.start).toFixed(3),
          '-c:a',
          'pcm_s16le',
          dest,
        ],
        { cfg },
      );
      cut++;
      if (cut % 10 === 0) log.progress(`cut line samples ${cut}/${unique.size}`);
    }
    log.progressDone();

    const probed = await ffprobe(dialogueWav, cfg);
    const audio = probed.streams.find((s) => s.codec_type === 'audio');
    const sampleRate = audio?.sample_rate || '44100';
    const channels = audio?.channels && audio.channels > 0 ? audio.channels : 2;
    const beepPath = join(cacheDir, 'beep.wav');
    await ffmpeg(
      [
        '-y',
        '-f',
        'lavfi',
        '-i',
        `sine=frequency=1000:duration=${SAMPLE_BEEP_SECONDS}`,
        '-ar',
        String(sampleRate),
        '-ac',
        String(channels),
        '-af',
        'volume=0.3',
        '-c:a',
        'pcm_s16le',
        beepPath,
      ],
      { cfg },
    );

    const names = [...groups.keys()].sort();
    let copied = 0;
    for (const [gi, name] of names.entries()) {
      const segs = groups.get(name) ?? [];
      const groupDir = join(outDir, name);
      await rm(groupDir, { recursive: true, force: true });
      await mkdir(groupDir, { recursive: true });
      const concatParts: string[] = [];
      for (const [i, seg] of segs.entries()) {
        const dest = join(groupDir, lineSampleBasename(seg.id, seg.start));
        await copyFile(join(cacheDir, `${seg.id}.wav`), dest);
        if (i > 0) concatParts.push(beepPath);
        concatParts.push(dest);
        copied++;
      }
      if (concatParts.length === 0) continue;
      const listPath = join(cacheDir, `${name}.txt`);
      await writeFile(listPath, `${concatParts.map(concatListEntry).join('\n')}\n`, 'utf8');
      await ffmpeg(
        [
          '-y',
          '-f',
          'concat',
          '-safe',
          '0',
          '-i',
          listPath,
          '-c:a',
          'pcm_s16le',
          join(outDir, `${name}.wav`),
        ],
        { cfg },
      );
      log.progress(`group samples ${gi + 1}/${names.length}`);
    }
    log.progressDone();
    return { groups: names.length, lines: copied };
  } finally {
    await rm(cacheDir, { recursive: true, force: true });
  }
}
