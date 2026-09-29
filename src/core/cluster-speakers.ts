/**
 * Merge embedding clusters into a speaker proposal.
 *
 * An Alibaba diarization id is split only when two or more embedding clusters
 * each hold a clear share of that id's embeddable lines. Tiny fragments stay
 * with the majority cluster so one-off errors do not mint extra names.
 */

import type { Segment } from '../schema/segments.js';

export const MIN_SPLIT_LINES = 3;
export const MIN_SPLIT_FRACTION = 0.15;

export interface EmbedAssignment {
  id: number | string;
  cluster: string;
  alibaba: string;
  seconds?: number;
}

export interface ClusterSplit {
  alibaba: string;
  majority: string;
  split: boolean;
  clusters: Array<{ cluster: string; lines: number }>;
}

export function proposeSpeakerFromClusters(
  segments: readonly Segment[],
  assignments: readonly EmbedAssignment[],
  opts: { minSplitLines?: number; minSplitFraction?: number } = {},
): { segments: Segment[]; splits: ClusterSplit[] } {
  const minLines = opts.minSplitLines ?? MIN_SPLIT_LINES;
  const minFrac = opts.minSplitFraction ?? MIN_SPLIT_FRACTION;
  const byId = new Map(assignments.map((a) => [a.id, a]));
  const splits: ClusterSplit[] = [];
  const alibabaIds = [...new Set(segments.map((s) => s.diarized_speaker || s.speaker))];

  const majorityOf = new Map<string, string>();
  const splitOf = new Map<string, Set<string>>();

  for (const alibaba of alibabaIds) {
    const owned = segments.filter((s) => (s.diarized_speaker || s.speaker) === alibaba);
    const counts = new Map<string, number>();
    for (const s of owned) {
      const a = byId.get(s.id);
      if (!a) continue;
      counts.set(a.cluster, (counts.get(a.cluster) ?? 0) + 1);
    }
    const ranked = [...counts.entries()].sort((a, b) => b[1] - a[1]);
    const total = ranked.reduce((n, [, c]) => n + c, 0);
    const majority = ranked[0]?.[0];
    const keep = ranked
      .filter(([, c]) => c >= minLines || (total > 0 && c / total >= minFrac))
      .map(([k]) => k);
    const split = Boolean(majority) && keep.length >= 2;
    splits.push({
      alibaba,
      majority: majority ?? alibaba,
      split,
      clusters: ranked.map(([cluster, lines]) => ({ cluster, lines })),
    });
    if (majority) majorityOf.set(alibaba, majority);
    splitOf.set(alibaba, new Set(split ? keep : majority ? [majority] : []));
  }

  const next = segments.map((s) => {
    const alibaba = s.diarized_speaker || s.speaker;
    const a = byId.get(s.id);
    const allowed = splitOf.get(alibaba);
    const majority = majorityOf.get(alibaba);
    let speaker = majority ?? alibaba;
    if (a && allowed && allowed.has(a.cluster)) speaker = a.cluster;
    return { ...s, speaker, diarized_speaker: s.diarized_speaker ?? alibaba };
  });

  return { segments: next, splits };
}
