/**
 * How much to time-compress a TTS take so it fits a dialogue slot.
 *
 * Prefer spilling into the gap before the next line, then ffmpeg tempo, then
 * (in the fit stage) a shorter translation. Pure so the policy is testable
 * without ffmpeg.
 */

export type FitMethod = 'fits' | 'spill' | 'tempo' | 'shorten' | 'unfixed';

export interface FitPlan {
  /** ffmpeg tempo (>1 speeds up). 1 means copy. */
  tempo: number;
  /** Seconds the take still runs past the original slot (not including gap). */
  overflowSeconds: number;
  action: 'copy' | 'spill' | 'compress' | 'overflow';
  method: FitMethod;
}

export function planFit(
  ttsSeconds: number,
  slotSeconds: number,
  opts: { tailToleranceSeconds: number; compressMaxRatio: number; gapSeconds?: number },
): FitPlan {
  const slot = Math.max(0.05, slotSeconds);
  const gap = Math.max(0, opts.gapSeconds ?? 0);
  const spillExtra = Math.max(0, gap - 0.05);
  const spillBudget = slot + spillExtra;
  const tightBudget = slot + opts.tailToleranceSeconds;

  if (ttsSeconds <= tightBudget + 0.001) {
    return {
      tempo: 1,
      overflowSeconds: round3(Math.max(0, ttsSeconds - slot)),
      action: 'copy',
      method: 'fits',
    };
  }
  if (ttsSeconds <= spillBudget + 0.001) {
    return {
      tempo: 1,
      overflowSeconds: round3(Math.max(0, ttsSeconds - slot)),
      action: 'spill',
      method: 'spill',
    };
  }

  const needed = ttsSeconds / Math.max(spillBudget, 0.05);
  const tempo = Math.min(needed, opts.compressMaxRatio);
  const after = ttsSeconds / tempo;
  const overflow = Math.max(0, after - spillBudget);
  return {
    tempo: round3(tempo),
    overflowSeconds: round3(overflow),
    action: overflow > 0.02 ? 'overflow' : 'compress',
    method: overflow > 0.02 ? 'unfixed' : 'tempo',
  };
}

export function gapBeforeNext(
  line: { id: number; start: number; end: number },
  others: Array<{ id: number; start: number; end: number }>,
): number {
  let nextStart = Number.POSITIVE_INFINITY;
  for (const s of others) {
    if (s.id === line.id) continue;
    if (s.start >= line.end - 0.05 && s.start < nextStart) nextStart = s.start;
  }
  if (!Number.isFinite(nextStart)) return 0;
  return Math.max(0, nextStart - line.end);
}

function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}
