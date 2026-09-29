/** Sliding analysis windows and intra-line speaker-change flags. */

export const EMBED_WINDOW_SECONDS = 1.5;
export const EMBED_HOP_SECONDS = 0.75;
export const EMBED_MIN_WINDOW_SECONDS = 1.0;
export const EMBED_DISTANCE_THRESHOLD = 0.4;
export const F0_WINDOW_SECONDS = 0.5;
export const F0_HOP_SECONDS = 0.25;
export const F0_MIN_VOICED = 3;
export const MALE_F0_MAX_HZ = 150;
export const FEMALE_F0_MIN_HZ = 180;
export const LINE_DIAGNOSE_MIN_SECONDS = 2;

export function lineSampleBasename(id: number | string, start: number): string {
  return `${id}_${start.toFixed(3)}.wav`;
}

export function slidingWindows(
  duration: number,
  size: number,
  hop: number,
  minSize = size,
): Array<{ start: number; end: number }> {
  if (duration < minSize || size <= 0 || hop <= 0) return [];
  const out: Array<{ start: number; end: number }> = [];
  for (let t = 0; t < duration - 1e-9; t += hop) {
    const end = Math.min(duration, t + size);
    if (end - t + 1e-9 < minSize) break;
    out.push({ start: t, end });
    if (end >= duration - 1e-9) break;
  }
  return out;
}

export function f0GenderSplit(windowMediansHz: readonly number[]): boolean {
  const male = windowMediansHz.some((f) => f < MALE_F0_MAX_HZ);
  const female = windowMediansHz.some((f) => f > FEMALE_F0_MIN_HZ);
  return male && female;
}
