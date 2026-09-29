/**
 * Turn a translation delivery note into a TTS instruction that can actually
 * fit the film slot. Short slots must not ask for sobbing or drawn-out pace.
 */

const SLOW_PACE = /\b(sob(?:bing)?|drawn[ -]?out|unhurried|linger(?:ing)?|lament(?:ing)?|sorrowful|weep(?:ing)?|languid|dirge|very slow|slowly)\b/gi;

export function ttsInstructionsForLine(delivery: string, slotSeconds: number): string {
  const slot = Math.round(slotSeconds * 100) / 100;
  let note = delivery.trim();
  if (slot < 2.5 && note) {
    const stripped = note.replace(SLOW_PACE, '').replace(/[ ,;]+/g, ' ').replace(/^[,;.\s]+|[,;.\s]+$/g, '');
    if (stripped !== note) {
      note = stripped ? `${stripped}; brisk, no slow pacing` : 'brisk, no slow pacing';
    }
  }
  const fit =
    slot < 2
      ? `Speak this in about ${slot} seconds; keep it brisk, no lingering.`
      : `Fit this line into ${slot} seconds.`;
  return note ? `${note}. ${fit}` : fit;
}
