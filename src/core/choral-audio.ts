/**
 * Audio cues that a dialogue-stem span is choral (several voices at once).
 *
 * Pure DSP on a stereo float buffer: pitch-track spread, simultaneous F0
 * peaks, stereo decorrelation, spectral smearing, and onset blur. ffmpeg only
 * extracts the PCM; scoring stays in TypeScript so the features are testable
 * with synthetic tones.
 */

export const CHORAL_SAMPLE_RATE = 16_000;
export const CHORAL_FRAME = 512;
export const CHORAL_HOP = 160;
export const F0_SPREAD_WINDOW_SECONDS = 0.3;
const MIN_HZ = 80;
const MAX_HZ = 400;

export interface ChoralAudioFeatures {
  /** Median of 300ms voiced-frame F0 stddevs (semitones). Simultaneous voices stay wide; a glide does not. */
  f0SpreadSemitones: number;
  /** Full-span F0 stddev, kept so we can compare against the windowed figure. */
  f0SpreadGlobalSemitones: number;
  /** Fraction of voiced frames with two non-harmonic F0 peaks. */
  multiF0Ratio: number;
  /** 1 − |corr(L,R)|. Unison crowd often wider than a centered solo. */
  stereoDecorrelation: number;
  /** 1 − peakedness of spectral flux. Group onsets smear; solo plosives spike. */
  onsetBlur: number;
  /** Mean spectral flatness of voiced frames (0–1). Chorus fills the spectrum. */
  spectralFlatness: number;
  voicedFrames: number;
  /** Mean voiced F0 in Hz, for unattended male/female preset mapping. */
  meanF0Hz: number;
}

export function emptyChoralFeatures(): ChoralAudioFeatures {
  return {
    f0SpreadSemitones: 0,
    f0SpreadGlobalSemitones: 0,
    multiF0Ratio: 0,
    stereoDecorrelation: 0,
    onsetBlur: 0,
    spectralFlatness: 0,
    voicedFrames: 0,
    meanF0Hz: 0,
  };
}

/** Interleaved stereo f32. Mono is accepted as a single channel (R copies L). */
export function analyzeChoralPcm(
  interleaved: Float32Array,
  channels: number,
  sampleRate = CHORAL_SAMPLE_RATE,
): ChoralAudioFeatures {
  if (interleaved.length < channels * CHORAL_FRAME) return emptyChoralFeatures();
  const n = Math.floor(interleaved.length / Math.max(1, channels));
  const left = new Float32Array(n);
  const right = new Float32Array(n);
  if (channels >= 2) {
    for (let i = 0; i < n; i++) {
      left[i] = interleaved[i * channels]!;
      right[i] = interleaved[i * channels + 1]!;
    }
  } else {
    left.set(interleaved.subarray(0, n));
    right.set(left);
  }
  const mono = new Float32Array(n);
  for (let i = 0; i < n; i++) mono[i] = 0.5 * (left[i]! + right[i]!);

  const f0s: number[] = [];
  const f0Times: number[] = [];
  let multi = 0;
  let voiced = 0;
  let flatSum = 0;
  const flux: number[] = [];
  let prevMag: Float32Array | undefined;

  for (let start = 0; start + CHORAL_FRAME <= n; start += CHORAL_HOP) {
    const frame = mono.subarray(start, start + CHORAL_FRAME);
    const windowed = hann(frame);
    const mag = magSpectrum(windowed);
    if (prevMag) flux.push(spectralFlux(prevMag, mag));
    prevMag = mag;

    const rms = rootMeanSquare(windowed);
    if (rms < 0.01) continue;
    const peaks = f0Peaks(mag, sampleRate);
    const f0 = autocorrelationF0(windowed, sampleRate) ?? peaks[0];
    if (!f0) continue;
    voiced++;
    f0s.push(f0);
    f0Times.push(start / sampleRate);
    if (peaks.length >= 2) multi++;
    flatSum += spectralFlatness(mag);
  }

  const stereoDecorrelation = 1 - Math.abs(pearson(left, right));
  const onsetBlur = fluxBlur(flux);
  const hopSeconds = CHORAL_HOP / sampleRate;
  const spread = slidingMedianSemitoneSpread(f0Times, f0s, F0_SPREAD_WINDOW_SECONDS, hopSeconds);
  return {
    f0SpreadSemitones: round3(spread.windowed),
    f0SpreadGlobalSemitones: round3(spread.global),
    multiF0Ratio: voiced > 0 ? round3(multi / voiced) : 0,
    stereoDecorrelation: round3(clamp01(stereoDecorrelation)),
    onsetBlur: round3(clamp01(onsetBlur)),
    spectralFlatness: voiced > 0 ? round3(flatSum / voiced) : 0,
    voicedFrames: voiced,
    meanF0Hz: voiced > 0 ? round3(f0s.reduce((a, b) => a + b, 0) / voiced) : 0,
  };
}

/** Voiced F0 estimates from a mono buffer, same tracker as choral scoring. */
export function voicedF0sFromMono(mono: Float32Array, sampleRate = CHORAL_SAMPLE_RATE): number[] {
  const f0s: number[] = [];
  for (let start = 0; start + CHORAL_FRAME <= mono.length; start += CHORAL_HOP) {
    const frame = mono.subarray(start, start + CHORAL_FRAME);
    const windowed = hann(frame);
    const rms = rootMeanSquare(windowed);
    if (rms < 0.01) continue;
    const mag = magSpectrum(windowed);
    const f0 = autocorrelationF0(windowed, sampleRate) ?? f0Peaks(mag, sampleRate)[0];
    if (!f0) continue;
    f0s.push(f0);
  }
  return f0s;
}

export function medianHz(values: readonly number[]): number | undefined {
  if (values.length === 0) return undefined;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1]! + sorted[mid]!) / 2 : sorted[mid]!;
}

function hann(frame: Float32Array): Float32Array {
  const out = new Float32Array(frame.length);
  const n = frame.length;
  for (let i = 0; i < n; i++) {
    out[i] = frame[i]! * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)));
  }
  return out;
}

function rootMeanSquare(frame: Float32Array): number {
  let s = 0;
  for (let i = 0; i < frame.length; i++) s += frame[i]! * frame[i]!;
  return Math.sqrt(s / frame.length);
}

function autocorrelationF0(frame: Float32Array, sr: number): number | undefined {
  const minLag = Math.floor(sr / MAX_HZ);
  const maxLag = Math.min(frame.length - 2, Math.floor(sr / MIN_HZ));
  if (maxLag <= minLag) return undefined;
  let bestLag = 0;
  let best = 0;
  let energy = 0;
  for (let i = 0; i < frame.length; i++) energy += frame[i]! * frame[i]!;
  if (energy < 1e-8) return undefined;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let sum = 0;
    for (let i = 0; i < frame.length - lag; i++) sum += frame[i]! * frame[i + lag]!;
    const ncc = sum / energy;
    if (ncc > best) {
      best = ncc;
      bestLag = lag;
    }
  }
  if (best < 0.35 || bestLag <= 0) return undefined;
  return sr / bestLag;
}

/** Distinct F0 candidates in 80–400 Hz that are not octave doubles. */
export function f0Peaks(mag: Float32Array, sr: number): number[] {
  const n = mag.length;
  const binHz = sr / (2 * (n - 1));
  const lo = Math.max(1, Math.floor(MIN_HZ / binHz));
  const hi = Math.min(n - 2, Math.ceil(MAX_HZ / binHz));
  const peakBins: number[] = [];
  let maxMag = 0;
  for (let i = lo; i <= hi; i++) if (mag[i]! > maxMag) maxMag = mag[i]!;
  const thresh = maxMag * 0.25;
  for (let i = lo + 1; i < hi; i++) {
    if (mag[i]! >= mag[i - 1]! && mag[i]! >= mag[i + 1]! && mag[i]! >= thresh) {
      peakBins.push(i);
    }
  }
  const hz = peakBins.map((b) => b * binHz);
  const kept: number[] = [];
  for (const f of hz) {
    if (kept.some((g) => Math.abs(Math.log2(f / g)) < 0.15)) continue;
    kept.push(f);
  }
  return kept.slice(0, 4);
}

function magSpectrum(frame: Float32Array): Float32Array {
  const n = frame.length;
  const half = n / 2;
  const mag = new Float32Array(half + 1);
  const re = new Float32Array(frame);
  const im = new Float32Array(n);
  fftRadix2(re, im);
  for (let i = 0; i <= half; i++) mag[i] = Math.hypot(re[i]!, im[i]!);
  return mag;
}

function fftRadix2(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]!;
      re[i] = re[j]!;
      re[j] = tr;
      const ti = im[i]!;
      im[i] = im[j]!;
      im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < len / 2; j++) {
        const uRe = re[i + j]!;
        const uIm = im[i + j]!;
        const vRe = re[i + j + len / 2]! * wRe - im[i + j + len / 2]! * wIm;
        const vIm = re[i + j + len / 2]! * wIm + im[i + j + len / 2]! * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + len / 2] = uRe - vRe;
        im[i + j + len / 2] = uIm - vIm;
        const nwRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nwRe;
      }
    }
  }
}

function spectralFlux(prev: Float32Array, cur: Float32Array): number {
  let s = 0;
  const n = Math.min(prev.length, cur.length);
  for (let i = 0; i < n; i++) s += Math.max(0, cur[i]! - prev[i]!);
  return s;
}

function spectralFlatness(mag: Float32Array): number {
  let logSum = 0;
  let sum = 0;
  let n = 0;
  for (let i = 1; i < mag.length; i++) {
    const v = Math.max(mag[i]!, 1e-12);
    logSum += Math.log(v);
    sum += v;
    n++;
  }
  if (n === 0 || sum <= 0) return 0;
  const geo = Math.exp(logSum / n);
  const arith = sum / n;
  return clamp01(geo / arith);
}

function fluxBlur(flux: number[]): number {
  if (flux.length < 4) return 0;
  const mean = flux.reduce((a, b) => a + b, 0) / flux.length;
  const max = Math.max(...flux);
  if (max < 1e-8) return 0;
  const sharpness = max / (mean + 1e-8);
  return clamp01(1 - Math.tanh((sharpness - 1) / 8));
}

function pearson(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  if (n < 8) return 1;
  let sa = 0;
  let sb = 0;
  for (let i = 0; i < n; i++) {
    sa += a[i]!;
    sb += b[i]!;
  }
  const ma = sa / n;
  const mb = sb / n;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < n; i++) {
    const xa = a[i]! - ma;
    const xb = b[i]! - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  const den = Math.sqrt(da * db);
  if (den < 1e-12) return 1;
  return clamp(-1, 1, num / den);
}

/** Median stddev of voiced F0 (semitones) inside a sliding window; global is the whole span. */
export function slidingMedianSemitoneSpread(
  times: number[],
  f0s: number[],
  windowSeconds = F0_SPREAD_WINDOW_SECONDS,
  hopSeconds = 0.01,
): { windowed: number; global: number } {
  const global = semitoneSpread(f0s);
  if (f0s.length < 3 || times.length !== f0s.length) return { windowed: global, global };
  const tMin = times[0]!;
  const tMax = times[times.length - 1]!;
  const span = tMax - tMin;
  const window = Math.min(windowSeconds, Math.max(span, 1e-6));
  const hop = Math.max(hopSeconds, window / 8);
  const spreads: number[] = [];
  for (let t0 = tMin; t0 <= tMax - window + 1e-9; t0 += hop) {
    const t1 = t0 + window;
    const slice: number[] = [];
    for (let i = 0; i < times.length; i++) {
      if (times[i]! >= t0 && times[i]! < t1 + 1e-12) slice.push(f0s[i]!);
    }
    if (slice.length >= 3) spreads.push(semitoneSpread(slice));
  }
  if (spreads.length === 0) return { windowed: global, global };
  return { windowed: median(spreads), global };
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1]! + sorted[mid]!) / 2 : sorted[mid]!;
}

function semitoneSpread(f0s: number[]): number {
  if (f0s.length < 3) return 0;
  const log = f0s.map((f) => 12 * Math.log2(f));
  const mean = log.reduce((a, b) => a + b, 0) / log.length;
  const var_ = log.reduce((s, x) => s + (x - mean) ** 2, 0) / log.length;
  return Math.sqrt(var_);
}

function clamp01(n: number): number {
  return clamp(0, 1, n);
}

function clamp(lo: number, hi: number, n: number): number {
  return Math.min(hi, Math.max(lo, n));
}

function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}

export function tone(hz: number, seconds: number, sr = CHORAL_SAMPLE_RATE, amp = 0.3): Float32Array {
  const n = Math.floor(seconds * sr);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = amp * Math.sin((2 * Math.PI * hz * i) / sr);
  return out;
}

export function interleaveStereo(left: Float32Array, right: Float32Array): Float32Array {
  const n = Math.min(left.length, right.length);
  const out = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    out[i * 2] = left[i]!;
    out[i * 2 + 1] = right[i]!;
  }
  return out;
}
