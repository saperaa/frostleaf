/**
 * Real IEEE-754 float32 <-> bfloat16 conversion and 2,000-weight simulation math.
 * Every weight update runs genuine 32-bit floating-point bit masking in an ArrayBuffer.
 */

export type RoundingMode = 'fp32' | 'bf16_rtn' | 'bf16_sr';

const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);

/** Round float32 to bfloat16 using exact IEEE-754 round-to-nearest-even (RTN). */
export function float32ToBf16RTN(x: number): number {
  f32View[0] = x;
  const bits = u32View[0];
  if ((bits & 0x7f800000) === 0x7f800000) return x; // NaN or Inf
  const lsb = (bits >>> 16) & 1;
  u32View[0] = (bits + 0x7fff + lsb) & 0xffff0000;
  return f32View[0];
}

/** Round float32 to bfloat16 using unbiased stochastic rounding (sign-magnitude safe). */
export function float32ToBf16SR(x: number, rand16: number): number {
  f32View[0] = x;
  const bits = u32View[0];
  if ((bits & 0x7f800000) === 0x7f800000) return x;
  const sign = bits & 0x80000000;
  const absBits = bits & 0x7fffffff;
  const roundedAbs = (absBits + (rand16 & 0xffff)) & 0xffff0000;
  u32View[0] = (sign | roundedAbs) >>> 0;
  return f32View[0];
}

/** Format the top 16 bits (bf16 representation) of a float32 value as "s eeeeeeee mmmmmmm". */
export function formatBf16Bits(x: number): string {
  f32View[0] = x;
  const top16 = (u32View[0] >>> 16).toString(2).padStart(16, '0');
  return `${top16.slice(0, 1)} ${top16.slice(1, 9)} ${top16.slice(9, 16)}`;
}

/** Fast deterministic xorshift32 PRNG for reproducible weight init and SR bits. */
export function makeRng(seed: number): () => number {
  let state = seed >>> 0 || 0x12345678;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return state >>> 0;
  };
}

export const SIM_COLS = 50;
export const SIM_ROWS = 40;
export const SIM_WEIGHTS = SIM_COLS * SIM_ROWS; // 2,000 real float32 weights

export interface SimEngine {
  weights: Float32Array;
  targets: Float32Array;
  lastDelta: Float32Array;
  /** >0: moved cleanly (green heat); <0: consecutive frozen steps (frost depth). */
  cellState: Float32Array;
  stepCount: number;
  updatesLostPct: number;
  updateRatio: number;
  lossHistory: number[];
  rng: () => number;
}

function boxMuller(rng: () => number): number {
  const u1 = Math.max(1e-7, rng() / 0xffffffff);
  const u2 = rng() / 0xffffffff;
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

export function createSimEngine(seed = 42): SimEngine {
  const rng = makeRng(seed);
  const weights = new Float32Array(SIM_WEIGHTS);
  const targets = new Float32Array(SIM_WEIGHTS);
  const lastDelta = new Float32Array(SIM_WEIGHTS);
  const cellState = new Float32Array(SIM_WEIGHTS);

  // Typical pretrained ResNet-50 conv5/conv4 weight scale (~0.015 to ~0.35),
  // shifted slightly from the target optimum to simulate transfer-learning fine-tuning.
  for (let i = 0; i < SIM_WEIGHTS; i++) {
    const w0 = float32ToBf16RTN(boxMuller(rng) * 0.085);
    weights[i] = w0;
    targets[i] = w0 + boxMuller(rng) * 0.018;
    cellState[i] = 0;
  }

  const initialLoss = computeLoss(weights, targets);
  return {
    weights,
    targets,
    lastDelta,
    cellState,
    stepCount: 0,
    updatesLostPct: 0,
    updateRatio: 1,
    lossHistory: [initialLoss],
    rng,
  };
}

export function computeLoss(weights: Float32Array, targets: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < weights.length; i++) {
    const diff = weights[i] - targets[i];
    sum += diff * diff;
  }
  return (sum / weights.length) * 1000; // scaled MSE for clear readability
}

export function stepSimEngine(engine: SimEngine, lr: number, mode: RoundingMode): void {
  const { weights, targets, lastDelta, cellState, rng } = engine;
  let lostCount = 0;
  let intendedAbsSum = 0;
  let appliedAbsSum = 0;

  for (let i = 0; i < weights.length; i++) {
    const w = weights[i];
    const err = w - targets[i];

    // Normalized Adam-like gradient step (~O(1) magnitude with slight mini-batch noise)
    const dir = Math.tanh(err * 95.0);
    const noise = (rng() / 0xffffffff - 0.5) * 0.55;
    const g = dir + noise;
    const intendedDelta = -lr * g;
    const candidate = w + intendedDelta;

    let nextW: number;
    if (mode === 'fp32') {
      nextW = Math.fround(candidate);
    } else if (mode === 'bf16_rtn') {
      nextW = float32ToBf16RTN(candidate);
    } else {
      nextW = float32ToBf16SR(candidate, rng() & 0xffff);
    }

    const appliedDelta = nextW - w;
    lastDelta[i] = intendedDelta;
    intendedAbsSum += Math.abs(intendedDelta);
    appliedAbsSum += Math.abs(appliedDelta);

    if (nextW === w) {
      lostCount += 1;
      cellState[i] = Math.max(-1, Math.min(0, cellState[i]) - 0.28);
    } else {
      weights[i] = nextW;
      cellState[i] = 1.0;
    }
  }

  engine.stepCount += 1;
  engine.updatesLostPct = lostCount / weights.length;
  engine.updateRatio = intendedAbsSum > 0 ? appliedAbsSum / intendedAbsSum : 0;

  const loss = computeLoss(weights, targets);
  engine.lossHistory.push(loss);
  if (engine.lossHistory.length > 90) {
    engine.lossHistory.shift();
  }
}
