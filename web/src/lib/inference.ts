import type * as TfModule from '@tensorflow/tfjs';
import type { InferenceResult, PredictionItem } from '../types';
import { parseClassName } from './labels';

export const MODEL_URL = '/model/model.json';
export const MODEL_SIZE_MB = 23;
export const INPUT_SIZE = 160;
export const LOW_CONFIDENCE_THRESHOLD = 0.6;
const PRE_SOFTMAX_LOGIT_NODE =
  'StatefulPartitionedCall/frostleaf_final_s42_1/classifier_1/BiasAdd';

type TfRuntime = typeof TfModule;

interface LoadedEngine {
  tf: TfRuntime;
  model: TfModule.GraphModel;
  backend: string;
}

export interface OcclusionHeatmapResult {
  gridSize: number;
  drops: Float32Array;
  normalized: Float32Array;
  maxDrop: number;
  maxProbDrop: number;
  metric: 'logit' | 'log_prob';
  elapsedMs: number;
  passes: number;
  patchSize: number;
  stride: number;
}

let enginePromise: Promise<LoadedEngine> | null = null;
let loadedEngine: LoadedEngine | null = null;

export interface LoadCallbacks {
  onProgress?: (fraction: number) => void;
  onWarmupStart?: () => void;
}

async function initBackend(tf: TfRuntime): Promise<string> {
  try {
    await tf.setBackend('webgl');
    await tf.ready();
    if (tf.getBackend() === 'webgl') {
      return 'WebGL';
    }
  } catch {
    // Fall back to CPU when WebGL is unavailable.
  }
  await tf.setBackend('cpu');
  await tf.ready();
  return 'CPU';
}

/**
 * Matches src/data.py::preprocess:
 *   image = tf.cast(image, tf.float32)
 *   image = tf.image.resize(image, (160, 160), method="bilinear")
 *   return tf.clip_by_value(image / 255.0, 0.0, 1.0)
 * Squashes the full photo without cropping; ResNet BGR flip & mean
 * subtraction happen inside the exported graph model.
 */
export function preprocessPixelsToTensor(
  tf: TfRuntime,
  source: HTMLImageElement | HTMLCanvasElement | ImageBitmap | ImageData,
  imageSize = INPUT_SIZE,
): TfModule.Tensor4D {
  return tf.tidy(() => {
    const rgb = tf.browser.fromPixels(source, 3);
    const floatRgb = tf.cast(rgb, 'float32');
    const resized = tf.image.resizeBilinear(
      floatRgb,
      [imageSize, imageSize],
      false,
      true,
    );
    const scaled = tf.clipByValue(tf.div(resized, 255), 0, 1);
    return tf.expandDims(scaled, 0) as TfModule.Tensor4D;
  });
}

export async function ensureModelLoaded(
  callbacks: LoadCallbacks = {},
): Promise<LoadedEngine> {
  if (loadedEngine) {
    callbacks.onProgress?.(1);
    return loadedEngine;
  }

  if (!enginePromise) {
    enginePromise = (async () => {
      const tf = await import('@tensorflow/tfjs');
      const backend = await initBackend(tf);
      const model = await tf.loadGraphModel(MODEL_URL, {
        onProgress: (fraction: number) => {
          callbacks.onProgress?.(Math.min(1, Math.max(0, fraction)));
        },
      });

      callbacks.onProgress?.(1);
      callbacks.onWarmupStart?.();

      const warmupOut = tf.tidy(() => {
        const dummy = tf.zeros([1, INPUT_SIZE, INPUT_SIZE, 3], 'float32');
        const output = model.execute({ image: dummy });
        return Array.isArray(output) ? output[0] : output;
      });
      await warmupOut.data();
      warmupOut.dispose();

      loadedEngine = { tf, model, backend };
      return loadedEngine;
    })().catch((err) => {
      enginePromise = null;
      throw err;
    });
  }

  return enginePromise;
}

export async function classifyImageElement(
  source: HTMLImageElement | HTMLCanvasElement | ImageBitmap | ImageData,
  classes: string[],
  topK = 3,
): Promise<InferenceResult> {
  const { tf, model, backend } = await ensureModelLoaded();

  const t0 = performance.now();
  const probsTensor = tf.tidy(() => {
    const input = preprocessPixelsToTensor(tf, source, INPUT_SIZE);
    const rawOut = model.execute({ image: input });
    return Array.isArray(rawOut) ? rawOut[0] : rawOut;
  });

  const data = await probsTensor.data();
  probsTensor.dispose();
  const inferenceMs = Math.round((performance.now() - t0) * 10) / 10;

  const probs = Array.from(data);
  const ranked = probs
    .map((probability, index) => ({ index, probability }))
    .sort((a, b) => b.probability - a.probability || a.index - b.index)
    .slice(0, topK);

  const top: PredictionItem[] = ranked.map(({ index, probability }) => ({
    index,
    label: parseClassName(classes[index] ?? `Class_${index}`),
    probability,
  }));

  return {
    top,
    inferenceMs,
    backend,
    isLowConfidence: (top[0]?.probability ?? 0) < LOW_CONFIDENCE_THRESHOLD,
  };
}

function softmaxProbAt(logits: Float32Array, offset: number, length: number, idx: number): number {
  let maxVal = -Infinity;
  for (let j = 0; j < length; j++) {
    const v = logits[offset + j];
    if (v > maxVal) maxVal = v;
  }
  let sumExp = 0;
  for (let j = 0; j < length; j++) {
    sumExp += Math.exp(logits[offset + j] - maxVal);
  }
  return Math.exp(logits[offset + idx] - maxVal) / sumExp;
}

/**
 * Computes browser-side occlusion sensitivity: slides a 32x32 neutral grey (0.5)
 * patch over the preprocessed 160x160 image at stride 16 (9x9 = 81 forward passes)
 * in 3 identical batched WebGL passes of 27. Measures the drop in the top class's
 * pre-softmax logit (falling back to log-probability if the logit node is unavailable),
 * then normalizes the 9x9 sensitivity map to its own max.
 */
export async function computeOcclusionHeatmap(
  source: HTMLImageElement | HTMLCanvasElement | ImageBitmap | ImageData,
  targetClassIndex: number,
  baseProb: number,
  onProgress?: (fraction: number) => void,
): Promise<OcclusionHeatmapResult> {
  const { tf, model } = await ensureModelLoaded();
  const t0 = performance.now();

  const patchSize = 32;
  const stride = 16;
  const gridSize = Math.floor((INPUT_SIZE - patchSize) / stride) + 1; // 9
  const totalPasses = gridSize * gridSize; // 81
  const numClasses = 38;
  const pixelsPerImage = INPUT_SIZE * INPUT_SIZE * 3;

  const baseTensor = preprocessPixelsToTensor(tf, source, INPUT_SIZE);
  const baseData = (await baseTensor.data()) as Float32Array;

  // Prefer the pre-softmax logit node so saturated confident predictions (~100%)
  // still yield strong, well-resolved spatial sensitivity maps.
  let metric: 'logit' | 'log_prob' = 'logit';
  let baseScore = 0;
  let resolvedBaseProb = baseProb;

  try {
    const baseLogitTensor = tf.tidy(() => {
      const raw = model.execute({ image: baseTensor }, PRE_SOFTMAX_LOGIT_NODE);
      return Array.isArray(raw) ? raw[0] : raw;
    });
    const baseLogits = (await baseLogitTensor.data()) as Float32Array;
    baseLogitTensor.dispose();
    baseScore = baseLogits[targetClassIndex] ?? 0;
    resolvedBaseProb = softmaxProbAt(baseLogits, 0, numClasses, targetClassIndex);
  } catch {
    metric = 'log_prob';
    baseScore = Math.log(Math.max(1e-7, baseProb));
  }
  baseTensor.dispose();

  const drops = new Float32Array(totalPasses);
  const probDrops = new Float32Array(totalPasses);
  const batchSize = 27; // 3 identical batches of 27 = 81 passes (reuses compiled WebGL shape)

  for (let start = 0; start < totalPasses; start += batchSize) {
    const count = Math.min(batchSize, totalPasses - start);
    const batchPixels = new Float32Array(count * pixelsPerImage);

    for (let b = 0; b < count; b++) {
      const idx = start + b;
      const r = Math.floor(idx / gridSize);
      const c = idx % gridSize;
      const y0 = r * stride;
      const x0 = c * stride;

      const offset = b * pixelsPerImage;
      batchPixels.set(baseData, offset);

      for (let py = y0; py < y0 + patchSize; py++) {
        let rowPtr = offset + (py * INPUT_SIZE + x0) * 3;
        for (let px = 0; px < patchSize; px++) {
          batchPixels[rowPtr] = 0.5;
          batchPixels[rowPtr + 1] = 0.5;
          batchPixels[rowPtr + 2] = 0.5;
          rowPtr += 3;
        }
      }
    }

    const outTensor = tf.tidy(() => {
      const input = tf.tensor4d(batchPixels, [count, INPUT_SIZE, INPUT_SIZE, 3], 'float32');
      const rawOut =
        metric === 'logit'
          ? model.execute({ image: input }, PRE_SOFTMAX_LOGIT_NODE)
          : model.execute({ image: input });
      return Array.isArray(rawOut) ? rawOut[0] : rawOut;
    });

    const outData = (await outTensor.data()) as Float32Array;
    outTensor.dispose();

    for (let b = 0; b < count; b++) {
      const off = b * numClasses;
      if (metric === 'logit') {
        const occLogit = outData[off + targetClassIndex] ?? 0;
        drops[start + b] = Math.max(0, baseScore - occLogit);
        const occProb = softmaxProbAt(outData, off, numClasses, targetClassIndex);
        probDrops[start + b] = Math.max(0, resolvedBaseProb - occProb);
      } else {
        const occProb = outData[off + targetClassIndex] ?? 0;
        const occLogProb = Math.log(Math.max(1e-7, occProb));
        drops[start + b] = Math.max(0, baseScore - occLogProb);
        probDrops[start + b] = Math.max(0, resolvedBaseProb - occProb);
      }
    }

    onProgress?.(Math.min(1, (start + count) / totalPasses));
    await new Promise<void>((resolve) => window.requestAnimationFrame(() => resolve()));
  }

  let maxDrop = 0;
  let maxProbDrop = 0;
  for (let i = 0; i < totalPasses; i++) {
    if (drops[i] > maxDrop) maxDrop = drops[i];
    if (probDrops[i] > maxProbDrop) maxProbDrop = probDrops[i];
  }

  const normalized = new Float32Array(totalPasses);
  if (maxDrop > 1e-8) {
    for (let i = 0; i < totalPasses; i++) {
      normalized[i] = drops[i] / maxDrop;
    }
  }

  return {
    gridSize,
    drops,
    normalized,
    maxDrop,
    maxProbDrop,
    metric,
    elapsedMs: Math.round(performance.now() - t0),
    passes: totalPasses,
    patchSize,
    stride,
  };
}

export function loadImageFromUrl(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () =>
      reject(
        new Error(
          'Could not decode this file as an image. Choose a JPEG, PNG, or WebP photo of a leaf.',
        ),
      );
    img.src = url;
  });
}
