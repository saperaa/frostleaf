import type * as TfModule from '@tensorflow/tfjs';
import type { InferenceResult, PredictionItem } from '../types';
import { parseClassName } from './labels';

export const MODEL_URL = '/model/model.json';
export const MODEL_SIZE_MB = 23;
export const INPUT_SIZE = 160;
export const LOW_CONFIDENCE_THRESHOLD = 0.6;

type TfRuntime = typeof TfModule;

interface LoadedEngine {
  tf: TfRuntime;
  model: TfModule.GraphModel;
  backend: string;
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
