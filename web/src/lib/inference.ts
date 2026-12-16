import type * as TfModule from '@tensorflow/tfjs';
import type { InferenceResult, ModelStatus, PredictionItem } from '../types';
import { parseClassName } from './labels';

export const MODEL_URL = '/model/model.json';
export const MODEL_CACHE_VERSION = 'v1';
export const MODEL_CACHE_PREFIX = 'indexeddb://frostleaf-';
export const MODEL_CACHE_KEY = `${MODEL_CACHE_PREFIX}${MODEL_CACHE_VERSION}`;
const MODEL_VERSION_STORAGE_KEY = 'frostleaf-model-version';

export const MODEL_SIZE_MB = 23;
export const INPUT_SIZE = 160;
export const LOW_CONFIDENCE_THRESHOLD = 0.6;
const PRE_SOFTMAX_LOGIT_NODE =
  'StatefulPartitionedCall/frostleaf_final_s42_1/classifier_1/BiasAdd';

type TfRuntime = typeof TfModule;

export interface LoadedEngine {
  tf: TfRuntime;
  model: TfModule.GraphModel;
  backend: string;
  fromCache: boolean;
}

export interface ModelLoadSnapshot {
  status: ModelStatus;
  progress: number;
  backend: string;
  fromCache: boolean;
  error: string | null;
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
  batches: number;
  patchSize: number;
  stride: number;
}

let enginePromise: Promise<LoadedEngine> | null = null;
let loadedEngine: LoadedEngine | null = null;

let modelState: ModelLoadSnapshot = {
  status: 'idle',
  progress: 0,
  backend: '',
  fromCache: false,
  error: null,
};

const stateListeners = new Set<(snapshot: ModelLoadSnapshot) => void>();

function updateModelState(patch: Partial<ModelLoadSnapshot>): void {
  modelState = { ...modelState, ...patch };
  for (const listener of stateListeners) {
    listener(modelState);
  }
}

export function getModelState(): ModelLoadSnapshot {
  return modelState;
}

export function subscribeModelState(
  listener: (snapshot: ModelLoadSnapshot) => void,
): () => void {
  stateListeners.add(listener);
  listener(modelState);
  return () => {
    stateListeners.delete(listener);
  };
}

export interface LoadCallbacks {
  onProgress?: (fraction: number) => void;
  onWarmupStart?: (backend: string) => void;
}

async function tryInitWebGpu(tf: TfRuntime): Promise<boolean> {
  if (typeof navigator === 'undefined') return false;
  const gpu = (
    navigator as Navigator & {
      gpu?: { requestAdapter?: () => Promise<unknown> };
    }
  ).gpu;
  if (!gpu || typeof gpu.requestAdapter !== 'function') return false;

  try {
    const adapter = await gpu.requestAdapter();
    if (!adapter) return false;
    await import('@tensorflow/tfjs-backend-webgpu');
    const ok = await tf.setBackend('webgpu');
    await tf.ready();
    return Boolean(ok) && tf.getBackend() === 'webgpu';
  } catch {
    return false;
  }
}

async function tryInitWebGl(tf: TfRuntime): Promise<boolean> {
  try {
    const ok = await tf.setBackend('webgl');
    await tf.ready();
    return Boolean(ok) && tf.getBackend() === 'webgl';
  } catch {
    return false;
  }
}

async function tryInitWasm(tf: TfRuntime): Promise<boolean> {
  try {
    const [wasmMod, wasmPlain, wasmSimd, wasmThreadedSimd] = await Promise.all([
      import('@tensorflow/tfjs-backend-wasm'),
      import('@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm.wasm?url'),
      import('@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-simd.wasm?url'),
      import('@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-threaded-simd.wasm?url'),
    ]);
    wasmMod.setWasmPaths({
      'tfjs-backend-wasm.wasm': wasmPlain.default,
      'tfjs-backend-wasm-simd.wasm': wasmSimd.default,
      'tfjs-backend-wasm-threaded-simd.wasm': wasmThreadedSimd.default,
    });
    const ok = await tf.setBackend('wasm');
    await tf.ready();
    return Boolean(ok) && tf.getBackend() === 'wasm';
  } catch {
    return false;
  }
}

async function initBackend(tf: TfRuntime): Promise<string> {
  if (await tryInitWebGpu(tf)) return 'WebGPU';
  if (await tryInitWebGl(tf)) return 'WebGL';
  if (await tryInitWasm(tf)) return 'WASM';
  await tf.setBackend('cpu');
  await tf.ready();
  return 'CPU';
}

function readStoredVersion(): string | null {
  try {
    return localStorage.getItem(MODEL_VERSION_STORAGE_KEY);
  } catch {
    return null;
  }
}

function writeStoredVersion(version: string): void {
  try {
    localStorage.setItem(MODEL_VERSION_STORAGE_KEY, version);
  } catch {
    // Ignore storage errors in private browsing.
  }
}

async function syncIndexedDbCache(tf: TfRuntime): Promise<boolean> {
  if (typeof indexedDB === 'undefined') return false;
  try {
    const storedVersion = readStoredVersion();
    const models = await tf.io.listModels();
    const keys = Object.keys(models);

    // Remove any stale cached FrostLeaf model versions when MODEL_CACHE_VERSION changes.
    for (const key of keys) {
      if (key.startsWith(MODEL_CACHE_PREFIX) && key !== MODEL_CACHE_KEY) {
        await tf.io.removeModel(key).catch(() => {});
      }
    }

    const hasCurrentKey = Object.prototype.hasOwnProperty.call(models, MODEL_CACHE_KEY);
    if (!hasCurrentKey) return false;

    if (storedVersion && storedVersion !== MODEL_CACHE_VERSION) {
      await tf.io.removeModel(MODEL_CACHE_KEY).catch(() => {});
      return false;
    }

    return true;
  } catch {
    return false;
  }
}

async function loadModelWithCache(
  tf: TfRuntime,
  onProgress: (fraction: number) => void,
): Promise<{ model: TfModule.GraphModel; fromCache: boolean }> {
  const canUseCache = await syncIndexedDbCache(tf);

  if (canUseCache) {
    try {
      const cachedModel = await tf.loadGraphModel(MODEL_CACHE_KEY);
      writeStoredVersion(MODEL_CACHE_VERSION);
      onProgress(1);
      return { model: cachedModel, fromCache: true };
    } catch {
      // Corrupt or unreadable IndexedDB entry: evict and re-fetch from network.
      await tf.io.removeModel(MODEL_CACHE_KEY).catch(() => {});
    }
  }

  const networkModel = await tf.loadGraphModel(MODEL_URL, {
    onProgress: (fraction: number) => {
      onProgress(Math.min(1, Math.max(0, fraction)));
    },
  });

  if (typeof indexedDB !== 'undefined') {
    try {
      await networkModel.save(MODEL_CACHE_KEY);
      writeStoredVersion(MODEL_CACHE_VERSION);
    } catch {
      // Ignore IndexedDB quota or private-mode failures; inference still works.
    }
  }

  return { model: networkModel, fromCache: false };
}

async function runWarmupInference(
  tf: TfRuntime,
  model: TfModule.GraphModel,
): Promise<boolean> {
  const warmupOut = tf.tidy(() => {
    // Warm up both image preprocessing (fromPixels + resizeBilinear + clip) and graph execution
    // so the very first real leaf classification avoids cold WebGPU/WebGL shader compilation.
    const dummyInput =
      typeof ImageData !== 'undefined'
        ? preprocessPixelsToTensor(tf, new ImageData(256, 256), INPUT_SIZE)
        : tf.zeros([1, INPUT_SIZE, INPUT_SIZE, 3], 'float32');
    const output = model.execute({ image: dummyInput });
    return Array.isArray(output) ? output[0] : output;
  });

  try {
    const data = await warmupOut.data();
    if (data.length !== 38) return false;
    let sum = 0;
    for (let i = 0; i < data.length; i++) {
      if (!Number.isFinite(data[i])) return false;
      sum += data[i];
    }
    return sum > 0.9 && sum < 1.1;
  } finally {
    warmupOut.dispose();
  }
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
    updateModelState({ status: 'loading', progress: 0, error: null });

    enginePromise = (async () => {
      const tf = await import('@tensorflow/tfjs');
      let backend = await initBackend(tf);
      updateModelState({ backend });

      const reportProgress = (fraction: number) => {
        updateModelState({ progress: fraction });
        callbacks.onProgress?.(fraction);
      };

      const { model: initialModel, fromCache } = await loadModelWithCache(tf, reportProgress);
      let model = initialModel;

      reportProgress(1);
      updateModelState({ status: 'warming', backend, fromCache });
      callbacks.onWarmupStart?.(backend);

      let warmupOk = false;
      try {
        warmupOk = await runWarmupInference(tf, model);
      } catch {
        warmupOk = false;
      }

      // Safety fallback if a browser exposes WebGPU but fails on an op in this graph.
      if (!warmupOk && backend === 'WebGPU') {
        model.dispose();
        if (await tryInitWebGl(tf)) {
          backend = 'WebGL';
        } else if (await tryInitWasm(tf)) {
          backend = 'WASM';
        } else {
          await tf.setBackend('cpu');
          await tf.ready();
          backend = 'CPU';
        }
        updateModelState({ status: 'warming', backend });
        callbacks.onWarmupStart?.(backend);
        const reloaded = await loadModelWithCache(tf, reportProgress);
        model = reloaded.model;
        warmupOk = await runWarmupInference(tf, model);
      }

      if (!warmupOk) {
        model.dispose();
        throw new Error('Model warm-up produced invalid predictions.');
      }

      loadedEngine = { tf, model, backend, fromCache };
      updateModelState({
        status: 'ready',
        progress: 1,
        backend,
        fromCache,
        error: null,
      });
      return loadedEngine;
    })().catch((err) => {
      enginePromise = null;
      const message =
        err instanceof Error
          ? err.message
          : 'Could not load the browser model. Reload the page to try again.';
      updateModelState({ status: 'error', error: message });
      throw err;
    });
  }

  return enginePromise;
}

/**
 * Quietly downloads (or restores from IndexedDB) and warms up the model during
 * browser idle time after the hero has finished rendering. Waits for either the
 * first visitor interaction (pointer, touch, scroll, or key) or a 6.5 s quiet
 * post-load window before scheduling requestIdleCallback so initial hero paint
 * and page-load performance metrics remain unaffected.
 */
export function scheduleIdleModelWarmup(): () => void {
  if (typeof window === 'undefined' || loadedEngine || enginePromise) {
    return () => {};
  }

  const connection = (
    navigator as Navigator & { connection?: { saveData?: boolean } }
  ).connection;
  if (connection?.saveData) {
    return () => {};
  }

  let disposed = false;
  let scheduled = false;
  let idleId: number | null = null;
  let fallbackTimer: number | null = null;
  let settleTimer: number | null = null;

  const w = window as unknown as {
    requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
    cancelIdleCallback?: (id: number) => void;
  };

  const cleanupListeners = () => {
    window.removeEventListener('pointerdown', onUserIntent);
    window.removeEventListener('pointermove', onUserIntent);
    window.removeEventListener('touchstart', onUserIntent);
    window.removeEventListener('keydown', onUserIntent);
    window.removeEventListener('scroll', onUserIntent);
    document.removeEventListener('visibilitychange', onVisible);
    window.removeEventListener('load', onWindowLoad);
  };

  const enqueueIdleLoad = () => {
    if (disposed || scheduled || loadedEngine || enginePromise) return;
    if (document.hidden) {
      document.addEventListener('visibilitychange', onVisible, { once: true });
      return;
    }
    scheduled = true;
    cleanupListeners();
    if (settleTimer !== null) {
      window.clearTimeout(settleTimer);
      settleTimer = null;
    }

    const start = () => {
      idleId = null;
      fallbackTimer = null;
      if (disposed || document.hidden || loadedEngine || enginePromise) return;
      void ensureModelLoaded().catch(() => {});
    };

    if (typeof w.requestIdleCallback === 'function') {
      idleId = w.requestIdleCallback(start, { timeout: 2500 });
    } else {
      fallbackTimer = window.setTimeout(start, 450);
    }
  };

  const onVisible = () => {
    if (!document.hidden) enqueueIdleLoad();
  };

  const onUserIntent = () => {
    // Allow two animation frames so the triggering interaction paints smoothly first.
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        enqueueIdleLoad();
      });
    });
  };

  const armTriggersAfterHeroRender = () => {
    if (disposed || scheduled) return;
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        if (disposed || scheduled) return;
        window.addEventListener('pointerdown', onUserIntent, { passive: true, once: true });
        window.addEventListener('pointermove', onUserIntent, { passive: true, once: true });
        window.addEventListener('touchstart', onUserIntent, { passive: true, once: true });
        window.addEventListener('keydown', onUserIntent, { passive: true, once: true });
        window.addEventListener('scroll', onUserIntent, { passive: true, once: true });
        settleTimer = window.setTimeout(enqueueIdleLoad, 6500);
      });
    });
  };

  const onWindowLoad = () => {
    armTriggersAfterHeroRender();
  };

  if (document.readyState === 'complete') {
    armTriggersAfterHeroRender();
  } else {
    window.addEventListener('load', onWindowLoad, { once: true });
  }

  return () => {
    disposed = true;
    cleanupListeners();
    if (settleTimer !== null) window.clearTimeout(settleTimer);
    if (fallbackTimer !== null) window.clearTimeout(fallbackTimer);
    if (idleId !== null) w.cancelIdleCallback?.(idleId);
  };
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
 * patch over the preprocessed 160x160 image at stride 16 (9x9 = 81 occluded images)
 * executed in 3 identical batched forward passes of 27. Measures the drop in the top
 * class's pre-softmax logit (falling back to log-probability if the logit node is
 * unavailable), then normalizes the 9x9 sensitivity map to its own max.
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
  const batchSize = 27; // 3 identical batched forward passes of 27 = 81 occluded images
  const batches = Math.ceil(totalPasses / batchSize);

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
    batches,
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
