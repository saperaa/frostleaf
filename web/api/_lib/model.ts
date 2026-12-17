import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as tf from '@tensorflow/tfjs';
import { setWasmPaths } from '@tensorflow/tfjs-backend-wasm';
import sharp, { type OutputInfo } from 'sharp';
import { CLASSES, NUM_CLASSES, parseClassName } from './classes.js';

export const INPUT_SIZE = 160;
export const LOW_CONFIDENCE_THRESHOLD = 0.9;
export const MODEL_VERSION = 'v3';
export const SERVER_BACKEND_LABEL = 'Vercel (WASM)' as const;

const PRE_SOFTMAX_LOGIT_NODE =
  'StatefulPartitionedCall/frostleaf_final_s42_1/classifier_1/BiasAdd';
const OCCLUSION_PATCH_SIZE = 32;
const OCCLUSION_STRIDE = 16;
const OCCLUSION_BATCH_SIZE = 27;

export class ImageDecodeError extends Error {
  constructor(
    message = 'Could not decode this file as an image. Upload a JPEG, PNG, or WebP photo of a leaf.',
  ) {
    super(message);
    this.name = 'ImageDecodeError';
  }
}

export interface HealthResult {
  ok: true;
  backend: string;
  modelLoaded: true;
  warmMs: number;
  version: string;
}

export interface PredictionEntry {
  index: number;
  className: string;
  crop: string;
  disease: string;
  prob: number;
}

export interface PredictResult {
  top: PredictionEntry[];
  targetLogit?: number;
  lowConfidence: boolean;
  inferenceMs: number;
  preprocessMs: number;
  backend: typeof SERVER_BACKEND_LABEL;
  coldStart: boolean;
}

export interface OcclusionResult {
  gridSize: number;
  drops: number[];
  normalized: number[];
  maxDrop: number;
  maxProbDrop: number;
  metric: 'logit' | 'log_prob';
  passes: number;
  batches: number;
  patchSize: number;
  stride: number;
  elapsedMs: number;
}

export interface OcclusionRowResult {
  row: number;
  gridSize: number;
  drops: number[];
  probDrops: number[];
  baseLogit: number;
  baseProb: number;
  metric: 'logit' | 'log_prob';
  patchSize: number;
  stride: number;
  elapsedMs: number;
}

interface GraphNodeDef {
  name?: string;
  op?: string;
  input?: string[];
  attr?: {
    value?: {
      tensor?: {
        tensorShape?: {
          dim?: Array<{ size?: string | number }>;
        };
      };
    };
  };
}

interface RawModelJson {
  format?: string;
  generatedBy?: string;
  convertedBy?: string | null;
  signature?: Record<string, unknown>;
  userDefinedMetadata?: Record<string, Record<string, unknown>>;
  modelTopology: {
    node?: GraphNodeDef[];
    [key: string]: unknown;
  };
  weightsManifest: tf.io.WeightsManifestConfig;
}

interface LoadedModel {
  model: tf.GraphModel;
  backend: string;
}

interface LoadedState {
  model: tf.GraphModel;
  backend: string;
  warmMs: number;
}

interface DecodedRgb {
  data: Buffer;
  width: number;
  height: number;
  decodeMs: number;
}

let modelLoadPromise: Promise<LoadedModel> | null = null;
let loadedModel: LoadedModel | null = null;
let warmupPromise: Promise<number> | null = null;
let cachedWarmMs: number | null = null;
let modelLoaded = false;
let coldStartReported = false;

function resolveWasmDir(): string {
  const candidates: string[] = [
    path.join(
      process.cwd(),
      'node_modules',
      '@tensorflow',
      'tfjs-backend-wasm',
      'dist',
    ),
  ];

  try {
    const req = createRequire(import.meta.url);
    const pkgJsonPath = req.resolve('@tensorflow/tfjs-backend-wasm/package.json');
    candidates.push(path.join(path.dirname(pkgJsonPath), 'dist'));
  } catch {
    // Fall through to relative candidates.
  }

  try {
    const currentDir = path.dirname(fileURLToPath(import.meta.url));
    candidates.push(
      path.resolve(
        currentDir,
        '..',
        '..',
        'node_modules',
        '@tensorflow',
        'tfjs-backend-wasm',
        'dist',
      ),
    );
    candidates.push(
      path.resolve(
        currentDir,
        '..',
        '..',
        '..',
        '..',
        '@tensorflow',
        'tfjs-backend-wasm',
        'dist',
      ),
    );
  } catch {
    // Ignore when import.meta.url cannot be converted to a file path.
  }

  for (const dir of candidates) {
    if (fs.existsSync(path.join(dir, 'tfjs-backend-wasm-simd.wasm'))) {
      return dir;
    }
  }

  throw new Error(
    `Could not locate TF.js WASM binaries (checked: ${candidates.join(', ')})`,
  );
}

function resolveModelDir(): string {
  const candidates: string[] = [path.join(process.cwd(), 'model')];

  try {
    const currentDir = path.dirname(fileURLToPath(import.meta.url));
    candidates.push(path.resolve(currentDir, '..', '..', 'model'));
    candidates.push(
      path.resolve(currentDir, '..', '..', '..', '..', '..', 'model'),
    );
  } catch {
    // Ignore when import.meta.url cannot be converted to a file path.
  }

  for (const dir of candidates) {
    if (fs.existsSync(path.join(dir, 'model.json'))) {
      return dir;
    }
  }

  throw new Error(
    `Could not locate model/model.json (checked: ${candidates.join(', ')})`,
  );
}

/**
 * The TF.js WASM FusedConv2D kernel strictly requires rank-1 bias tensors [C],
 * while the converted ResNet-50 graph stores 23 fused Conv2D+BatchNorm biases
 * with shape [1, 1, 1, C]. Any tensor consumed exclusively as input #2 (bias)
 * of _FusedConv2D has identical memory layout when reshaped to [C].
 */
function normalizeFusedConvBiases(
  nodes: GraphNodeDef[] | undefined,
  rawWeightSpecs: tf.io.WeightsManifestEntry[],
): tf.io.WeightsManifestEntry[] {
  if (!Array.isArray(nodes) || nodes.length === 0) {
    return rawWeightSpecs;
  }

  const consumers = new Map<string, Array<{ op: string | undefined; inputIdx: number }>>();
  for (const node of nodes) {
    const inputs = node.input;
    if (!Array.isArray(inputs)) continue;
    for (let i = 0; i < inputs.length; i++) {
      const cleanName = inputs[i].replace(/^\^/, '').split(':')[0];
      let list = consumers.get(cleanName);
      if (!list) {
        list = [];
        consumers.set(cleanName, list);
      }
      list.push({ op: node.op, inputIdx: i });
    }
  }

  const squeezedNames = new Set<string>();
  const normalizedSpecs = rawWeightSpecs.map((entry) => {
    const isRank4ChannelBias =
      entry.shape.length === 4 &&
      entry.shape[0] === 1 &&
      entry.shape[1] === 1 &&
      entry.shape[2] === 1;
    if (!isRank4ChannelBias) {
      return entry;
    }

    const uses = consumers.get(entry.name);
    const onlyFusedConvBias =
      Array.isArray(uses) &&
      uses.length > 0 &&
      uses.every((u) => u.op === '_FusedConv2D' && u.inputIdx === 2);

    if (!onlyFusedConvBias) {
      return entry;
    }

    squeezedNames.add(entry.name);
    return {
      ...entry,
      shape: [entry.shape[3]],
    };
  });

  if (squeezedNames.size > 0) {
    for (const node of nodes) {
      if (!node.name || !squeezedNames.has(node.name) || node.op !== 'Const') {
        continue;
      }
      const dims = node.attr?.value?.tensor?.tensorShape?.dim;
      if (
        Array.isArray(dims) &&
        dims.length === 4 &&
        String(dims[0]?.size) === '1' &&
        String(dims[1]?.size) === '1' &&
        String(dims[2]?.size) === '1'
      ) {
        node.attr!.value!.tensor!.tensorShape!.dim = [dims[3]];
      }
    }
  }

  return normalizedSpecs;
}

function createFilesystemIOHandler(modelDir: string): tf.io.IOHandler {
  return {
    async load(): Promise<tf.io.ModelArtifacts> {
      const modelJsonPath = path.join(modelDir, 'model.json');
      const rawText = await fs.promises.readFile(modelJsonPath, 'utf8');
      const modelJson = JSON.parse(rawText) as RawModelJson;

      const rawWeightSpecs: tf.io.WeightsManifestEntry[] = [];
      const shardPaths: string[] = [];

      for (const group of modelJson.weightsManifest) {
        for (const entry of group.weights) {
          rawWeightSpecs.push(entry);
        }
        for (const relPath of group.paths) {
          shardPaths.push(path.join(modelDir, relPath));
        }
      }

      const weightSpecs = normalizeFusedConvBiases(
        modelJson.modelTopology.node,
        rawWeightSpecs,
      );

      const shardBuffers = await Promise.all(
        shardPaths.map((shardPath) => fs.promises.readFile(shardPath)),
      );

      let totalBytes = 0;
      for (const buf of shardBuffers) {
        totalBytes += buf.byteLength;
      }

      const combined = new Uint8Array(totalBytes);
      let offset = 0;
      for (const buf of shardBuffers) {
        combined.set(
          new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength),
          offset,
        );
        offset += buf.byteLength;
      }

      return {
        modelTopology: modelJson.modelTopology,
        weightSpecs,
        weightData: combined.buffer,
        format: modelJson.format,
        generatedBy: modelJson.generatedBy,
        convertedBy: modelJson.convertedBy,
        signature: modelJson.signature,
        userDefinedMetadata: modelJson.userDefinedMetadata,
      };
    },
  };
}

async function initWasmBackend(): Promise<string> {
  const wasmDir = resolveWasmDir();
  const normalizedPrefix = wasmDir.endsWith('/') ? wasmDir : `${wasmDir}/`;
  setWasmPaths(normalizedPrefix);
  tf.env().set('WASM_HAS_MULTITHREAD_SUPPORT', false);

  const ok = await tf.setBackend('wasm');
  await tf.ready();
  const active = tf.getBackend();
  if (!ok || active !== 'wasm') {
    throw new Error(`Failed to initialize WASM backend (active: ${String(active)})`);
  }
  return active;
}

async function runWarmup(model: tf.GraphModel): Promise<number> {
  const t0 = performance.now();
  const warmupOut = tf.tidy(() => {
    const dummy = tf.zeros([1, INPUT_SIZE, INPUT_SIZE, 3], 'float32');
    const raw = model.execute({ image: dummy });
    return Array.isArray(raw) ? raw[0] : raw;
  });

  try {
    const data = await warmupOut.data();
    if (data.length !== NUM_CLASSES) {
      throw new Error(`Unexpected warm-up output length: ${data.length}`);
    }
    let sum = 0;
    for (let i = 0; i < data.length; i++) {
      const value = data[i];
      if (!Number.isFinite(value)) {
        throw new Error('Model warm-up produced non-finite values.');
      }
      sum += value;
    }
    if (sum <= 0.9 || sum >= 1.1) {
      throw new Error(`Model warm-up probabilities sum to ${sum}`);
    }
  } finally {
    warmupOut.dispose();
  }

  return Math.round((performance.now() - t0) * 10) / 10;
}

async function ensureModelLoaded(options?: {
  skipWarmup?: boolean;
}): Promise<LoadedState> {
  const skipWarmup = options?.skipWarmup ?? false;

  if (!loadedModel) {
    if (!modelLoadPromise) {
      modelLoadPromise = (async () => {
        const backend = await initWasmBackend();
        const modelDir = resolveModelDir();
        const model = await tf.loadGraphModel(createFilesystemIOHandler(modelDir));
        const loaded: LoadedModel = { model, backend };
        loadedModel = loaded;
        modelLoaded = true;
        return loaded;
      })().catch((err) => {
        modelLoadPromise = null;
        throw err;
      });
    }
    await modelLoadPromise;
  }

  const state = loadedModel!;

  if (!skipWarmup && cachedWarmMs === null) {
    if (!warmupPromise) {
      warmupPromise = runWarmup(state.model)
        .then((ms) => {
          cachedWarmMs = ms;
          return ms;
        })
        .catch((err) => {
          warmupPromise = null;
          throw err;
        });
    }
    await warmupPromise;
  }

  return {
    model: state.model,
    backend: state.backend,
    warmMs: cachedWarmMs ?? 0,
  };
}

async function decodeImageToRgb(buf: Buffer): Promise<DecodedRgb> {
  const t0 = performance.now();
  let data: Buffer;
  let info: OutputInfo;
  try {
    const decoded = await sharp(buf)
      .rotate()
      .toColourspace('srgb')
      .removeAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });
    data = decoded.data;
    info = decoded.info;
  } catch {
    throw new ImageDecodeError();
  }

  if (
    !info ||
    info.width <= 0 ||
    info.height <= 0 ||
    info.channels !== 3 ||
    data.byteLength !== info.width * info.height * 3
  ) {
    throw new ImageDecodeError();
  }

  return {
    data,
    width: info.width,
    height: info.height,
    decodeMs: performance.now() - t0,
  };
}

/**
 * Matches src/data.py::preprocess and the prior browser preprocessing:
 *   image = tf.cast(image, tf.float32)
 *   image = tf.image.resize(image, (160, 160), method="bilinear")
 *   return tf.clip_by_value(image / 255.0, 0.0, 1.0)
 */
function rgbToInputTensor(decoded: DecodedRgb): {
  input: tf.Tensor4D;
  tensorMs: number;
} {
  const t0 = performance.now();
  const input = tf.tidy(() => {
    const rgb = tf.tensor3d(
      new Uint8Array(
        decoded.data.buffer,
        decoded.data.byteOffset,
        decoded.data.byteLength,
      ),
      [decoded.height, decoded.width, 3],
      'int32',
    );
    const floatRgb = tf.cast(rgb, 'float32');
    const resized = tf.image.resizeBilinear(
      floatRgb,
      [INPUT_SIZE, INPUT_SIZE],
      false,
      true,
    );
    const scaled = tf.clipByValue(tf.div(resized, 255), 0, 1);
    return tf.expandDims(scaled, 0) as tf.Tensor4D;
  });
  return { input, tensorMs: performance.now() - t0 };
}

function softmaxAll(logits: Float32Array, length: number): number[] {
  let maxVal = -Infinity;
  for (let i = 0; i < length; i++) {
    const v = logits[i];
    if (v > maxVal) maxVal = v;
  }
  const exps = new Array<number>(length);
  let sumExp = 0;
  for (let i = 0; i < length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sumExp += e;
  }
  for (let i = 0; i < length; i++) {
    exps[i] = exps[i] / sumExp;
  }
  return exps;
}

function softmaxProbAt(
  logits: Float32Array,
  offset: number,
  length: number,
  idx: number,
): number {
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

function fillOccludedPatch(
  batchPixels: Float32Array,
  offset: number,
  baseData: Float32Array,
  row: number,
  col: number,
  patchSize: number,
  stride: number,
): void {
  batchPixels.set(baseData, offset);
  const y0 = row * stride;
  const x0 = col * stride;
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

function argmax(values: Float32Array, length: number): number {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < length; i++) {
    if (values[i] > bestVal) {
      bestVal = values[i];
      bestIdx = i;
    }
  }
  return bestIdx;
}

export async function getHealth(): Promise<HealthResult> {
  const state = await ensureModelLoaded();
  return {
    ok: true,
    backend: tf.getBackend() ?? state.backend,
    modelLoaded: true,
    warmMs: state.warmMs,
    version: MODEL_VERSION,
  };
}

async function decodeAndLoadModel(
  buf: Buffer,
  options?: { skipWarmup?: boolean },
): Promise<[DecodedRgb, LoadedState]> {
  const statePromise = ensureModelLoaded(options);
  // Prevent unhandled rejection if decodeImageToRgb fails first on a corrupt file.
  statePromise.catch(() => {});
  return Promise.all([decodeImageToRgb(buf), statePromise]);
}

export async function predictImage(buf: Buffer): Promise<PredictResult> {
  const hadToLoad = !modelLoaded;
  const [decoded, { model }] = await decodeAndLoadModel(buf);
  const coldStart = hadToLoad && !coldStartReported;
  if (coldStart) {
    coldStartReported = true;
  }

  const { input, tensorMs } = rgbToInputTensor(decoded);
  const preprocessMs = Math.round((decoded.decodeMs + tensorMs) * 10) / 10;

  const tInfer0 = performance.now();
  let probs: number[];
  let logitsData: Float32Array | null = null;
  try {
    try {
      const logitTensor = tf.tidy(() => {
        const rawOut = model.execute({ image: input }, PRE_SOFTMAX_LOGIT_NODE);
        return Array.isArray(rawOut) ? rawOut[0] : rawOut;
      });
      try {
        logitsData = (await logitTensor.data()) as Float32Array;
      } finally {
        logitTensor.dispose();
      }
      probs = softmaxAll(logitsData, NUM_CLASSES);
    } catch {
      const probsTensor = tf.tidy(() => {
        const rawOut = model.execute({ image: input });
        return Array.isArray(rawOut) ? rawOut[0] : rawOut;
      });
      try {
        const data = await probsTensor.data();
        probs = Array.from(data);
      } finally {
        probsTensor.dispose();
      }
    }
  } finally {
    input.dispose();
  }
  const inferenceMs = Math.round((performance.now() - tInfer0) * 10) / 10;

  const ranked = probs
    .map((prob, index) => ({ index, prob }))
    .sort((a, b) => b.prob - a.prob || a.index - b.index)
    .slice(0, 5);

  const top: PredictionEntry[] = ranked.map(({ index, prob }) => {
    const className = CLASSES[index] ?? `Class_${index}`;
    const { crop, disease } = parseClassName(className);
    return {
      index,
      className,
      crop,
      disease,
      prob,
    };
  });

  const topIdx = top[0]?.index;
  const targetLogit =
    logitsData !== null && topIdx !== undefined ? logitsData[topIdx] : undefined;

  const result: PredictResult = {
    top,
    lowConfidence: (top[0]?.prob ?? 0) < LOW_CONFIDENCE_THRESHOLD,
    inferenceMs,
    preprocessMs,
    backend: SERVER_BACKEND_LABEL,
    coldStart,
  };
  if (targetLogit !== undefined && Number.isFinite(targetLogit)) {
    result.targetLogit = targetLogit;
  }
  return result;
}

export async function computeOcclusion(
  buf: Buffer,
  targetClassIndex?: number,
): Promise<OcclusionResult> {
  const [decoded, { model }] = await decodeAndLoadModel(buf);

  const tWork0 = performance.now();
  const patchSize = OCCLUSION_PATCH_SIZE;
  const stride = OCCLUSION_STRIDE;
  const gridSize = Math.floor((INPUT_SIZE - patchSize) / stride) + 1; // 9
  const totalPasses = gridSize * gridSize; // 81
  const pixelsPerImage = INPUT_SIZE * INPUT_SIZE * 3;

  const { input: baseTensor } = rgbToInputTensor(decoded);
  let baseData: Float32Array;
  let metric: 'logit' | 'log_prob' = 'logit';
  let baseScore = 0;
  let resolvedBaseProb = 0;
  let resolvedTargetIdx =
    typeof targetClassIndex === 'number' &&
    Number.isInteger(targetClassIndex) &&
    targetClassIndex >= 0 &&
    targetClassIndex < NUM_CLASSES
      ? targetClassIndex
      : -1;

  try {
    baseData = (await baseTensor.data()) as Float32Array;

    try {
      const baseLogitTensor = tf.tidy(() => {
        const raw = model.execute({ image: baseTensor }, PRE_SOFTMAX_LOGIT_NODE);
        return Array.isArray(raw) ? raw[0] : raw;
      });
      try {
        const baseLogits = (await baseLogitTensor.data()) as Float32Array;
        if (resolvedTargetIdx < 0) {
          resolvedTargetIdx = argmax(baseLogits, NUM_CLASSES);
        }
        baseScore = baseLogits[resolvedTargetIdx] ?? 0;
        resolvedBaseProb = softmaxProbAt(
          baseLogits,
          0,
          NUM_CLASSES,
          resolvedTargetIdx,
        );
      } finally {
        baseLogitTensor.dispose();
      }
    } catch {
      metric = 'log_prob';
      const baseProbTensor = tf.tidy(() => {
        const raw = model.execute({ image: baseTensor });
        return Array.isArray(raw) ? raw[0] : raw;
      });
      try {
        const baseProbs = (await baseProbTensor.data()) as Float32Array;
        if (resolvedTargetIdx < 0) {
          resolvedTargetIdx = argmax(baseProbs, NUM_CLASSES);
        }
        resolvedBaseProb = baseProbs[resolvedTargetIdx] ?? 0;
        baseScore = Math.log(Math.max(1e-7, resolvedBaseProb));
      } finally {
        baseProbTensor.dispose();
      }
    }
  } finally {
    baseTensor.dispose();
  }

  const drops = new Float32Array(totalPasses);
  const probDrops = new Float32Array(totalPasses);
  const batchSize = OCCLUSION_BATCH_SIZE;
  const batches = Math.ceil(totalPasses / batchSize);

  for (let start = 0; start < totalPasses; start += batchSize) {
    const count = Math.min(batchSize, totalPasses - start);
    const batchPixels = new Float32Array(count * pixelsPerImage);

    for (let b = 0; b < count; b++) {
      const idx = start + b;
      const r = Math.floor(idx / gridSize);
      const c = idx % gridSize;
      const offset = b * pixelsPerImage;
      fillOccludedPatch(batchPixels, offset, baseData, r, c, patchSize, stride);
    }

    const outTensor = tf.tidy(() => {
      const input = tf.tensor4d(
        batchPixels,
        [count, INPUT_SIZE, INPUT_SIZE, 3],
        'float32',
      );
      const rawOut =
        metric === 'logit'
          ? model.execute({ image: input }, PRE_SOFTMAX_LOGIT_NODE)
          : model.execute({ image: input });
      return Array.isArray(rawOut) ? rawOut[0] : rawOut;
    });

    let outData: Float32Array;
    try {
      outData = (await outTensor.data()) as Float32Array;
    } finally {
      outTensor.dispose();
    }

    for (let b = 0; b < count; b++) {
      const off = b * NUM_CLASSES;
      if (metric === 'logit') {
        const occLogit = outData[off + resolvedTargetIdx] ?? 0;
        drops[start + b] = Math.max(0, baseScore - occLogit);
        const occProb = softmaxProbAt(
          outData,
          off,
          NUM_CLASSES,
          resolvedTargetIdx,
        );
        probDrops[start + b] = Math.max(0, resolvedBaseProb - occProb);
      } else {
        const occProb = outData[off + resolvedTargetIdx] ?? 0;
        const occLogProb = Math.log(Math.max(1e-7, occProb));
        drops[start + b] = Math.max(0, baseScore - occLogProb);
        probDrops[start + b] = Math.max(0, resolvedBaseProb - occProb);
      }
    }
  }

  let maxDrop = 0;
  let maxProbDrop = 0;
  for (let i = 0; i < totalPasses; i++) {
    if (drops[i] > maxDrop) maxDrop = drops[i];
    if (probDrops[i] > maxProbDrop) maxProbDrop = probDrops[i];
  }

  const normalized = new Array<number>(totalPasses).fill(0);
  if (maxDrop > 1e-8) {
    for (let i = 0; i < totalPasses; i++) {
      normalized[i] = drops[i] / maxDrop;
    }
  }

  return {
    gridSize,
    drops: Array.from(drops),
    normalized,
    maxDrop,
    maxProbDrop,
    metric,
    passes: totalPasses,
    batches,
    patchSize,
    stride,
    elapsedMs: Math.round(decoded.decodeMs + (performance.now() - tWork0)),
  };
}

export async function computeOcclusionRow(
  buf: Buffer,
  row: number,
  targetClassIndex?: number,
  baseLogit?: number,
  baseProb?: number,
): Promise<OcclusionRowResult> {
  const patchSize = OCCLUSION_PATCH_SIZE;
  const stride = OCCLUSION_STRIDE;
  const gridSize = Math.floor((INPUT_SIZE - patchSize) / stride) + 1; // 9

  if (!Number.isInteger(row) || row < 0 || row >= gridSize) {
    throw new RangeError(`Invalid occlusion row: ${String(row)}`);
  }

  // Overlap image decoding with model loading on cold starts, and skip dummy
  // [1, 160, 160, 3] warmup on cold parallel row instances since this request
  // immediately executes the real [9, 160, 160, 3] batch.
  const [decoded, { model }] = await decodeAndLoadModel(buf, { skipWarmup: true });

  const tWork0 = performance.now();
  const pixelsPerImage = INPUT_SIZE * INPUT_SIZE * 3;
  const { input: baseTensor } = rgbToInputTensor(decoded);

  let baseData: Float32Array;
  let metric: 'logit' | 'log_prob' = 'logit';
  let resolvedTargetIdx =
    typeof targetClassIndex === 'number' &&
    Number.isInteger(targetClassIndex) &&
    targetClassIndex >= 0 &&
    targetClassIndex < NUM_CLASSES
      ? targetClassIndex
      : -1;
  const hasSuppliedBaseLogit =
    resolvedTargetIdx >= 0 &&
    typeof baseLogit === 'number' &&
    Number.isFinite(baseLogit);

  let baseScore = hasSuppliedBaseLogit ? baseLogit : 0;
  let resolvedBaseProb =
    typeof baseProb === 'number' &&
    Number.isFinite(baseProb) &&
    baseProb >= 0 &&
    baseProb <= 1
      ? baseProb
      : 1;

  try {
    baseData = (await baseTensor.data()) as Float32Array;

    if (!hasSuppliedBaseLogit) {
      try {
        const baseLogitTensor = tf.tidy(() => {
          const raw = model.execute({ image: baseTensor }, PRE_SOFTMAX_LOGIT_NODE);
          return Array.isArray(raw) ? raw[0] : raw;
        });
        try {
          const baseLogits = (await baseLogitTensor.data()) as Float32Array;
          if (resolvedTargetIdx < 0) {
            resolvedTargetIdx = argmax(baseLogits, NUM_CLASSES);
          }
          baseScore = baseLogits[resolvedTargetIdx] ?? 0;
          resolvedBaseProb = softmaxProbAt(
            baseLogits,
            0,
            NUM_CLASSES,
            resolvedTargetIdx,
          );
        } finally {
          baseLogitTensor.dispose();
        }
      } catch {
        metric = 'log_prob';
        const baseProbTensor = tf.tidy(() => {
          const raw = model.execute({ image: baseTensor });
          return Array.isArray(raw) ? raw[0] : raw;
        });
        try {
          const baseProbs = (await baseProbTensor.data()) as Float32Array;
          if (resolvedTargetIdx < 0) {
            resolvedTargetIdx = argmax(baseProbs, NUM_CLASSES);
          }
          resolvedBaseProb = baseProbs[resolvedTargetIdx] ?? 0;
          baseScore = Math.log(Math.max(1e-7, resolvedBaseProb));
        } finally {
          baseProbTensor.dispose();
        }
      }
    }
  } finally {
    baseTensor.dispose();
  }

  const batchPixels = new Float32Array(gridSize * pixelsPerImage);
  for (let c = 0; c < gridSize; c++) {
    fillOccludedPatch(
      batchPixels,
      c * pixelsPerImage,
      baseData,
      row,
      c,
      patchSize,
      stride,
    );
  }

  let outData: Float32Array;
  const outTensor = tf.tidy(() => {
    const input = tf.tensor4d(
      batchPixels,
      [gridSize, INPUT_SIZE, INPUT_SIZE, 3],
      'float32',
    );
    const rawOut =
      metric === 'logit'
        ? model.execute({ image: input }, PRE_SOFTMAX_LOGIT_NODE)
        : model.execute({ image: input });
    return Array.isArray(rawOut) ? rawOut[0] : rawOut;
  });
  try {
    outData = (await outTensor.data()) as Float32Array;
  } finally {
    outTensor.dispose();
  }

  const drops = new Array<number>(gridSize);
  const probDrops = new Array<number>(gridSize);

  for (let c = 0; c < gridSize; c++) {
    const off = c * NUM_CLASSES;
    if (metric === 'logit') {
      const occLogit = outData[off + resolvedTargetIdx] ?? 0;
      drops[c] = Math.max(0, baseScore - occLogit);
      const occProb = softmaxProbAt(
        outData,
        off,
        NUM_CLASSES,
        resolvedTargetIdx,
      );
      probDrops[c] = Math.max(0, resolvedBaseProb - occProb);
    } else {
      const occProb = outData[off + resolvedTargetIdx] ?? 0;
      const occLogProb = Math.log(Math.max(1e-7, occProb));
      drops[c] = Math.max(0, baseScore - occLogProb);
      probDrops[c] = Math.max(0, resolvedBaseProb - occProb);
    }
  }

  return {
    row,
    gridSize,
    drops,
    probDrops,
    baseLogit: baseScore,
    baseProb: resolvedBaseProb,
    metric,
    patchSize,
    stride,
    elapsedMs: Math.round(decoded.decodeMs + (performance.now() - tWork0)),
  };
}
