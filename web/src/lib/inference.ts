import type { InferenceResult, ModelStatus, PredictionItem } from '../types';
import { parseClassName } from './labels';

export const INPUT_SIZE = 160;
export const LOW_CONFIDENCE_THRESHOLD = 0.6;
export const MAX_UPLOAD_BYTES = 4 * 1024 * 1024;

const MAX_RESIZED_SIDE = 1600;
const DEFAULT_BACKEND_LABEL = 'Vercel (WASM)';
const OCCLUSION_GRID_SIZE = 9;
const PRECOMPUTED_HEATMAPS_URL = '/samples/heatmaps.json';

export class ApiRequestError extends Error {
  readonly status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = 'ApiRequestError';
    this.status = status;
  }
}

export interface ServerStatusSnapshot {
  status: ModelStatus;
  backend: string;
  warmMs: number | null;
  error: string | null;
}

export type OcclusionHeatmapSource = 'precomputed' | 'server' | 'cache';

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
  source?: OcclusionHeatmapSource;
  completedRows?: number;
}

export interface OcclusionHeatmapOptions {
  sampleId?: string | null;
  baseLogit?: number;
  baseProb?: number;
  onProgress?: (fraction: number, partial: OcclusionHeatmapResult) => void;
}

interface HealthApiResponse {
  ok?: boolean;
  backend?: string;
  modelLoaded?: boolean;
  warmMs?: number;
  version?: string;
  error?: string;
}

interface PredictApiItem {
  index: number;
  className: string;
  crop: string;
  disease: string;
  prob: number;
}

interface PredictApiResponse {
  top?: PredictApiItem[];
  lowConfidence?: boolean;
  inferenceMs?: number;
  preprocessMs?: number;
  backend?: string;
  coldStart?: boolean;
  targetLogit?: number;
}

interface OcclusionRowApiResponse {
  row?: number;
  gridSize?: number;
  drops?: number[];
  probDrops?: number[];
  baseLogit?: number;
  baseProb?: number;
  metric?: 'logit' | 'log_prob';
  patchSize?: number;
  stride?: number;
  elapsedMs?: number;
}

interface PrecomputedHeatmapEntry {
  id: string;
  sha256: string;
  targetClassIndex: number;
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
}

interface PrecomputedHeatmapsManifest {
  version: string;
  samples: Record<string, PrecomputedHeatmapEntry>;
}

let serverState: ServerStatusSnapshot = {
  status: 'idle',
  backend: DEFAULT_BACKEND_LABEL,
  warmMs: null,
  error: null,
};

let warmPromise: Promise<ServerStatusSnapshot> | null = null;
const stateListeners = new Set<(snapshot: ServerStatusSnapshot) => void>();

// Client-side in-memory caches keyed by prepared payload SHA-256 hex.
const predictCache = new Map<string, InferenceResult>();
const occlusionCache = new Map<string, OcclusionHeatmapResult>();
const sampleBlobCache = new Map<string, Blob>();

let precomputedHeatmapsCache: PrecomputedHeatmapsManifest | null = null;
let precomputedHeatmapsInflight: Promise<PrecomputedHeatmapsManifest | null> | null = null;

function formatBackendLabel(raw?: string): string {
  const trimmed = raw?.trim();
  if (!trimmed) return DEFAULT_BACKEND_LABEL;
  if (/^vercel\b/i.test(trimmed)) return trimmed;
  if (trimmed.toLowerCase() === 'wasm') return 'Vercel (WASM)';
  if (trimmed.toLowerCase() === 'cpu') return 'Vercel (CPU)';
  return `Vercel (${trimmed})`;
}

function updateServerState(patch: Partial<ServerStatusSnapshot>): void {
  serverState = { ...serverState, ...patch };
  for (const listener of stateListeners) {
    listener(serverState);
  }
}

export function getServerState(): ServerStatusSnapshot {
  return serverState;
}

export function subscribeServerState(
  listener: (snapshot: ServerStatusSnapshot) => void,
): () => void {
  stateListeners.add(listener);
  listener(serverState);
  return () => {
    stateListeners.delete(listener);
  };
}

async function hashArrayBuffer(buffer: ArrayBuffer): Promise<string> {
  if (typeof crypto !== 'undefined' && crypto.subtle && typeof crypto.subtle.digest === 'function') {
    try {
      const digest = await crypto.subtle.digest('SHA-256', buffer);
      const bytes = new Uint8Array(digest);
      let hex = '';
      for (let i = 0; i < bytes.length; i++) {
        hex += bytes[i].toString(16).padStart(2, '0');
      }
      return hex;
    } catch {
      // Fall back to deterministic FNV-1a hash when subtle crypto is unavailable.
    }
  }

  const bytes = new Uint8Array(buffer);
  let h1 = 0x811c9dc5;
  let h2 = 0x811c9dc5 ^ 0x9e3779b9;
  for (let i = 0; i < bytes.length; i++) {
    h1 ^= bytes[i];
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= bytes[bytes.length - 1 - i];
    h2 = Math.imul(h2, 0x01000193);
  }
  return `fnv1a_${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}_${bytes.length.toString(16)}`;
}

/**
 * Lazily fetches /samples/heatmaps.json only when the user explicitly clicks
 * "Where the model looks", memoizing the manifest for instant subsequent lookups.
 */
function loadPrecomputedHeatmaps(): Promise<PrecomputedHeatmapsManifest | null> {
  if (precomputedHeatmapsCache) {
    return Promise.resolve(precomputedHeatmapsCache);
  }
  if (!precomputedHeatmapsInflight) {
    precomputedHeatmapsInflight = fetch(PRECOMPUTED_HEATMAPS_URL)
      .then(async (resp) => {
        if (!resp.ok) return null;
        const parsed = (await resp.json()) as PrecomputedHeatmapsManifest;
        if (!parsed || typeof parsed.samples !== 'object' || parsed.samples === null) {
          return null;
        }
        precomputedHeatmapsCache = parsed;
        return parsed;
      })
      .catch(() => null)
      .finally(() => {
        precomputedHeatmapsInflight = null;
      });
  }
  return precomputedHeatmapsInflight;
}

function matchPrecomputedEntry(
  manifest: PrecomputedHeatmapsManifest | null,
  sampleId: string | null | undefined,
  imageHash: string,
  targetClassIndex: number,
): PrecomputedHeatmapEntry | null {
  if (!manifest?.samples) return null;

  if (sampleId) {
    const byId = manifest.samples[sampleId];
    if (byId && byId.targetClassIndex === targetClassIndex) {
      return byId;
    }
  }

  const normalizedHash = imageHash.toLowerCase();
  for (const entry of Object.values(manifest.samples)) {
    if (!entry || entry.targetClassIndex !== targetClassIndex) continue;
    if (sampleId && entry.id === sampleId) {
      return entry;
    }
    if (typeof entry.sha256 === 'string' && entry.sha256.toLowerCase() === normalizedHash) {
      return entry;
    }
  }

  return null;
}

async function readErrorMessage(resp: Response, fallback: string): Promise<string> {
  try {
    const contentType = resp.headers.get('content-type') ?? '';
    if (contentType.includes('application/json')) {
      const data = (await resp.json()) as { error?: unknown };
      if (typeof data?.error === 'string' && data.error.trim().length > 0) {
        return data.error.trim();
      }
    }
  } catch {
    // Fall back to status-based error text.
  }

  if (resp.status === 413) {
    return 'This image exceeds the 4 MB upload limit. Please try a smaller leaf photo.';
  }
  if (resp.status === 400) {
    return 'Please upload a valid image file (JPEG, PNG, or WebP) of a leaf.';
  }
  if (resp.status === 503 || resp.status === 504) {
    return 'The model server took too long to wake up. Please tap Retry.';
  }
  return fallback;
}

/**
 * Calls GET /api/health to warm the serverless function instance and track
 * reactive status for the demo panel. Deduplicates concurrent calls unless
 * force=true (used by the Retry button).
 */
export async function warmModelServer(force = false): Promise<ServerStatusSnapshot> {
  if (!force && serverState.status === 'ready') {
    return serverState;
  }
  if (!force && warmPromise) {
    return warmPromise;
  }

  updateServerState({ status: 'waking', error: null });

  warmPromise = (async () => {
    let resp: Response;
    try {
      resp = await fetch('/api/health', { method: 'GET', cache: 'no-store' });
    } catch {
      throw new Error('Could not reach the FrostLeaf model server. Check your connection and try again.');
    }

    if (!resp.ok) {
      throw new ApiRequestError(
        await readErrorMessage(
          resp,
          'Could not reach the FrostLeaf model server. Please try again.',
        ),
        resp.status,
      );
    }

    const data = (await resp.json()) as HealthApiResponse;
    if (!data?.ok) {
      throw new Error(
        typeof data?.error === 'string' && data.error.trim().length > 0
          ? data.error.trim()
          : 'The model server reported an unhealthy state. Please retry.',
      );
    }

    updateServerState({
      status: 'ready',
      backend: formatBackendLabel(data.backend),
      warmMs: typeof data.warmMs === 'number' ? data.warmMs : null,
      error: null,
    });
    return serverState;
  })()
    .catch((err) => {
      const message =
        err instanceof Error
          ? err.message
          : 'Could not reach the FrostLeaf model server. Please retry.';
      updateServerState({ status: 'error', error: message });
      throw err;
    })
    .finally(() => {
      warmPromise = null;
    });

  return warmPromise;
}

function loadImageElementFromBlob(blob: Blob): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(
        new ApiRequestError(
          'Could not read this file as an image. Please choose a JPEG, PNG, or WebP photo of a leaf.',
          400,
        ),
      );
    };
    img.src = url;
  });
}

function canvasToJpegBlob(canvas: HTMLCanvasElement, quality: number): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (encoded) => {
        if (encoded) {
          resolve(encoded);
        } else {
          reject(new Error('Could not prepare this image for upload.'));
        }
      },
      'image/jpeg',
      quality,
    );
  });
}

async function downscaleImageToJpeg(input: Blob): Promise<Blob> {
  let source: CanvasImageSource;
  let srcWidth = 0;
  let srcHeight = 0;
  let bitmap: ImageBitmap | null = null;

  if (typeof createImageBitmap === 'function') {
    try {
      bitmap = await createImageBitmap(input);
      source = bitmap;
      srcWidth = bitmap.width;
      srcHeight = bitmap.height;
    } catch {
      const img = await loadImageElementFromBlob(input);
      source = img;
      srcWidth = img.naturalWidth;
      srcHeight = img.naturalHeight;
    }
  } else {
    const img = await loadImageElementFromBlob(input);
    source = img;
    srcWidth = img.naturalWidth;
    srcHeight = img.naturalHeight;
  }

  try {
    if (srcWidth <= 0 || srcHeight <= 0) {
      throw new Error(
        'Could not read this file as an image. Please choose a JPEG, PNG, or WebP photo of a leaf.',
      );
    }

    const longest = Math.max(srcWidth, srcHeight);
    const initialScale = longest > MAX_RESIZED_SIDE ? MAX_RESIZED_SIDE / longest : 1;
    let targetW = Math.max(1, Math.round(srcWidth * initialScale));
    let targetH = Math.max(1, Math.round(srcHeight * initialScale));

    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Could not prepare this image for upload.');
    }

    const encodeAtCurrentSize = async (qualities: number[]): Promise<Blob | null> => {
      canvas.width = targetW;
      canvas.height = targetH;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.clearRect(0, 0, targetW, targetH);
      ctx.drawImage(source, 0, 0, targetW, targetH);

      for (const quality of qualities) {
        const encoded = await canvasToJpegBlob(canvas, quality);
        if (encoded.size <= MAX_UPLOAD_BYTES) {
          return encoded;
        }
      }
      return null;
    };

    const primary = await encodeAtCurrentSize([0.88, 0.78, 0.68, 0.55]);
    if (primary) return primary;

    targetW = Math.max(1, Math.round(targetW * 0.75));
    targetH = Math.max(1, Math.round(targetH * 0.75));
    const secondary = await encodeAtCurrentSize([0.75, 0.6]);
    if (secondary) return secondary;

    throw new Error(
      'This image is still larger than 4 MB after resizing. Please choose a smaller photo.',
    );
  } finally {
    bitmap?.close();
  }
}

function inferImageMimeFromName(name: string): string | null {
  const lower = name.toLowerCase();
  if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) return 'image/jpeg';
  if (lower.endsWith('.png')) return 'image/png';
  if (lower.endsWith('.webp')) return 'image/webp';
  if (lower.endsWith('.gif')) return 'image/gif';
  if (lower.endsWith('.bmp')) return 'image/bmp';
  if (lower.endsWith('.avif')) return 'image/avif';
  return null;
}

/**
 * Prepares an image Blob/File for upload to /api/predict and /api/occlusion.
 * Files at or below 4 MB are sent as-is (preserving exact pixel bytes).
 * Images over 4 MB are decoded onto an offscreen canvas with longest side
 * capped at 1600 px and re-encoded as JPEG (quality stepping down from 0.88).
 */
export async function prepareImagePayload(input: Blob | File): Promise<Blob> {
  const hasImageMime = Boolean(input.type && input.type.startsWith('image/'));

  if (input.size <= MAX_UPLOAD_BYTES) {
    if (hasImageMime) {
      return input;
    }
    if ('name' in input && typeof input.name === 'string' && !input.type) {
      const inferred = inferImageMimeFromName(input.name);
      if (inferred) {
        return new Blob([input], { type: inferred });
      }
    }
    // Pass small non-image files through so /api/predict validates and returns a structured 400 error.
    return input;
  }

  return downscaleImageToJpeg(input);
}

export async function fetchSampleBlob(url: string): Promise<Blob> {
  const cached = sampleBlobCache.get(url);
  if (cached) return cached;

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error('Could not load this validation leaf sample.');
  }
  const raw = await resp.blob();
  let typedBlob: Blob;
  if (raw.type && raw.type.startsWith('image/')) {
    typedBlob = raw;
  } else {
    const lower = url.toLowerCase();
    const mime = lower.endsWith('.png')
      ? 'image/png'
      : lower.endsWith('.webp')
        ? 'image/webp'
        : 'image/jpeg';
    typedBlob = new Blob([raw], { type: mime });
  }
  sampleBlobCache.set(url, typedBlob);
  return typedBlob;
}

export async function classifyImageBlob(
  blob: Blob,
  topK = 3,
  fallbackClasses?: string[],
): Promise<InferenceResult> {
  const payload = await prepareImagePayload(blob);
  const payloadBuffer = await payload.arrayBuffer();
  const imageHash = await hashArrayBuffer(payloadBuffer);
  const cacheKey = `${imageHash}:${topK}`;

  const cached = predictCache.get(cacheKey);
  if (cached) {
    return {
      ...cached,
      top: [...cached.top],
      cached: true,
    };
  }

  if (serverState.status === 'idle') {
    updateServerState({ status: 'waking', error: null });
  }

  let resp: Response;
  try {
    resp = await fetch('/api/predict', {
      method: 'POST',
      headers: {
        'Content-Type': payload.type || 'application/octet-stream',
      },
      body: payload,
    });
  } catch {
    if (serverState.status !== 'ready') {
      updateServerState({
        status: 'error',
        error: 'Could not reach the FrostLeaf model server. Check your connection and try again.',
      });
    }
    throw new Error(
      'Could not reach the FrostLeaf model server. Check your connection and try again.',
    );
  }

  if (!resp.ok) {
    const message = await readErrorMessage(
      resp,
      'Could not classify this image. Try another leaf photo.',
    );
    if (resp.status >= 500 && serverState.status !== 'ready') {
      updateServerState({ status: 'error', error: message });
    }
    throw new ApiRequestError(message, resp.status);
  }

  const data = (await resp.json()) as PredictApiResponse;
  const backend = formatBackendLabel(data.backend);
  updateServerState({ status: 'ready', backend, error: null });

  const items = Array.isArray(data.top) ? data.top.slice(0, topK) : [];
  const top: PredictionItem[] = items.map((item) => {
    const rawName = item.className || fallbackClasses?.[item.index] || '';
    const parsed = rawName
      ? parseClassName(rawName)
      : {
          raw: `${item.crop}___${item.disease}`,
          crop: item.crop,
          condition: item.disease,
          isHealthy: item.disease.toLowerCase() === 'healthy',
          fullLabel: `${item.crop}: ${item.disease}`,
        };

    return {
      index: item.index,
      label: parsed,
      probability: item.prob,
    };
  });

  if (top.length === 0) {
    throw new Error('The model server returned no predictions. Please retry.');
  }

  const targetLogit =
    typeof data.targetLogit === 'number' && Number.isFinite(data.targetLogit)
      ? data.targetLogit
      : undefined;

  const result: InferenceResult = {
    top,
    inferenceMs: typeof data.inferenceMs === 'number' ? data.inferenceMs : 0,
    preprocessMs: typeof data.preprocessMs === 'number' ? data.preprocessMs : undefined,
    backend,
    coldStart: Boolean(data.coldStart),
    isLowConfidence:
      typeof data.lowConfidence === 'boolean'
        ? data.lowConfidence
        : (top[0]?.probability ?? 0) < LOW_CONFIDENCE_THRESHOLD,
    targetLogit,
    cached: false,
  };

  predictCache.set(cacheKey, result);
  return result;
}

export async function computeOcclusionHeatmap(
  blob: Blob,
  targetClassIndex: number,
  options: OcclusionHeatmapOptions = {},
): Promise<OcclusionHeatmapResult> {
  const t0 = performance.now();
  const payload = await prepareImagePayload(blob);
  const payloadBuffer = await payload.arrayBuffer();
  const imageHash = await hashArrayBuffer(payloadBuffer);
  const cacheKey = `${imageHash}:${targetClassIndex}`;

  // 1. In-memory session cache hit (0 network calls).
  const cached = occlusionCache.get(cacheKey);
  if (cached) {
    const cachedResult: OcclusionHeatmapResult = {
      ...cached,
      drops: new Float32Array(cached.drops),
      normalized: new Float32Array(cached.normalized),
      elapsedMs: 0,
      source: cached.source === 'precomputed' ? 'precomputed' : 'cache',
      completedRows: cached.gridSize,
    };
    options.onProgress?.(1, cachedResult);
    return cachedResult;
  }

  // 2. Lazy-loaded static precomputed heatmaps for the 6 built-in samples (0 /api/occlusion calls).
  const manifest = await loadPrecomputedHeatmaps();
  const precomputed = matchPrecomputedEntry(
    manifest,
    options.sampleId,
    imageHash,
    targetClassIndex,
  );
  if (precomputed) {
    const gridSize = precomputed.gridSize > 0 ? precomputed.gridSize : OCCLUSION_GRID_SIZE;
    const result: OcclusionHeatmapResult = {
      gridSize,
      drops: Float32Array.from(precomputed.drops),
      normalized: Float32Array.from(precomputed.normalized),
      maxDrop: precomputed.maxDrop,
      maxProbDrop: precomputed.maxProbDrop,
      metric: precomputed.metric === 'log_prob' ? 'log_prob' : 'logit',
      elapsedMs: Math.max(1, Math.round(performance.now() - t0)),
      passes: precomputed.passes ?? gridSize * gridSize,
      batches: precomputed.batches ?? 3,
      patchSize: precomputed.patchSize ?? 32,
      stride: precomputed.stride ?? 16,
      source: 'precomputed',
      completedRows: gridSize,
    };
    occlusionCache.set(cacheKey, result);
    options.onProgress?.(1, result);
    return result;
  }

  // 3. Uploaded photos: fire 9 parallel row requests and render progressively as each row resolves.
  const gridSize = OCCLUSION_GRID_SIZE;
  const totalPasses = gridSize * gridSize;
  const drops = new Float32Array(totalPasses);
  const probDrops = new Float32Array(totalPasses);
  let completedRows = 0;
  let resolvedMetric: 'logit' | 'log_prob' = 'logit';
  let resolvedPatchSize = 32;
  let resolvedStride = 16;

  const hasBaseLogit =
    typeof options.baseLogit === 'number' && Number.isFinite(options.baseLogit);
  const hasBaseProb =
    typeof options.baseProb === 'number' && Number.isFinite(options.baseProb);
  const contentType = payload.type || 'application/octet-stream';

  const buildSnapshot = (elapsedMs: number): OcclusionHeatmapResult => {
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
      drops: new Float32Array(drops),
      normalized,
      maxDrop,
      maxProbDrop,
      metric: resolvedMetric,
      elapsedMs,
      passes: totalPasses,
      batches: gridSize,
      patchSize: resolvedPatchSize,
      stride: resolvedStride,
      source: 'server',
      completedRows,
    };
  };

  const controller = new AbortController();
  let firstError: Error | null = null;

  const rowPromises = Array.from({ length: gridSize }, (_, rowIndex) =>
    (async () => {
      const params = new URLSearchParams({
        row: String(rowIndex),
        targetClass: String(targetClassIndex),
        targetClassIndex: String(targetClassIndex),
      });
      if (hasBaseLogit) {
        params.set('baseLogit', String(options.baseLogit));
        if (hasBaseProb) {
          params.set('baseProb', String(options.baseProb));
        }
      }

      let resp: Response;
      try {
        resp = await fetch(`/api/occlusion?${params.toString()}`, {
          method: 'POST',
          headers: {
            'Content-Type': contentType,
            'X-Target-Class': String(targetClassIndex),
          },
          body: payload,
          signal: controller.signal,
        });
      } catch (err) {
        if (firstError) throw firstError;
        const networkErr = new Error(
          'Could not reach the FrostLeaf model server to compute the heatmap. Please retry.',
        );
        firstError = networkErr;
        controller.abort();
        throw err instanceof Error && err.name === 'AbortError' ? firstError : networkErr;
      }

      if (!resp.ok) {
        const message = await readErrorMessage(
          resp,
          'Could not compute the occlusion heatmap. Please try again.',
        );
        const apiErr = new ApiRequestError(message, resp.status);
        if (!firstError) {
          firstError = apiErr;
          controller.abort();
        }
        throw firstError;
      }

      const data = (await resp.json()) as OcclusionRowApiResponse;
      const resolvedRow =
        typeof data.row === 'number' && data.row >= 0 && data.row < gridSize
          ? data.row
          : rowIndex;

      if (data.metric === 'log_prob' || data.metric === 'logit') {
        resolvedMetric = data.metric;
      }
      if (typeof data.patchSize === 'number' && data.patchSize > 0) {
        resolvedPatchSize = data.patchSize;
      }
      if (typeof data.stride === 'number' && data.stride > 0) {
        resolvedStride = data.stride;
      }

      const rowOffset = resolvedRow * gridSize;
      const rowDrops = Array.isArray(data.drops) ? data.drops : [];
      const rowProbDrops = Array.isArray(data.probDrops) ? data.probDrops : [];

      for (let col = 0; col < gridSize; col++) {
        drops[rowOffset + col] = typeof rowDrops[col] === 'number' ? rowDrops[col] : 0;
        probDrops[rowOffset + col] =
          typeof rowProbDrops[col] === 'number' ? rowProbDrops[col] : 0;
      }

      completedRows += 1;
      const partial = buildSnapshot(Math.round(performance.now() - t0));
      options.onProgress?.(completedRows / gridSize, partial);
    })(),
  );

  try {
    await Promise.all(rowPromises);
  } catch (err) {
    throw firstError ?? err;
  }

  const finalResult = buildSnapshot(Math.round(performance.now() - t0));
  occlusionCache.set(cacheKey, finalResult);
  return finalResult;
}
