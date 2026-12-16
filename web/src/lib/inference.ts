import type { InferenceResult, ModelStatus, PredictionItem } from '../types';
import { parseClassName } from './labels';

export const INPUT_SIZE = 160;
export const LOW_CONFIDENCE_THRESHOLD = 0.6;
export const MAX_UPLOAD_BYTES = 4 * 1024 * 1024;

const MAX_RESIZED_SIDE = 1600;
const DEFAULT_BACKEND_LABEL = 'Vercel (WASM)';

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
}

interface OcclusionApiResponse {
  gridSize?: number;
  drops?: number[];
  normalized?: number[];
  maxDrop?: number;
  maxProbDrop?: number;
  metric?: 'logit' | 'log_prob';
  passes?: number;
  batches?: number;
  patchSize?: number;
  stride?: number;
  elapsedMs?: number;
}

let serverState: ServerStatusSnapshot = {
  status: 'idle',
  backend: DEFAULT_BACKEND_LABEL,
  warmMs: null,
  error: null,
};

let warmPromise: Promise<ServerStatusSnapshot> | null = null;
const stateListeners = new Set<(snapshot: ServerStatusSnapshot) => void>();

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
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error('Could not load this validation leaf sample.');
  }
  const raw = await resp.blob();
  if (raw.type && raw.type.startsWith('image/')) {
    return raw;
  }
  const lower = url.toLowerCase();
  const mime = lower.endsWith('.png')
    ? 'image/png'
    : lower.endsWith('.webp')
      ? 'image/webp'
      : 'image/jpeg';
  return new Blob([raw], { type: mime });
}

export async function classifyImageBlob(
  blob: Blob,
  topK = 3,
  fallbackClasses?: string[],
): Promise<InferenceResult> {
  const payload = await prepareImagePayload(blob);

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

  return {
    top,
    inferenceMs: typeof data.inferenceMs === 'number' ? data.inferenceMs : 0,
    preprocessMs: typeof data.preprocessMs === 'number' ? data.preprocessMs : undefined,
    backend,
    coldStart: Boolean(data.coldStart),
    isLowConfidence:
      typeof data.lowConfidence === 'boolean'
        ? data.lowConfidence
        : (top[0]?.probability ?? 0) < LOW_CONFIDENCE_THRESHOLD,
  };
}

export async function computeOcclusionHeatmap(
  blob: Blob,
  targetClassIndex: number,
): Promise<OcclusionHeatmapResult> {
  const payload = await prepareImagePayload(blob);
  const targetParam = encodeURIComponent(String(targetClassIndex));
  const endpoint = `/api/occlusion?targetClass=${targetParam}&targetClassIndex=${targetParam}`;

  let resp: Response;
  try {
    resp = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': payload.type || 'application/octet-stream',
        'X-Target-Class': String(targetClassIndex),
      },
      body: payload,
    });
  } catch {
    throw new Error(
      'Could not reach the FrostLeaf model server to compute the heatmap. Please retry.',
    );
  }

  if (!resp.ok) {
    throw new ApiRequestError(
      await readErrorMessage(resp, 'Could not compute the occlusion heatmap. Please try again.'),
      resp.status,
    );
  }

  const data = (await resp.json()) as OcclusionApiResponse;
  const gridSize = typeof data.gridSize === 'number' && data.gridSize > 0 ? data.gridSize : 9;
  const drops = Float32Array.from(Array.isArray(data.drops) ? data.drops : []);
  const normalized = Float32Array.from(Array.isArray(data.normalized) ? data.normalized : []);
  const passes = typeof data.passes === 'number' ? data.passes : gridSize * gridSize;
  const batches = typeof data.batches === 'number' ? data.batches : Math.ceil(passes / 27);
  const patchSize = typeof data.patchSize === 'number' ? data.patchSize : 32;
  const stride = typeof data.stride === 'number' ? data.stride : 16;
  const metric = data.metric === 'log_prob' ? 'log_prob' : 'logit';
  const maxDrop = typeof data.maxDrop === 'number' ? data.maxDrop : 0;
  const maxProbDrop = typeof data.maxProbDrop === 'number' ? data.maxProbDrop : 0;
  const elapsedMs = typeof data.elapsedMs === 'number' ? data.elapsedMs : 0;

  return {
    gridSize,
    drops,
    normalized,
    maxDrop,
    maxProbDrop,
    metric,
    elapsedMs,
    passes,
    batches,
    patchSize,
    stride,
  };
}
