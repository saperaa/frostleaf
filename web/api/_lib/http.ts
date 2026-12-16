export const MAX_UPLOAD_BYTES = 4 * 1024 * 1024;

export const ERR_INVALID_CONTENT_TYPE =
  'Please upload an image file (JPEG, PNG, or WebP).';
export const ERR_TOO_LARGE = 'Image exceeds the 4 MB upload limit.';
export const ERR_DECODE_FAILED =
  'Could not decode this file as an image. Upload a JPEG, PNG, or WebP photo of a leaf.';

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
    },
  });
}

export type ReadImageResult =
  | { ok: true; buffer: Buffer }
  | { ok: false; response: Response };

export async function readImageBuffer(request: Request): Promise<ReadImageResult> {
  const rawContentType = request.headers.get('content-type') ?? '';
  const mime = rawContentType.split(';')[0]?.trim().toLowerCase() ?? '';

  if (!mime.startsWith('image/')) {
    return {
      ok: false,
      response: jsonResponse({ error: ERR_INVALID_CONTENT_TYPE }, 400),
    };
  }

  const rawLength = request.headers.get('content-length');
  if (rawLength !== null) {
    const declaredBytes = Number(rawLength);
    if (Number.isFinite(declaredBytes) && declaredBytes > MAX_UPLOAD_BYTES) {
      return {
        ok: false,
        response: jsonResponse({ error: ERR_TOO_LARGE }, 413),
      };
    }
  }

  let buffer: Buffer;
  if (request.body) {
    const reader = request.body.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value) continue;
        total += value.byteLength;
        if (total > MAX_UPLOAD_BYTES) {
          await reader.cancel().catch(() => {});
          return {
            ok: false,
            response: jsonResponse({ error: ERR_TOO_LARGE }, 413),
          };
        }
        chunks.push(value);
      }
    } finally {
      reader.releaseLock();
    }
    buffer = Buffer.concat(chunks, total);
  } else {
    const ab = await request.arrayBuffer();
    if (ab.byteLength > MAX_UPLOAD_BYTES) {
      return {
        ok: false,
        response: jsonResponse({ error: ERR_TOO_LARGE }, 413),
      };
    }
    buffer = Buffer.from(ab);
  }

  if (buffer.byteLength === 0) {
    return {
      ok: false,
      response: jsonResponse({ error: ERR_DECODE_FAILED }, 400),
    };
  }

  return { ok: true, buffer };
}

export function parseTargetClassIndex(
  request: Request,
  numClasses: number,
): number | undefined {
  try {
    const url = new URL(request.url);
    const raw =
      url.searchParams.get('targetClassIndex') ??
      url.searchParams.get('targetClass') ??
      url.searchParams.get('classIndex') ??
      request.headers.get('x-target-class');
    if (raw === null) return undefined;
    const trimmed = raw.trim();
    if (!/^\d+$/.test(trimmed)) return undefined;
    const parsed = Number.parseInt(trimmed, 10);
    if (parsed >= 0 && parsed < numClasses) {
      return parsed;
    }
  } catch {
    return undefined;
  }
  return undefined;
}

export type ParseRowResult =
  | { ok: true; row: number | undefined }
  | { ok: false; response: Response };

export function parseOcclusionRow(
  request: Request,
  gridSize = 9,
): ParseRowResult {
  try {
    const url = new URL(request.url);
    if (!url.searchParams.has('row')) {
      return { ok: true, row: undefined };
    }
    const raw = (url.searchParams.get('row') ?? '').trim();
    if (!/^\d+$/.test(raw)) {
      return {
        ok: false,
        response: jsonResponse(
          { error: `Invalid occlusion row. Expected an integer from 0 to ${gridSize - 1}.` },
          400,
        ),
      };
    }
    const parsed = Number.parseInt(raw, 10);
    if (parsed < 0 || parsed >= gridSize) {
      return {
        ok: false,
        response: jsonResponse(
          { error: `Invalid occlusion row. Expected an integer from 0 to ${gridSize - 1}.` },
          400,
        ),
      };
    }
    return { ok: true, row: parsed };
  } catch {
    return {
      ok: false,
      response: jsonResponse(
        { error: `Invalid occlusion row. Expected an integer from 0 to ${gridSize - 1}.` },
        400,
      ),
    };
  }
}

export function parseOptionalBaseLogit(request: Request): number | undefined {
  try {
    const url = new URL(request.url);
    const raw =
      url.searchParams.get('baseLogit') ?? request.headers.get('x-base-logit');
    if (raw === null) return undefined;
    const trimmed = raw.trim();
    if (trimmed === '') return undefined;
    const parsed = Number(trimmed);
    return Number.isFinite(parsed) ? parsed : undefined;
  } catch {
    return undefined;
  }
}

export function parseOptionalBaseProb(request: Request): number | undefined {
  try {
    const url = new URL(request.url);
    const raw =
      url.searchParams.get('baseProb') ?? request.headers.get('x-base-prob');
    if (raw === null) return undefined;
    const trimmed = raw.trim();
    if (trimmed === '') return undefined;
    const parsed = Number(trimmed);
    return Number.isFinite(parsed) && parsed >= 0 && parsed <= 1
      ? parsed
      : undefined;
  } catch {
    return undefined;
  }
}
