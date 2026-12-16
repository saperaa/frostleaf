import { NUM_CLASSES } from './_lib/classes.js';
import {
  ERR_DECODE_FAILED,
  jsonResponse,
  parseOcclusionRow,
  parseOptionalBaseLogit,
  parseOptionalBaseProb,
  parseTargetClassIndex,
  readImageBuffer,
} from './_lib/http.js';
import {
  ImageDecodeError,
  computeOcclusion,
  computeOcclusionRow,
} from './_lib/model.js';

export const config = {
  maxDuration: 60,
};

export async function POST(request: Request): Promise<Response> {
  const rowParsed = parseOcclusionRow(request, 9);
  if (!rowParsed.ok) {
    return rowParsed.response;
  }

  const parsed = await readImageBuffer(request);
  if (!parsed.ok) {
    return parsed.response;
  }

  const targetClassIndex = parseTargetClassIndex(request, NUM_CLASSES);

  try {
    if (rowParsed.row !== undefined) {
      const baseLogit = parseOptionalBaseLogit(request);
      const baseProb = parseOptionalBaseProb(request);
      const rowResult = await computeOcclusionRow(
        parsed.buffer,
        rowParsed.row,
        targetClassIndex,
        baseLogit,
        baseProb,
      );
      return jsonResponse(rowResult, 200);
    }

    const result = await computeOcclusion(parsed.buffer, targetClassIndex);
    return jsonResponse(result, 200);
  } catch (err) {
    if (err instanceof ImageDecodeError) {
      return jsonResponse({ error: ERR_DECODE_FAILED }, 400);
    }
    const message =
      err instanceof Error
        ? err.message
        : 'Occlusion sensitivity failed on the server.';
    return jsonResponse({ error: message }, 500);
  }
}
