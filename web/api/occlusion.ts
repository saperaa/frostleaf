import { NUM_CLASSES } from './_lib/classes.js';
import {
  ERR_DECODE_FAILED,
  jsonResponse,
  parseTargetClassIndex,
  readImageBuffer,
} from './_lib/http.js';
import { ImageDecodeError, computeOcclusion } from './_lib/model.js';

export const config = {
  maxDuration: 60,
};

export async function POST(request: Request): Promise<Response> {
  const parsed = await readImageBuffer(request);
  if (!parsed.ok) {
    return parsed.response;
  }

  const targetClassIndex = parseTargetClassIndex(request, NUM_CLASSES);

  try {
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
