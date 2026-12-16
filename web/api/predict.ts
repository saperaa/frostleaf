import { ERR_DECODE_FAILED, jsonResponse, readImageBuffer } from './_lib/http.js';
import { ImageDecodeError, predictImage } from './_lib/model.js';

export const config = {
  maxDuration: 60,
};

export async function POST(request: Request): Promise<Response> {
  const parsed = await readImageBuffer(request);
  if (!parsed.ok) {
    return parsed.response;
  }

  try {
    const result = await predictImage(parsed.buffer);
    return jsonResponse(result, 200);
  } catch (err) {
    if (err instanceof ImageDecodeError) {
      return jsonResponse({ error: ERR_DECODE_FAILED }, 400);
    }
    const message =
      err instanceof Error ? err.message : 'Inference failed on the server.';
    return jsonResponse({ error: message }, 500);
  }
}
