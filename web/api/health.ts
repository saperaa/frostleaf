import { jsonResponse } from './_lib/http.js';
import { getHealth } from './_lib/model.js';

export const config = {
  maxDuration: 60,
};

export async function GET(): Promise<Response> {
  try {
    const health = await getHealth();
    return jsonResponse(health, 200);
  } catch (err) {
    const message =
      err instanceof Error ? err.message : 'Model server failed to initialize.';
    return jsonResponse({ ok: false, error: message }, 500);
  }
}
