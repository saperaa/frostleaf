import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { Readable } from 'node:stream';
import { fileURLToPath, pathToFileURL } from 'node:url';
import esbuild from 'esbuild';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, '..');
const API_DIR = path.join(WEB_DIR, 'api');
const CACHE_DIR = path.join(WEB_DIR, 'node_modules', '.cache', 'dev-api');

const portArgIdx = process.argv.indexOf('--port');
const PORT =
  portArgIdx !== -1 && process.argv[portArgIdx + 1]
    ? Number.parseInt(process.argv[portArgIdx + 1], 10)
    : Number.parseInt(process.env.PORT ?? '3001', 10);
const HOST = process.env.HOST ?? '127.0.0.1';

// Match Vercel's working directory (web/)
process.chdir(WEB_DIR);

function collectTsFiles(dir) {
  const results = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectTsFiles(full));
    } else if (entry.isFile() && entry.name.endsWith('.ts')) {
      results.push(full);
    }
  }
  return results;
}

async function compileApi() {
  fs.rmSync(CACHE_DIR, { recursive: true, force: true });
  const entryPoints = collectTsFiles(API_DIR);
  await esbuild.build({
    entryPoints,
    outdir: CACHE_DIR,
    outbase: API_DIR,
    format: 'esm',
    platform: 'node',
    target: 'node22',
    sourcemap: 'inline',
  });

  const [healthMod, predictMod, occlusionMod, ...rowMods] = await Promise.all([
    import(pathToFileURL(path.join(CACHE_DIR, 'health.js')).href),
    import(pathToFileURL(path.join(CACHE_DIR, 'predict.js')).href),
    import(pathToFileURL(path.join(CACHE_DIR, '_lib', 'occlusion-handler.js')).href),
    ...Array.from({ length: 9 }, (_, r) =>
      import(pathToFileURL(path.join(CACHE_DIR, `occlusion-r${r}.js`)).href),
    ),
  ]);

  const routes = new Map([
    ['/api/health', healthMod],
    ['/api/predict', predictMod],
    ['/api/occlusion', occlusionMod],
  ]);
  for (let r = 0; r < 9; r++) {
    routes.set(`/api/occlusion-r${r}`, rowMods[r]);
  }
  return routes;
}

function toWebRequest(req) {
  const url = `http://${req.headers.host ?? `${HOST}:${PORT}`}${req.url ?? '/'}`;
  const headers = new Headers();
  for (const [key, value] of Object.entries(req.headers)) {
    if (value === undefined) continue;
    if (Array.isArray(value)) {
      for (const v of value) headers.append(key, v);
    } else {
      headers.set(key, value);
    }
  }

  const method = (req.method ?? 'GET').toUpperCase();
  const hasBody = method !== 'GET' && method !== 'HEAD';
  const init = {
    method,
    headers,
  };
  if (hasBody) {
    init.body = Readable.toWeb(req);
    init.duplex = 'half';
  }
  return new Request(url, init);
}

async function sendWebResponse(res, webResponse) {
  res.statusCode = webResponse.status;
  webResponse.headers.forEach((value, key) => {
    res.setHeader(key, value);
  });
  const body = Buffer.from(await webResponse.arrayBuffer());
  if (!res.hasHeader('content-length')) {
    res.setHeader('Content-Length', String(body.byteLength));
  }
  res.end(body);
}

const routes = await compileApi();

const server = http.createServer(async (req, res) => {
  try {
    const parsedUrl = new URL(req.url ?? '/', `http://${HOST}:${PORT}`);
    const mod = routes.get(parsedUrl.pathname);

    if (!mod) {
      res.statusCode = 404;
      res.setHeader('Content-Type', 'application/json; charset=utf-8');
      res.setHeader('Cache-Control', 'no-store');
      res.end(JSON.stringify({ error: 'Not found' }));
      return;
    }

    const method = (req.method ?? 'GET').toUpperCase();
    const handler = mod[method];
    if (typeof handler !== 'function') {
      res.statusCode = 405;
      res.setHeader('Content-Type', 'application/json; charset=utf-8');
      res.setHeader('Cache-Control', 'no-store');
      res.end(JSON.stringify({ error: `Method ${method} not allowed` }));
      return;
    }

    const webReq = toWebRequest(req);
    const webRes = await handler(webReq);
    await sendWebResponse(res, webRes);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    if (!res.headersSent) {
      res.statusCode = 500;
      res.setHeader('Content-Type', 'application/json; charset=utf-8');
      res.setHeader('Cache-Control', 'no-store');
      res.end(JSON.stringify({ error: message }));
    } else {
      res.end();
    }
  }
});

let cleaned = false;
function cleanup() {
  if (cleaned) return;
  cleaned = true;
  try {
    fs.rmSync(CACHE_DIR, { recursive: true, force: true });
  } catch {
    // Ignore cleanup errors on shutdown.
  }
}

for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => {
    server.close(() => {
      cleanup();
      process.exit(0);
    });
  });
}
process.on('exit', cleanup);

server.listen(PORT, HOST, () => {
  console.log(`FrostLeaf dev API server listening on http://${HOST}:${PORT}`);
});
