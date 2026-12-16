import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, '..');
const PUBLIC_DIR = path.join(WEB_DIR, 'public');
const SAMPLES_JSON_PATH = path.join(PUBLIC_DIR, 'samples', 'samples.json');
const HEATMAPS_JSON_PATH = path.join(PUBLIC_DIR, 'samples', 'heatmaps.json');
const CACHE_DIR = path.join(WEB_DIR, 'node_modules', '.cache', 'precompute-heatmaps');
const HEATMAPS_VERSION = 'v3';

function sha256Hex(buffer) {
  return crypto.createHash('sha256').update(buffer).digest('hex');
}

function isCacheFresh(existing, sampleEntries) {
  if (!existing || existing.version !== HEATMAPS_VERSION) return false;
  if (!existing.samples || typeof existing.samples !== 'object') return false;

  const existingIds = Object.keys(existing.samples);
  if (existingIds.length !== sampleEntries.length) return false;

  for (const { sample, sha256 } of sampleEntries) {
    const entry = existing.samples[sample.id];
    if (!entry || typeof entry !== 'object') return false;
    if (entry.id !== sample.id || entry.sha256 !== sha256) return false;
    if (typeof entry.targetClassIndex !== 'number') return false;
    if (entry.gridSize !== 9) return false;
    if (!Array.isArray(entry.drops) || entry.drops.length !== 81) return false;
    if (!Array.isArray(entry.normalized) || entry.normalized.length !== 81) return false;
    if (typeof entry.maxDrop !== 'number' || typeof entry.maxProbDrop !== 'number') return false;
    if (entry.metric !== 'logit' && entry.metric !== 'log_prob') return false;
  }

  return true;
}

async function main() {
  const force = process.argv.includes('--force');
  const samplesMeta = JSON.parse(fs.readFileSync(SAMPLES_JSON_PATH, 'utf8'));

  const sampleEntries = samplesMeta.map((sample) => {
    const filePath = path.join(PUBLIC_DIR, sample.file.replace(/^\/+/, ''));
    const buffer = fs.readFileSync(filePath);
    return {
      sample,
      filePath,
      buffer,
      sha256: sha256Hex(buffer),
    };
  });

  if (!force && fs.existsSync(HEATMAPS_JSON_PATH)) {
    try {
      const existing = JSON.parse(fs.readFileSync(HEATMAPS_JSON_PATH, 'utf8'));
      if (isCacheFresh(existing, sampleEntries)) {
        console.log(
          `Sample heatmaps up to date (${sampleEntries.length} samples, version ${HEATMAPS_VERSION}).`,
        );
        return;
      }
    } catch {
      // Recompute on corrupt cache file.
    }
  }

  console.log(
    `Precomputing occlusion heatmaps for ${sampleEntries.length} built-in samples...`,
  );

  process.chdir(WEB_DIR);
  const esbuild = (await import('esbuild')).default;
  fs.rmSync(CACHE_DIR, { recursive: true, force: true });

  try {
    await esbuild.build({
      entryPoints: [
        path.join(WEB_DIR, 'api', '_lib', 'classes.ts'),
        path.join(WEB_DIR, 'api', '_lib', 'model.ts'),
      ],
      outdir: CACHE_DIR,
      outbase: path.join(WEB_DIR, 'api'),
      format: 'esm',
      platform: 'node',
      target: 'node22',
    });

    const modelMod = await import(
      pathToFileURL(path.join(CACHE_DIR, '_lib', 'model.js')).href
    );

    const outputSamples = {};

    for (const { sample, buffer, sha256 } of sampleEntries) {
      const t0 = performance.now();
      const pred = await modelMod.predictImage(buffer);
      const top1 = pred.top[0];
      if (!top1) {
        throw new Error(`No top-1 prediction returned for sample ${sample.id}`);
      }
      if (top1.className !== sample.label) {
        throw new Error(
          `Sample ${sample.id} predicted ${top1.className}, expected ${sample.label}`,
        );
      }

      const occ = await modelMod.computeOcclusion(buffer, top1.index);
      const elapsedSec = ((performance.now() - t0) / 1000).toFixed(1);

      outputSamples[sample.id] = {
        id: sample.id,
        sha256,
        targetClassIndex: top1.index,
        gridSize: occ.gridSize,
        drops: occ.drops,
        normalized: occ.normalized,
        maxDrop: occ.maxDrop,
        maxProbDrop: occ.maxProbDrop,
        metric: occ.metric,
        passes: occ.passes,
        batches: occ.batches,
        patchSize: occ.patchSize,
        stride: occ.stride,
      };

      console.log(
        `  - ${sample.id}: class=${top1.index} (${top1.className}), maxDrop=${occ.maxDrop.toFixed(4)}, maxProbDrop=${occ.maxProbDrop.toFixed(6)}, metric=${occ.metric} (${elapsedSec}s)`,
      );
    }

    const payload = {
      version: HEATMAPS_VERSION,
      samples: outputSamples,
    };

    const tmpPath = `${HEATMAPS_JSON_PATH}.tmp`;
    fs.writeFileSync(tmpPath, `${JSON.stringify(payload, null, 2)}\n`, 'utf8');
    fs.renameSync(tmpPath, HEATMAPS_JSON_PATH);
    const sizeKb = (fs.statSync(HEATMAPS_JSON_PATH).size / 1024).toFixed(1);
    console.log(`Wrote ${HEATMAPS_JSON_PATH} (${sizeKb} KB).`);
  } finally {
    fs.rmSync(CACHE_DIR, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.stack ?? err.message : String(err));
  process.exit(1);
});
