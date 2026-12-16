import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(WEB_DIR, '..');
const CACHE_PATH = '/tmp/frostleaf-v3-parity-probes.json';
const PYTHON_BIN =
  process.env.FROSTLEAF_PYTHON ?? '/tmp/frostleaf-venv/bin/python';
const MAX_DIFF_LIMIT = 0.02;

const PYTHON_EXTRACT_SCRIPT = `
import base64
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from datasets import Image as HFImage, load_from_disk

repo_root = Path(sys.argv[1])
out_path = Path(sys.argv[2])
sys.path.insert(0, str(repo_root))

from src.data import decode_image
from src.predict import Predictor

web_dir = repo_root / "web"
samples_dir = web_dir / "public" / "samples"
classes_path = web_dir / "public" / "data" / "classes.json"
run_dir = repo_root / "experiments" / "runs" / "20261215-1530-modelC-ref-s42"
weights_path = repo_root / "models" / "final" / "20261215-1530-modelC-ref-s42.weights.h5"

def encode_png(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()

val_df = pd.read_csv(repo_root / "data" / "splits" / "val.csv", dtype=str)
val_df = val_df.sort_values("file_hash", kind="stable").reset_index(drop=True)
subset = val_df.iloc[:20].copy()

ds = load_from_disk(str(repo_root / "data" / "raw" / "plantvillage_color"))
ds = ds.cast_column("image", HFImage(decode=False))
train_part = ds["train"]
class_names = list(train_part.features["label"].names)
web_classes = json.loads(classes_path.read_text())
assert class_names == web_classes, "Class order mismatch between HF dataset and classes.json"
path_to_idx = {p: i for i, p in enumerate(train_part["image_path"])}

samples_meta = json.loads((samples_dir / "samples.json").read_text())

with tempfile.TemporaryDirectory() as tmp:
    os.symlink(run_dir / "config.json", os.path.join(tmp, "config.json"))
    os.symlink(run_dir / "val_metrics.json", os.path.join(tmp, "val_metrics.json"))
    os.symlink(weights_path, os.path.join(tmp, "model.weights.h5"))
    predictor = Predictor(tmp)

    probes = []
    for idx, row in enumerate(subset.itertuples(index=False)):
        hf_idx = path_to_idx[row.image_id]
        raw_bytes = train_part[hf_idx]["image"]["bytes"]
        tf_rgb = np.asarray(decode_image(raw_bytes), dtype=np.uint8)
        pil_rgb = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"), dtype=np.uint8)
        tf_png = encode_png(tf_rgb)

        py_tf_probs = predictor.probabilities(raw_bytes).tolist()
        py_pil_probs = predictor.probabilities(pil_rgb).tolist()

        probes.append({
            "index": idx + 1,
            "image_id": row.image_id,
            "leaf_id": row.leaf_id,
            "label": row.label,
            "label_index": class_names.index(row.label),
            "png_b64": base64.b64encode(tf_png).decode("ascii"),
            "jpg_b64": base64.b64encode(raw_bytes).decode("ascii"),
            "py_tf_probs": py_tf_probs,
            "py_pil_probs": py_pil_probs,
        })

    samples = []
    for entry in samples_meta:
        img_path = web_dir / "public" / entry["file"].lstrip("/")
        raw_bytes = img_path.read_bytes()
        pil_rgb = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"), dtype=np.uint8)
        samples.append({
            "id": entry["id"],
            "file": entry["file"],
            "label": entry["label"],
            "label_index": class_names.index(entry["label"]),
            "jpg_b64": base64.b64encode(raw_bytes).decode("ascii"),
            "py_tf_probs": predictor.probabilities(raw_bytes).tolist(),
            "py_pil_probs": predictor.probabilities(pil_rgb).tolist(),
        })

payload = {
    "version": 1,
    "classes": class_names,
    "probes": probes,
    "samples": samples,
}

tmp_out = str(out_path) + ".tmp"
with open(tmp_out, "w", encoding="utf-8") as f:
    json.dump(payload, f)
os.replace(tmp_out, out_path)
print(f"Cached {len(probes)} validation probes and {len(samples)} demo samples to {out_path}")
`;

function loadOrGenerateProbes(refresh) {
  if (!refresh && fs.existsSync(CACHE_PATH)) {
    const cached = JSON.parse(fs.readFileSync(CACHE_PATH, 'utf8'));
    if (
      cached &&
      cached.version === 1 &&
      Array.isArray(cached.probes) &&
      cached.probes.length === 20 &&
      Array.isArray(cached.samples) &&
      cached.samples.length === 6
    ) {
      return cached;
    }
  }

  console.error(
    `Generating reference Python fp32 probes via ${PYTHON_BIN} (caching to ${CACHE_PATH})...`,
  );
  execFileSync(
    PYTHON_BIN,
    ['-c', PYTHON_EXTRACT_SCRIPT, REPO_ROOT, CACHE_PATH],
    {
      stdio: ['ignore', 'inherit', 'inherit'],
      env: { ...process.env, TF_CPP_MIN_LOG_LEVEL: '2' },
    },
  );
  return JSON.parse(fs.readFileSync(CACHE_PATH, 'utf8'));
}

function topIndices(probs, k = 5) {
  return probs
    .map((prob, index) => ({ index, prob }))
    .sort((a, b) => b.prob - a.prob || a.index - b.index)
    .slice(0, k);
}

function maxProbDiff(pyProbs, serverTop) {
  const serverMap = new Map(serverTop.map((item) => [item.index, item.prob]));
  const pyTop5 = topIndices(pyProbs, 5);
  const indices = new Set([
    ...serverTop.map((item) => item.index),
    ...pyTop5.map((item) => item.index),
  ]);
  let maxDiff = 0;
  for (const idx of indices) {
    const diff = Math.abs((pyProbs[idx] ?? 0) - (serverMap.get(idx) ?? 0));
    if (diff > maxDiff) maxDiff = diff;
  }
  return maxDiff;
}

function percentile(values, p) {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(
    sorted.length - 1,
    Math.floor((p / 100) * sorted.length),
  );
  return sorted[idx];
}

async function postPredict(baseUrl, buffer, contentType) {
  const t0 = performance.now();
  const res = await fetch(`${baseUrl}/api/predict`, {
    method: 'POST',
    headers: { 'Content-Type': contentType },
    body: buffer,
  });
  const e2eMs = Math.round((performance.now() - t0) * 10) / 10;
  const text = await res.text();
  if (!res.ok) {
    throw new Error(`POST /api/predict failed (${res.status}): ${text}`);
  }
  const data = JSON.parse(text);
  return { data, e2eMs };
}

async function main() {
  const args = process.argv.slice(2);
  const refresh = args.includes('--refresh');
  const positional = args.filter((a) => !a.startsWith('--'));
  const rawBaseUrl = positional[0];

  if (!rawBaseUrl) {
    console.error(
      'Usage: node web/scripts/check_server_parity.mjs <baseUrl> [--refresh]',
    );
    process.exit(2);
  }

  const baseUrl = rawBaseUrl.replace(/\/+$/, '');
  const { classes, probes, samples } = loadOrGenerateProbes(refresh);

  // Warm up via /api/health
  const tHealth0 = performance.now();
  const healthRes = await fetch(`${baseUrl}/api/health`);
  const healthMs = Math.round((performance.now() - tHealth0) * 10) / 10;
  if (!healthRes.ok) {
    throw new Error(
      `GET /api/health failed (${healthRes.status}): ${await healthRes.text()}`,
    );
  }
  const health = await healthRes.json();

  const pngRows = [];
  const jpgRows = [];
  const sampleRows = [];
  const inferTimings = [];
  const e2eTimings = [];

  for (const probe of probes) {
    const pngBuf = Buffer.from(probe.png_b64, 'base64');
    const jpgBuf = Buffer.from(probe.jpg_b64, 'base64');

    const pngRes = await postPredict(baseUrl, pngBuf, 'image/png');
    const jpgRes = await postPredict(baseUrl, jpgBuf, 'image/jpeg');

    inferTimings.push(pngRes.data.inferenceMs, jpgRes.data.inferenceMs);
    e2eTimings.push(pngRes.e2eMs, jpgRes.e2eMs);

    const pyTfTop1 = topIndices(probe.py_tf_probs, 1)[0];
    const pyPilTop1 = topIndices(probe.py_pil_probs, 1)[0];
    const srvPngTop1 = pngRes.data.top[0];
    const srvJpgTop1 = jpgRes.data.top[0];

    pngRows.push({
      index: probe.index,
      trueLabel: probe.label,
      pyIdx: pyTfTop1.index,
      pyClass: classes[pyTfTop1.index],
      pyProb: pyTfTop1.prob,
      srvIdx: srvPngTop1.index,
      srvClass: srvPngTop1.className,
      srvProb: srvPngTop1.prob,
      diff: maxProbDiff(probe.py_tf_probs, pngRes.data.top),
      match: pyTfTop1.index === srvPngTop1.index,
    });

    jpgRows.push({
      index: probe.index,
      trueLabel: probe.label,
      pyPilIdx: pyPilTop1.index,
      pyPilProb: pyPilTop1.prob,
      pyTfIdx: pyTfTop1.index,
      srvIdx: srvJpgTop1.index,
      srvClass: srvJpgTop1.className,
      srvProb: srvJpgTop1.prob,
      diffVsPil: maxProbDiff(probe.py_pil_probs, jpgRes.data.top),
      diffVsTf: maxProbDiff(probe.py_tf_probs, jpgRes.data.top),
      matchPil: pyPilTop1.index === srvJpgTop1.index,
      matchTf: pyTfTop1.index === srvJpgTop1.index,
    });
  }

  for (const sample of samples) {
    const jpgBuf = Buffer.from(sample.jpg_b64, 'base64');
    const res = await postPredict(baseUrl, jpgBuf, 'image/jpeg');
    inferTimings.push(res.data.inferenceMs);
    e2eTimings.push(res.e2eMs);

    const pyTfTop1 = topIndices(sample.py_tf_probs, 1)[0];
    const pyPilTop1 = topIndices(sample.py_pil_probs, 1)[0];
    const srvTop1 = res.data.top[0];

    sampleRows.push({
      id: sample.id,
      trueLabel: sample.label,
      trueIdx: sample.label_index,
      pyClass: classes[pyTfTop1.index],
      pyProb: pyTfTop1.prob,
      srvIdx: srvTop1.index,
      srvClass: srvTop1.className,
      srvProb: srvTop1.prob,
      diffVsTf: maxProbDiff(sample.py_tf_probs, res.data.top),
      diffVsPil: maxProbDiff(sample.py_pil_probs, res.data.top),
      matchPy: pyTfTop1.index === srvTop1.index && pyPilTop1.index === srvTop1.index,
      correctTrue: srvTop1.index === sample.label_index,
    });
  }

  const pngMatches = pngRows.filter((r) => r.match).length;
  const pngMaxDiff = Math.max(...pngRows.map((r) => r.diff));

  const jpgPilMatches = jpgRows.filter((r) => r.matchPil).length;
  const jpgPilMaxDiff = Math.max(...jpgRows.map((r) => r.diffVsPil));

  const jpgTfMatches = jpgRows.filter((r) => r.matchTf).length;
  const jpgTfMaxDiff = Math.max(...jpgRows.map((r) => r.diffVsTf));

  const sampleMatches = sampleRows.filter((r) => r.matchPy).length;
  const sampleCorrect = sampleRows.filter((r) => r.correctTrue).length;
  const sampleMaxDiff = Math.max(...sampleRows.map((r) => r.diffVsTf));

  const p50Infer = percentile(inferTimings, 50);
  const meanInfer =
    Math.round(
      (inferTimings.reduce((a, b) => a + b, 0) / inferTimings.length) * 10,
    ) / 10;
  const p50E2e = percentile(e2eTimings, 50);
  const meanE2e =
    Math.round(
      (e2eTimings.reduce((a, b) => a + b, 0) / e2eTimings.length) * 10,
    ) / 10;

  const passed =
    pngMatches === 20 &&
    pngMaxDiff <= MAX_DIFF_LIMIT &&
    jpgPilMatches === 20 &&
    jpgPilMaxDiff <= MAX_DIFF_LIMIT &&
    sampleMatches === 6 &&
    sampleCorrect === 6 &&
    sampleMaxDiff <= MAX_DIFF_LIMIT;

  const lines = [
    `# Server Parity Report (${baseUrl})`,
    '',
    `- Health: \`ok=${health.ok}\`, \`backend=${health.backend}\`, \`modelLoaded=${health.modelLoaded}\`, \`warmMs=${health.warmMs}\`, \`version=${health.version}\` (HTTP round-trip ${healthMs} ms)`,
    `- Warm inference latency (${inferTimings.length} calls): p50 **${p50Infer.toFixed(1)} ms**, mean **${meanInfer.toFixed(1)} ms** (end-to-end HTTP p50 **${p50E2e.toFixed(1)} ms**, mean **${meanE2e.toFixed(1)} ms**)`,
    '',
    '## Summary',
    '',
    '| Check | Requirement | Measured | Status |',
    '|---|---|---|---|',
    `| 20-image top-1 match (exact decoded PNG pixels) | 20 / 20 | **${pngMatches} / 20** | ${pngMatches === 20 ? 'PASS' : 'FAIL'} |`,
    `| 20-image max prob diff (exact decoded PNG pixels) | <= ${MAX_DIFF_LIMIT.toFixed(2)} | **${pngMaxDiff.toFixed(6)}** | ${pngMaxDiff <= MAX_DIFF_LIMIT ? 'PASS' : 'FAIL'} |`,
    `| 20-image raw JPEG (PIL accurate IDCT vs sharp) | 20 / 20, <= ${MAX_DIFF_LIMIT.toFixed(2)} | **${jpgPilMatches} / 20**, max diff **${jpgPilMaxDiff.toFixed(6)}** | ${jpgPilMatches === 20 && jpgPilMaxDiff <= MAX_DIFF_LIMIT ? 'PASS' : 'FAIL'} |`,
    `| 20-image raw JPEG (TF fast IDCT vs sharp) | report | **${jpgTfMatches} / 20**, max diff **${jpgTfMaxDiff.toFixed(6)}** | Reported |`,
    `| 6 built-in demo samples | 6 / 6 | **${sampleMatches} / 6** (${sampleCorrect}/6 true-class, max diff **${sampleMaxDiff.toFixed(6)}**) | ${sampleMatches === 6 && sampleCorrect === 6 && sampleMaxDiff <= MAX_DIFF_LIMIT ? 'PASS' : 'FAIL'} |`,
    '',
    '## Per-image parity (20 hash-sorted PlantVillage validation images)',
    '',
    '| # | True class | Python top-1 (prob) | Server PNG top-1 (prob) | Exact-PNG diff | Raw-JPEG vs PIL diff | Raw-JPEG vs TF diff | Match |',
    '|---:|---|---|---|---:|---:|---:|:---:|',
  ];

  for (let i = 0; i < pngRows.length; i++) {
    const p = pngRows[i];
    const j = jpgRows[i];
    lines.push(
      `| ${p.index} | \`${p.trueLabel}\` | \`${p.pyClass}\` (${p.pyProb.toFixed(4)}) | \`${p.srvClass}\` (${p.srvProb.toFixed(4)}) | ${p.diff.toFixed(6)} | ${j.diffVsPil.toFixed(6)} | ${j.diffVsTf.toFixed(6)} | ${p.match && j.matchPil ? 'yes' : 'NO'} |`,
    );
  }

  lines.push(
    '',
    '## Built-in demo samples (`web/public/samples/`)',
    '',
    '| Sample | True class | Python top-1 (prob) | Server top-1 (prob) | Max abs diff (vs TF) | Max abs diff (vs PIL) | Match |',
    '|---|---|---|---|---:|---:|:---:|',
  );

  for (const s of sampleRows) {
    lines.push(
      `| \`${s.id}\` | \`${s.trueLabel}\` | \`${s.pyClass}\` (${s.pyProb.toFixed(4)}) | \`${s.srvClass}\` (${s.srvProb.toFixed(4)}) | ${s.diffVsTf.toFixed(6)} | ${s.diffVsPil.toFixed(6)} | ${s.matchPy && s.correctTrue ? 'yes' : 'NO'} |`,
    );
  }

  lines.push('', `Overall status: **${passed ? 'PASS' : 'FAIL'}**`);

  console.log(lines.join('\n'));
  if (!passed) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.stack ?? err.message : String(err));
  process.exit(1);
});
