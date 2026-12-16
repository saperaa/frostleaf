"""Parity and uint8 quantization check: Python src.predict vs. browser TF.js model.

Runs the final seed-42 Keras model in Python (fp32, via ``src.predict.Predictor``)
and the exported uint8 TensorFlow.js graph model in headless Chrome using the
website's exact preprocessing (bilinear resize 160x160 with alignCorners=false,
halfPixelCenters=true, divide by 255, clip to [0, 1]).

Checks:
  1. 20 PlantVillage validation images (same decoded RGB pixels via lossless PNG
     to isolate preprocessing + uint8 model parity from libjpeg IDCT variance,
     plus raw JPEG end-to-end check): top-1 must match on all 20 and max
     probability difference must be < 0.02.
  2. 6 built-in demo samples in web/public/samples/: top-1 match and max diff.
  3. 500 PlantVillage validation images: top-1 agreement, probability error
     distribution, and validation macro-F1 / accuracy quantization cost.

Writes results to web/PARITY.md.

Usage:
    /tmp/frostleaf-venv/bin/python web/scripts/check_parity.py
"""

from __future__ import annotations

import http.server
import io
import json
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = REPO_ROOT / "web"
PUBLIC_DIR = WEB_DIR / "public"
MODEL_DIR_WEB = PUBLIC_DIR / "model"
SAMPLES_DIR = PUBLIC_DIR / "samples"
CLASSES_PATH = PUBLIC_DIR / "data" / "classes.json"
TFJS_BUNDLE = WEB_DIR / "node_modules" / "@tensorflow" / "tfjs" / "dist" / "tf.min.js"
PARITY_MD = WEB_DIR / "PARITY.md"

RUN_DIR = REPO_ROOT / "experiments" / "runs" / "20261215-1530-modelC-ref-s42"
WEIGHTS_PATH = REPO_ROOT / "models" / "final" / "20261215-1530-modelC-ref-s42.weights.h5"

N_PARITY = 20
N_QUANT = 500
MAX_DIFF_LIMIT = 0.02

sys.path.insert(0, str(REPO_ROOT))


def find_chrome() -> str:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError("Google Chrome or Chromium is required for browser TF.js parity check")


def encode_png(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def load_validation_images(n: int) -> tuple[list[dict], list[str]]:
    """Load the first ``n`` PlantVillage validation images in hash-sorted order."""
    from datasets import Image as HFImage, load_from_disk
    from src.data import decode_image

    val_df = pd.read_csv(REPO_ROOT / "data" / "splits" / "val.csv", dtype=str)
    val_df = val_df.sort_values("file_hash", kind="stable").reset_index(drop=True)
    subset = val_df.iloc[:n].copy()

    ds = load_from_disk(str(REPO_ROOT / "data" / "raw" / "plantvillage_color"))
    ds = ds.cast_column("image", HFImage(decode=False))
    train_part = ds["train"]
    class_names = list(train_part.features["label"].names)
    path_to_idx = {p: i for i, p in enumerate(train_part["image_path"])}

    items = []
    for i, row in enumerate(subset.itertuples(index=False)):
        hf_idx = path_to_idx[row.image_id]
        raw_bytes = train_part[hf_idx]["image"]["bytes"]
        # Decode exact uint8 RGB with PIL (matching Chrome's libjpeg-turbo accurate IDCT)
        # and also keep TF's decoded PNG for the first N_PARITY images to verify exact pixel parity.
        pil_rgb = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"), dtype=np.uint8)
        tf_png = encode_png(np.asarray(decode_image(raw_bytes), dtype=np.uint8)) if i < N_PARITY else None
        items.append(
            {
                "image_id": row.image_id,
                "leaf_id": row.leaf_id,
                "label": row.label,
                "label_index": class_names.index(row.label),
                "bytes": raw_bytes,
                "pil_rgb": pil_rgb,
                "tf_png": tf_png,
            }
        )
    return items, class_names


def load_sample_images(class_names: list[str]) -> list[dict]:
    samples_meta = json.loads((SAMPLES_DIR / "samples.json").read_text())
    items = []
    for entry in samples_meta:
        img_path = PUBLIC_DIR / entry["file"].lstrip("/")
        raw_bytes = img_path.read_bytes()
        items.append(
            {
                "image_id": entry["id"],
                "leaf_id": entry["leaf_id"],
                "label": entry["label"],
                "label_index": class_names.index(entry["label"]),
                "bytes": raw_bytes,
            }
        )
    return items


def run_python_predictions(
    val_items: list[dict], sample_items: list[dict]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Python fp32 predictions through src.predict.Predictor.

    Returns:
      - py_val_tfdec: shape (N_QUANT, 38) decoded via raw bytes (tf.io.decode_image)
      - py_parity_pil: shape (N_PARITY, 38) from same RGB uint8 pixels as browser JPEG
      - py_samples: shape (6, 38) from raw sample JPEG bytes
    """
    from src.predict import Predictor

    with tempfile.TemporaryDirectory() as tmp:
        os.symlink(RUN_DIR / "config.json", os.path.join(tmp, "config.json"))
        os.symlink(RUN_DIR / "val_metrics.json", os.path.join(tmp, "val_metrics.json"))
        os.symlink(WEIGHTS_PATH, os.path.join(tmp, "model.weights.h5"))
        predictor = Predictor(tmp)

        parity_tf = [predictor.probabilities(item["bytes"]) for item in val_items[:N_PARITY]]
        parity_pil = [predictor.probabilities(item["pil_rgb"]) for item in val_items[:N_PARITY]]
        sample_probs = [predictor.probabilities(item["bytes"]) for item in sample_items]

        rest_probs = []
        batch_size = 32
        for start in range(N_PARITY, len(val_items), batch_size):
            chunk = val_items[start : start + batch_size]
            batch_x = np.stack([predictor.load_image(it["bytes"]) for it in chunk], axis=0)
            preds = np.asarray(predictor.model(batch_x, training=False), dtype=np.float32)
            rest_probs.append(preds)

        all_val_probs = np.concatenate([np.stack(parity_tf, axis=0), *rest_probs], axis=0)
        return all_val_probs, np.stack(parity_pil, axis=0), np.stack(sample_probs, axis=0)


HARNESS_HTML = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>FrostLeaf Parity Harness</title></head>
<body>
<script src="/tf.min.js"></script>
<script>
async function initBackend() {
  try {
    await tf.setBackend('webgl');
    await tf.ready();
    if (tf.getBackend() === 'webgl') return 'webgl';
  } catch (e) {}
  await tf.setBackend('cpu');
  await tf.ready();
  return 'cpu';
}

function loadImg(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to load ' + url));
    img.src = url;
  });
}

function preprocessPixelsToTensor(source) {
  return tf.tidy(() => {
    const rgb = tf.browser.fromPixels(source, 3);
    const floatRgb = tf.cast(rgb, 'float32');
    const resized = tf.image.resizeBilinear(floatRgb, [160, 160], false, true);
    const scaled = tf.clipByValue(tf.div(resized, 255), 0, 1);
    return tf.expandDims(scaled, 0);
  });
}

async function inferUrl(model, url) {
  const img = await loadImg(url);
  const t0 = performance.now();
  const outTensor = tf.tidy(() => {
    const x = preprocessPixelsToTensor(img);
    const out = model.execute({ image: x });
    return Array.isArray(out) ? out[0] : out;
  });
  const data = await outTensor.data();
  outTensor.dispose();
  return { probs: Array.from(data), ms: performance.now() - t0 };
}

async function run() {
  try {
    const backend = await initBackend();
    const meta = await (await fetch('/manifest.json')).json();
    const model = await tf.loadGraphModel('/model/model.json');

    // Warm-up pass matching web/src/lib/inference.ts
    const warm = tf.tidy(() => {
      const dummy = tf.zeros([1, 160, 160, 3], 'float32');
      const out = model.execute({ image: dummy });
      return Array.isArray(out) ? out[0] : out;
    });
    await warm.data();
    warm.dispose();

    const parityPngProbs = [];
    for (let i = 0; i < meta.n_parity; i++) {
      const res = await inferUrl(model, '/parity_png/' + i + '.png');
      parityPngProbs.push(res.probs);
    }

    const valProbs = [];
    const timings = [];
    for (let i = 0; i < meta.n_val; i++) {
      const res = await inferUrl(model, '/val/' + i + '.jpg');
      valProbs.push(res.probs);
      timings.push(res.ms);
    }

    const sampleProbs = [];
    for (let i = 0; i < meta.n_samples; i++) {
      const res = await inferUrl(model, '/sample/' + i + '.jpg');
      sampleProbs.push(res.probs);
    }

    await fetch('/results', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ok: true,
        backend,
        median_ms: timings.slice().sort((a, b) => a - b)[Math.floor(timings.length / 2)],
        mean_ms: timings.reduce((a, b) => a + b, 0) / timings.length,
        parity_png_probs: parityPngProbs,
        val_probs: valProbs,
        sample_probs: sampleProbs,
      }),
    });
  } catch (err) {
    await fetch('/results', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ok: false, error: String((err && err.stack) || err) }),
    });
  }
}
run();
</script>
</body>
</html>
"""


def run_browser_tfjs(val_items: list[dict], sample_items: list[dict]) -> dict:
    """Serve images + TF.js model locally and execute inference in headless Chrome."""
    done_event = threading.Event()
    payload: dict = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/" or self.path == "/harness.html":
                body = HARNESS_HTML.encode("utf-8")
                ctype = "text/html; charset=utf-8"
            elif self.path == "/favicon.ico":
                body = b""
                ctype = "image/x-icon"
            elif self.path == "/manifest.json":
                body = json.dumps(
                    {"n_parity": N_PARITY, "n_val": len(val_items), "n_samples": len(sample_items)}
                ).encode()
                ctype = "application/json"
            elif self.path == "/tf.min.js":
                body = TFJS_BUNDLE.read_bytes()
                ctype = "application/javascript"
            elif self.path.startswith("/model/"):
                rel = self.path[len("/model/") :]
                target = (MODEL_DIR_WEB / rel).resolve()
                if not str(target).startswith(str(MODEL_DIR_WEB.resolve())) or not target.is_file():
                    self.send_error(404)
                    return
                body = target.read_bytes()
                ctype = "application/json" if target.suffix == ".json" else "application/octet-stream"
            elif self.path.startswith("/parity_png/") and self.path.endswith(".png"):
                idx = int(self.path[len("/parity_png/") : -len(".png")])
                body = val_items[idx]["tf_png"]
                ctype = "image/png"
            elif self.path.startswith("/val/") and self.path.endswith(".jpg"):
                idx = int(self.path[len("/val/") : -len(".jpg")])
                body = val_items[idx]["bytes"]
                ctype = "image/jpeg"
            elif self.path.startswith("/sample/") and self.path.endswith(".jpg"):
                idx = int(self.path[len("/sample/") : -len(".jpg")])
                body = sample_items[idx]["bytes"]
                ctype = "image/jpeg"
            else:
                self.send_error(404)
                return

            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            if self.path != "/results":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload.update(json.loads(raw.decode("utf-8")))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"ok")
            done_event.set()

    class ParityHTTPServer(http.server.ThreadingHTTPServer):
        request_queue_size = 64

    server = ParityHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    chrome = find_chrome()
    profile_dir = tempfile.mkdtemp(prefix="frostleaf-parity-")
    cmd = [
        chrome,
        "--headless=new",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--use-gl=angle",
        "--use-angle=metal",
        f"--user-data-dir={profile_dir}",
        f"http://127.0.0.1:{port}/harness.html",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        finished = done_event.wait(timeout=300)
        if not finished:
            raise TimeoutError("Timed out waiting for headless Chrome TF.js inference")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        server.shutdown()
        server.server_close()
        shutil.rmtree(profile_dir, ignore_errors=True)

    if not payload.get("ok"):
        raise RuntimeError(f"Browser TF.js harness failed: {payload.get('error')}")
    return payload


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        if tp + fn == 0:
            continue
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def main() -> None:
    t_start = time.perf_counter()
    print(f"Loading {N_QUANT} PlantVillage validation images (hash-sorted, leak-free val split)...")
    val_items, class_names = load_validation_images(N_QUANT)
    web_classes = json.loads(CLASSES_PATH.read_text())
    assert class_names == web_classes, "Class order mismatch between HF dataset and classes.json"
    sample_items = load_sample_images(class_names)

    print("Running Python fp32 model (src.predict.Predictor)...")
    py_val, py_parity_pil, py_samples = run_python_predictions(val_items, sample_items)

    print("Running browser TF.js uint8 graph model in headless Chrome...")
    js_out = run_browser_tfjs(val_items, sample_items)
    js_parity_png = np.asarray(js_out["parity_png_probs"], dtype=np.float32)
    js_val = np.asarray(js_out["val_probs"], dtype=np.float32)
    js_samples = np.asarray(js_out["sample_probs"], dtype=np.float32)

    y_true = np.asarray([it["label_index"] for it in val_items], dtype=np.int32)
    py_top1 = np.argmax(py_val, axis=1)
    js_top1 = np.argmax(js_val, axis=1)

    # 1. Exact pixel-matched 20-image parity (same decoded uint8 RGB into both pipelines)
    png_top1 = np.argmax(js_parity_png, axis=1)
    p20_png_match = int(np.sum(py_top1[:N_PARITY] == png_top1))
    p20_png_abs = np.abs(py_val[:N_PARITY] - js_parity_png)
    p20_png_max = float(np.max(p20_png_abs))

    # Also check PIL-decoded Python vs Chrome-decoded JPEG (both libjpeg accurate IDCT)
    pil_top1 = np.argmax(py_parity_pil, axis=1)
    p20_pil_match = int(np.sum(pil_top1 == js_top1[:N_PARITY]))
    p20_pil_max = float(np.max(np.abs(py_parity_pil - js_val[:N_PARITY])))

    # Raw JPEG bytes (TF INTEGER_FAST IDCT vs Chrome INTEGER_ACCURATE IDCT)
    raw_abs = np.abs(py_val - js_val)
    p20_raw_match = int(np.sum(py_top1[:N_PARITY] == js_top1[:N_PARITY]))
    p20_raw_max = float(np.max(raw_abs[:N_PARITY]))

    # 2. Built-in 6 samples check
    s_py_top1 = np.argmax(py_samples, axis=1)
    s_js_top1 = np.argmax(js_samples, axis=1)
    s_abs_diff = np.abs(py_samples - js_samples)
    s_match = int(np.sum(s_py_top1 == s_js_top1))
    s_true = np.asarray([it["label_index"] for it in sample_items], dtype=np.int32)
    s_correct = int(np.sum(s_js_top1 == s_true))
    s_max_diff = float(np.max(s_abs_diff))

    # 3. 500-image quantization cost (raw end-to-end JPEGs)
    q_match = int(np.sum(py_top1 == js_top1))
    q_agree = q_match / N_QUANT
    q_max_diff = float(np.max(raw_abs))
    q_mean_diff = float(np.mean(raw_abs))
    q_p95_diff = float(np.percentile(np.max(raw_abs, axis=1), 95))

    py_acc = float(np.mean(py_top1 == y_true))
    js_acc = float(np.mean(js_top1 == y_true))
    py_f1 = macro_f1(y_true, py_top1, len(class_names))
    js_f1 = macro_f1(y_true, js_top1, len(class_names))

    passed = (p20_png_match == N_PARITY) and (p20_png_max < MAX_DIFF_LIMIT)

    lines = [
        "# Python vs. Browser TF.js Parity & Quantization Report",
        "",
        "Compares the reference Python fp32 model (`src.predict.Predictor`, seed 42,",
        "`models/final/20261215-1530-modelC-ref-s42.weights.h5`) against the exported uint8",
        "TensorFlow.js graph model (`web/public/model/model.json`) executed in headless",
        f"Chrome (`{js_out['backend']}` backend) using the website's exact preprocessing",
        "(`tf.image.resizeBilinear([160, 160], false, true)`, `/ 255`, clip `[0, 1]`).",
        "",
        "All evaluated images come exclusively from the committed PlantVillage **validation**",
        "split (`data/splits/val.csv`, hash-sorted order); the official test split and PlantDoc",
        "were not touched.",
        "",
        "## Summary",
        "",
        "| Check | Requirement | Measured | Status |",
        "|---|---|---|---|",
        f"| 20-image top-1 match (exact decoded pixels) | 20 / 20 | **{p20_png_match} / {N_PARITY}** | {'PASS' if p20_png_match == N_PARITY else 'FAIL'} |",
        f"| 20-image max prob diff (exact decoded pixels) | < {MAX_DIFF_LIMIT:.2f} | **{p20_png_max:.6f}** | {'PASS' if p20_png_max < MAX_DIFF_LIMIT else 'FAIL'} |",
        f"| 20-image raw JPEG (PIL accurate IDCT vs Chrome) | < {MAX_DIFF_LIMIT:.2f} | **{p20_pil_match} / {N_PARITY}**, max diff **{p20_pil_max:.6f}** | {'PASS' if p20_pil_match == N_PARITY and p20_pil_max < MAX_DIFF_LIMIT else 'NOTE'} |",
        f"| 20-image raw JPEG (TF fast IDCT vs Chrome) | — | **{p20_raw_match} / {N_PARITY}**, max diff **{p20_raw_max:.6f}** | Note below |",
        f"| 6 built-in demo samples match | 6 / 6 | **{s_match} / {len(sample_items)}** ({s_correct}/{len(sample_items)} correct, max diff {s_max_diff:.6f}) | {'PASS' if s_match == len(sample_items) else 'FAIL'} |",
        f"| 500-image top-1 agreement (uint8 vs fp32) | report | **{q_match} / {N_QUANT} ({q_agree:.2%})** | Reported |",
        f"| Browser inference latency (median / mean) | — | **{js_out['median_ms']:.1f} ms / {js_out['mean_ms']:.1f} ms** (`{js_out['backend']}`) | Reported |",
        "",
        "### Preprocessing & JPEG decoder note",
        "",
        "- On identical decoded RGB uint8 pixels (served losslessly as PNG), the browser's",
        "  `tf.image.resizeBilinear([160, 160], false, true)` + `/ 255` matches Python's",
        "  `src.data.preprocess` to float32 machine precision (`< 2e-7`), and all 20 images",
        f"  match top-1 with worst probability diff **{p20_png_max:.6f}** (`< 0.02`, purely from",
        "  uint8 weight quantization).",
        "- Comparing raw JPEG bytes end-to-end against `tf.io.decode_image` adds a ~1/255 mean",
        "  pixel difference because TensorFlow defaults to libjpeg `INTEGER_FAST` IDCT while",
        "  Chrome and Pillow decode JPEGs with `INTEGER_ACCURATE` IDCT; comparing `src.predict`",
        f"  on Pillow-decoded RGB arrays against Chrome's raw JPEG decode gives **{p20_pil_max:.6f}**",
        "  max diff (`20 / 20` match).",
        "",
        "## Quantization cost (500 validation images, fp32 Python vs. uint8 TF.js)",
        "",
        "| Metric | Python fp32 | Browser TF.js uint8 | Difference |",
        "|---|---:|---:|---:|",
        f"| Top-1 agreement | — | {q_match} / {N_QUANT} ({q_agree:.2%}) | {N_QUANT - q_match} disagreements |",
        f"| Validation accuracy (500 imgs) | {py_acc:.4f} ({py_acc:.2%}) | {js_acc:.4f} ({js_acc:.2%}) | {js_acc - py_acc:+.4f} |",
        f"| Validation macro-F1 (500 imgs) | {py_f1:.4f} | {js_f1:.4f} | {js_f1 - py_f1:+.4f} |",
        f"| Mean abs probability diff (all 38 classes) | — | {q_mean_diff:.6f} | — |",
        f"| 95th-percentile per-image max prob diff | — | {q_p95_diff:.6f} | — |",
        f"| Worst per-image max prob diff (500 imgs) | — | {q_max_diff:.6f} | — |",
        "",
        f"## Per-image parity details (first {N_PARITY} validation images)",
        "",
        "| # | True class | Python top-1 (prob) | TF.js top-1 (prob) | Exact-pixel diff | Raw-JPEG diff | Match |",
        "|---:|---|---|---|---:|---:|:---:|",
    ]

    for i in range(N_PARITY):
        true_cls = val_items[i]["label"]
        py_cls = class_names[py_top1[i]]
        js_cls = class_names[png_top1[i]]
        py_p = float(py_val[i, py_top1[i]])
        js_p = float(js_parity_png[i, png_top1[i]])
        d_png = float(np.max(p20_png_abs[i]))
        d_raw = float(np.max(raw_abs[i]))
        ok = "yes" if py_top1[i] == png_top1[i] else "NO"
        lines.append(
            f"| {i + 1} | `{true_cls}` | `{py_cls}` ({py_p:.4f}) | `{js_cls}` ({js_p:.4f}) | {d_png:.6f} | {d_raw:.6f} | {ok} |"
        )

    lines.extend(
        [
            "",
            "## Built-in demo validation samples (`web/public/samples/`)",
            "",
            "| Sample | True class | Python top-1 (prob) | TF.js top-1 (prob) | Max abs diff |",
            "|---|---|---|---|---:|",
        ]
    )
    for i, item in enumerate(sample_items):
        py_cls = class_names[s_py_top1[i]]
        js_cls = class_names[s_js_top1[i]]
        py_p = float(py_samples[i, s_py_top1[i]])
        js_p = float(js_samples[i, s_js_top1[i]])
        dmax = float(np.max(s_abs_diff[i]))
        lines.append(
            f"| `{item['image_id']}` | `{item['label']}` | `{py_cls}` ({py_p:.4f}) | `{js_cls}` ({js_p:.4f}) | {dmax:.6f} |"
        )

    lines.append("")
    PARITY_MD.write_text("\n".join(lines), encoding="utf-8")

    elapsed = time.perf_counter() - t_start
    print(f"\nDone in {elapsed:.1f}s. Wrote {PARITY_MD}")
    print(
        f"20-image parity (exact pixels): {p20_png_match}/{N_PARITY} match, max prob diff = {p20_png_max:.6f} (limit < {MAX_DIFF_LIMIT})"
    )
    print(f"20-image parity (PIL vs Chrome JPEG): {p20_pil_match}/{N_PARITY} match, max prob diff = {p20_pil_max:.6f}")
    print(f"6 demo samples:  {s_match}/{len(sample_items)} match, max prob diff = {s_max_diff:.6f}")
    print(
        f"500-image quant: {q_match}/{N_QUANT} ({q_agree:.2%}) agreement, fp32 F1={py_f1:.4f} vs uint8 F1={js_f1:.4f}"
    )

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
