"""Model size and speed optimization of the final model, with measured results (bonus).

Owner: Tech Lead.

The final Model C (ResNet-50, seed 42) is converted to TensorFlow Lite in three ways
and compared with the Keras fp32 model it came from:

* ``keras_fp32``   the trained Keras model (size = its ``model.weights.h5``);
* ``tflite_fp32``  the same graph as a TFLite flatbuffer, weights in fp32;
* ``tflite_fp16``  post-training float16 quantization: weights stored in fp16;
* ``tflite_int8``  post-training dynamic-range quantization: weights stored in int8,
  activations stay float.

For each it measures the size on disk, the CPU time for one image (median of
``--repeats`` single-image calls after a warm-up, ``--threads`` threads), and
macro-F1 / accuracy on the VALIDATION split, plus how often its top-1 class
agrees with the Keras model. The test set is not used: it was scored once (#28)
and stays untouched.

Outputs in ``experiments/optimization/``: ``results.json`` and ``results.md`` (committed),
and the ``.tflite`` files (git-ignored, rebuilt by this command).

Usage:
    python -m src.optimize                       # final seed-42 run, full validation split
    python -m src.optimize --limit 512           # quick check on the first 512 images
    python -m src.optimize --run <run_id> --threads 4 --repeats 100
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import time

import numpy as np

from src.config import PROJECT_ROOT

RUNS_DIR = os.path.join(PROJECT_ROOT, "experiments", "runs")
OUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "optimization")
FINAL_RUN = "20261215-1530-modelC-ref-s42"
TFLITE_MODES = ("fp32", "fp16", "int8")


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------
def convert_to_tflite(model, mode: str) -> bytes:
    """Return ``model`` as a TFLite flatbuffer: ``fp32``, ``fp16`` or ``int8`` (dynamic range)."""
    import tensorflow as tf

    if mode not in TFLITE_MODES:
        raise ValueError(f"mode must be one of {TFLITE_MODES}, got {mode!r}")
    with tempfile.TemporaryDirectory() as tmp:
        saved = os.path.join(tmp, "saved_model")
        model.export(saved, format="tf_saved_model", verbose=False)
        converter = tf.lite.TFLiteConverter.from_saved_model(saved)
        if mode != "fp32":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        if mode == "fp16":
            converter.target_spec.supported_types = [tf.float16]
        return converter.convert()


class TFLiteModel:
    """A small wrapper around the TFLite interpreter with a Keras-like ``predict``."""

    def __init__(self, content: bytes, threads: int = 2):
        import tensorflow as tf

        self.interpreter = tf.lite.Interpreter(model_content=content, num_threads=threads)
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self._batch = None

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Class probabilities for a batch ``x`` of preprocessed images."""
        x = np.asarray(x, dtype=np.float32)
        if self._batch != len(x):
            self.interpreter.resize_tensor_input(self.input["index"], list(x.shape))
            self.interpreter.allocate_tensors()
            self._batch = len(x)
        self.interpreter.set_tensor(self.input["index"], x)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output["index"])


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------
def median_latency_ms(predict, image: np.ndarray, repeats: int = 50, warmup: int = 5) -> float:
    """Median wall time in ms of ``predict`` on one image (batch of 1), after ``warmup`` calls."""
    batch = np.asarray(image, dtype=np.float32)[None]
    for _ in range(warmup):
        predict(batch)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict(batch)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def score(y_true: np.ndarray, y_pred: np.ndarray, y_ref: np.ndarray | None = None) -> dict:
    """Macro-F1, accuracy and (if ``y_ref`` is given) top-1 agreement with the reference model."""
    from sklearn.metrics import accuracy_score, f1_score

    out = {"macro_f1": float(f1_score(y_true, y_pred, average="macro")),
           "accuracy": float(accuracy_score(y_true, y_pred))}
    if y_ref is not None:
        out["agreement_with_keras"] = float(np.mean(y_pred == y_ref))
    return out


def results_markdown(rows: list[dict], meta: dict) -> str:
    """The comparison table as Markdown, sizes and speed-ups relative to the first row."""
    base = rows[0]
    lines = [
        f"# Model size and speed: final Model C ({meta['run']})",
        "",
        f"Validation split, {meta['n_images']:,} images. Latency: median of {meta['repeats']} "
        f"single-image calls on CPU ({meta['cpu']}, {meta['threads']} threads). "
        f"Written by `python -m src.optimize`.",
        "",
        "| Variant | Size (MB) | Size vs Keras | Latency (ms / image) | Speed-up | Val macro-F1 | Val accuracy | Same top-1 as Keras |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        agree = r.get("agreement_with_keras")
        lines.append(
            f"| {r['variant']} | {r['size_mb']:.1f} | {r['size_mb'] / base['size_mb']:.2f}x "
            f"| {r['latency_ms']:.1f} | {base['latency_ms'] / r['latency_ms']:.2f}x "
            f"| {r['macro_f1']:.4f} | {r['accuracy']:.4f} "
            f"| {'reference' if agree is None else f'{agree:.2%}'} |")
    return "\n".join(lines) + "\n"


def cpu_name() -> str:
    """The CPU model name from /proc/cpuinfo on Linux, else what ``platform`` reports."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def run(run_id: str = FINAL_RUN, limit: int | None = None, threads: int = 2,
        repeats: int = 50, out_dir: str = OUT_DIR, runs_dir: str = RUNS_DIR) -> list[dict]:
    """Convert, measure and write ``results.json`` / ``results.md``; return the rows."""
    import tensorflow as tf

    from src.error_analysis import load_run_info, rebuild_model
    from src.predict import _ensure_weights

    tf.config.threading.set_intra_op_parallelism_threads(threads)
    run_dir = os.path.join(runs_dir, run_id)
    weights = _ensure_weights(run_dir)
    cfg, class_names = load_run_info(run_dir)
    model = rebuild_model(cfg, len(class_names), weights)

    from src.data import load_plantvillage

    eval_cfg = dict(cfg)
    eval_cfg["data"] = dict(cfg["data"], augmentation=[], cache=False)
    eval_cfg["train"] = dict(cfg["train"], batch_size=64)
    _, val_ds, _test_unused, names = load_plantvillage(cfg["data"]["variant"], eval_cfg)
    assert names == class_names, "class order differs from the run's"

    def batches():
        """Validation batches in a fixed order, streamed (the full split does not fit in memory)."""
        seen = 0
        for x, y in val_ds:
            x, y = x.numpy(), y.numpy()
            if limit:
                x, y = x[: limit - seen], y[: limit - seen]
            yield x, y
            seen += len(y)
            if limit and seen >= limit:
                return

    one_image = next(batches())[0][0]

    os.makedirs(out_dir, exist_ok=True)
    # Keras size: the model's own weights saved alone (the run's weights file can also
    # hold training state, which would overstate the gain).
    keras_file = os.path.join(out_dir, "final_model_fp32.weights.h5")
    model.save_weights(keras_file)
    variants = [("keras_fp32", os.path.getsize(keras_file), model.predict_on_batch)]
    for mode in TFLITE_MODES:
        content = convert_to_tflite(model, mode)
        with open(os.path.join(out_dir, f"final_model_{mode}.tflite"), "wb") as f:
            f.write(content)
        variants.append((f"tflite_{mode}", len(content), TFLiteModel(content, threads).predict))

    rows, y_ref = [], None
    for name, size, predict in variants:
        latency = median_latency_ms(predict, one_image, repeats=repeats)
        preds, labels = [], []
        for x, y in batches():
            preds.append(np.asarray(predict(x)).argmax(axis=1))
            labels.append(y)
        y_pred, y_true = np.concatenate(preds), np.concatenate(labels)
        row = {"variant": name, "size_mb": size / 1e6, "latency_ms": latency,
               **score(y_true, y_pred, y_ref)}
        y_ref = y_pred if y_ref is None else y_ref
        rows.append(row)
        print(f"{name:12s} {row['size_mb']:7.1f} MB {latency:7.1f} ms  macro-F1 {row['macro_f1']:.4f}", flush=True)

    meta = {"run": run_id, "n_images": int(len(y_true)), "threads": threads, "repeats": repeats,
            "cpu": cpu_name(),
            "tensorflow": tf.__version__}
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=2)
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write(results_markdown(rows, meta))
    return rows


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run the comparison."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default=FINAL_RUN, help="run ID in experiments/runs/")
    p.add_argument("--limit", type=int, default=None, help="score only the first N validation images")
    p.add_argument("--threads", type=int, default=2, help="CPU threads for every variant")
    p.add_argument("--repeats", type=int, default=50, help="single-image calls timed per variant")
    p.add_argument("--out-dir", default=OUT_DIR)
    a = p.parse_args(argv)
    run(a.run, a.limit, a.threads, a.repeats, a.out_dir)


if __name__ == "__main__":
    main()
