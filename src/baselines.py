"""Train and score both baselines on the validation split (spec 3.3).

Owner: Tech Lead.

* Trivial baseline: always predict the majority training class.
* Simple learned baseline: logistic regression on images downsampled to
  32 x 32 x 3 and flattened (3,072 features), standardised on train only,
  with balanced class weights.

By default both are scored on VALIDATION only. ``--score-test`` scores them on the
test split too, for the final comparison: it refuses to run before
configs/final.yaml is frozen, changes no choice and writes its own file
(baseline_test_results.json). Both see plain (non-augmented) images. Results go to experiments/baselines/
and one row per baseline is appended to experiments/log.csv via
src.experiment_log.append_run.

Usage (after the data pipeline in src/data.py is merged):
    python -m src.baselines --author mohamed
    python -m src.baselines --author mohamed --limit 2000   # quick smoke run
    python -m src.baselines --score-test                    # Phase 4: both baselines on the test split
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

import numpy as np

from src.config import PROJECT_ROOT, load_config
from src.evaluate import evaluate, plot_confusion_matrix, plot_roc_curves
from src.experiment_log import LOG_CSV, append_run, make_run_id
from src.models import full_width_proba, logistic_regression_baseline, majority_class_baseline

BASELINE_SIZE = 32  # pixels per side for the logistic-regression input
OUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "baselines")


def dataset_to_arrays(dataset, size: int = BASELINE_SIZE, limit: int | None = None):
    """Turn a dataset of (image, label) pairs into flat feature and label arrays.

    Accepts batched or unbatched ``tf.data.Dataset``s. Images are resized to
    ``size`` x ``size``, scaled to [0, 1] if they are not already, and flattened.

    Args:
        dataset: yields (image, label); image HxWx3 (or NxHxWx3 when batched).
        size: output side length in pixels.
        limit: keep only the first ``limit`` samples (for quick runs).

    Returns:
        (features of shape (N, size*size*3) as float32, labels of shape (N,) as int64).
    """
    import tensorflow as tf

    if len(dataset.element_spec[0].shape) == 4:
        dataset = dataset.unbatch()
    if limit is not None:
        dataset = dataset.take(limit)

    def shrink(image, label):
        image = tf.image.resize(tf.cast(image, tf.float32), (size, size), antialias=True)
        image = tf.cond(tf.reduce_max(image) > 1.5, lambda: image / 255.0, lambda: image)
        return tf.reshape(image, [-1]), label

    feats, labels = [], []
    for x, y in dataset.map(shrink, num_parallel_calls=tf.data.AUTOTUNE).batch(512):
        feats.append(x.numpy())
        labels.append(y.numpy())
    return np.concatenate(feats).astype(np.float32), np.concatenate(labels).astype(np.int64)


def run_baselines(train_x, train_y, val_x, val_y, class_names: list[str], author: str,
                  out_dir: str = OUT_DIR, log_csv: str | None = LOG_CSV) -> dict:
    """Fit both baselines on train, score them on validation, save and log results.

    Returns:
        {baseline name: summary dict with macro_f1, accuracy, train_time_s, ...}.
    """
    os.makedirs(out_dir, exist_ok=True)
    num_classes = len(class_names)
    date = dt.date.today().isoformat()
    summary = {}

    for name in ("majority_class", "logistic_regression"):
        start = time.perf_counter()
        if name == "majority_class":
            model = majority_class_baseline(train_y)
            params = 0
        else:
            model = logistic_regression_baseline(train_x, train_y)
            lr = model[-1]
            params = int(lr.coef_.size + lr.intercept_.size)
        train_time = time.perf_counter() - start

        train_m = evaluate(train_y, full_width_proba(model, train_x, num_classes), class_names)
        val_m = evaluate(val_y, full_width_proba(model, val_x, num_classes), class_names)
        plot_confusion_matrix(
            val_m["confusion_matrix"], class_names, os.path.join(out_dir, f"{name}_val_cm.png")
        )

        summary[name] = {
            "val_macro_f1": float(val_m["macro_f1"]),
            "val_accuracy": float(val_m["accuracy"]),
            "train_macro_f1": float(train_m["macro_f1"]),
            "train_time_s": round(train_time, 1),
            "params": params,
            "n_train": int(train_y.size),
            "n_val": int(val_y.size),
            "val_roc_auc_macro": float(val_m["roc_auc_macro"]),
            "val_per_class_recall": {c: m["recall"] for c, m in val_m["per_class"].items()},
        }
        row = {
            "run_id": make_run_id(f"baseline-{name.replace('_', '-')}", "ref", 42),
            "date": date,
            "author": author,
            "model": f"baseline_{name}",
            "precision": "fp32",
            "class_weights": "balanced" if name == "logistic_regression" else "none",
            "seed": 42,
            "train_time_s": summary[name]["train_time_s"],
            "params": params,
            "train_macro_f1": round(summary[name]["train_macro_f1"], 4),
            "val_macro_f1": round(summary[name]["val_macro_f1"], 4),
            "notes": f"{BASELINE_SIZE}x{BASELINE_SIZE} pixels" if params else "",
        }
        if log_csv is not None:
            append_run(row, path=log_csv)
        print(f"{name:<20} val macro-F1 {summary[name]['val_macro_f1']:.4f}  "
              f"val acc {summary[name]['val_accuracy']:.4f}  ({train_time:.0f}s)")

    with open(os.path.join(out_dir, "baseline_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def score_baselines_on_test(train_x, train_y, val_x, val_y, test_x, test_y, class_names: list[str],
                            out_dir: str = OUT_DIR) -> dict:
    """Refit both baselines on train and score them once on the test split.

    Validation is scored again next to it, so the refit can be compared with the
    logged run (the logistic regression stops at its iteration limit, so a refit
    on another machine lands close to it, not on the same digits).

    Returns:
        {baseline name: {"val": metrics, "test": metrics}} with accuracy,
        macro-F1, macro ROC-AUC and per-class precision, recall and F1.
    """
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for name in ("majority_class", "logistic_regression"):
        model = (majority_class_baseline(train_y) if name == "majority_class"
                 else logistic_regression_baseline(train_x, train_y))
        results[name] = {}
        for split, x, y in (("val", val_x, val_y), ("test", test_x, test_y)):
            proba = full_width_proba(model, x, len(class_names))
            m = evaluate(y, proba, class_names)
            results[name][split] = {
                "n_samples": int(y.size), "macro_f1": float(m["macro_f1"]), "accuracy": float(m["accuracy"]),
                "roc_auc_macro": float(m["roc_auc_macro"]),
                "per_class": {c: {k: float(v[k]) for k in ("precision", "recall", "f1")}
                              for c, v in m["per_class"].items()}}
        # y, proba and m now belong to the test split
        plot_confusion_matrix(m["confusion_matrix"], class_names, os.path.join(out_dir, f"{name}_test_cm.png"))
        if name == "logistic_regression":
            plot_roc_curves(y, proba, class_names, os.path.join(out_dir, f"{name}_test_roc.png"))
        print(f"{name:<20} " + "  ".join(f"{s} macro-F1 {r['macro_f1']:.4f} acc {r['accuracy']:.4f}"
                                         for s, r in results[name].items()))
    with open(os.path.join(out_dir, "baseline_test_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> None:
    """Load the leak-free splits, then fit and score both baselines."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--author", help="name for the log rows (required unless --score-test)")
    parser.add_argument("--score-test", action="store_true",
                        help="score both baselines on the test split (no log row)")
    parser.add_argument("--variant", default="color")
    parser.add_argument("--limit", type=int, default=None, help="cap samples per split")
    args = parser.parse_args()
    if args.score_test:
        from src.final_eval import require_frozen_config

        require_frozen_config()
    elif not args.author:
        parser.error("--author is required")

    from src.data import load_plantvillage

    # Baselines must see plain images: switch augmentation off (load_plantvillage
    # otherwise flips and rotates the train split on every pass).
    cfg = load_config("base.yaml")
    cfg["data"]["augmentation"] = []
    if args.score_test:
        cfg["data"]["cache"] = False  # every image is read once, so a disk cache would only cost space
    train_ds, val_ds, test_ds, class_names = load_plantvillage(args.variant, cfg=cfg)
    train_x, train_y = dataset_to_arrays(train_ds, limit=args.limit)
    val_x, val_y = dataset_to_arrays(val_ds, limit=args.limit)
    if args.score_test:
        test_x, test_y = dataset_to_arrays(test_ds, limit=args.limit)
        score_baselines_on_test(train_x, train_y, val_x, val_y, test_x, test_y, list(class_names))
        return
    run_baselines(train_x, train_y, val_x, val_y, list(class_names), args.author)


if __name__ == "__main__":
    main()
