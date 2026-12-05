"""Training entry point: one config in, one logged run out.

Owners: Tech Lead (entry point) and Experimentation Engineer (logging, curves).

Usage:
    python -m src.train --config model_a.yaml --author mohamed
    python -m src.train --config abl_precision_bf16_rtn.yaml --seed 43 --author homd

    # 1-epoch smoke run on 5% of the training images and 512 validation images
    python -m src.train --config model_a.yaml --author mohamed \\
        --epochs 1 --train-fraction 0.05 --val-limit 512 --no-log

What one run does:
1. load the config (``inherit:`` resolved) and fix every random seed;
2. build the train and validation datasets (src.data) - the test split is
   loaded by load_plantvillage but never used here;
3. build the model named in ``model.name`` (src.models) and compile it with
   the configured optimizer, learning rate and precision mode;
4. train with EarlyStopping on val_loss (best weights restored) and, when
   ``data.class_weights`` is true, inverse-frequency class weights;
5. score the restored model on VALIDATION with src.evaluate.evaluate;
6. append one row to experiments/log.csv, save the learning curves to
   experiments/curves/<run_id>.png, and save the metrics, history, confusion
   matrix and weights to experiments/runs/<run_id>/ (weights are git-ignored).

Precision modes (``precision.mode``):
* ``fp32``      - plain float32 training;
* ``mixed``     - Keras ``mixed_bfloat16`` policy: bf16 compute, fp32 weights;
* ``bf16_rtn``  - fp32 compute, weights stored in bf16 (round to nearest);
* ``bf16_sr``   - as bf16_rtn with stochastic rounding.
``mixed`` is a Keras policy, not a weight-storage mode, so the model is built
as a PrecisionModel in fp32 under that policy.

Contract with src/models.py: each ``build_model_*(cfg, num_classes)`` returns
an uncompiled PrecisionModel whose precision, weight_decay and decay_mode come
from ``cfg["precision"]`` (for ``mixed`` this module passes ``fp32``).
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
import time
from typing import Callable

import numpy as np

from src.config import PROJECT_ROOT, load_config
from src.evaluate import evaluate, plot_confusion_matrix
from src.experiment_log import CURVES_DIR, LOG_CSV, append_run, history_to_row, make_run_id, save_curves

RUNS_DIR = os.path.join(PROJECT_ROOT, "experiments", "runs")

OPTIMIZERS = ("sgd", "sgd_momentum", "adam")
PRECISION_CHOICES = ("fp32", "mixed", "bf16_rtn", "bf16_sr")
MODEL_SHORT_NAMES = {
    "model_a_scratch": "modelA",
    "model_b_frozen": "modelB",
    "model_c_finetune": "modelC",
}


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def set_seeds(seed: int) -> None:
    """Seed Python, NumPy, TensorFlow and Keras in one call."""
    import keras

    keras.utils.set_random_seed(int(seed))


def build_optimizer(name: str, lr: float):
    """Return a Keras optimizer with no built-in weight decay.

    Weight decay is applied by PrecisionModel so its placement (fused or
    separate) is controlled by the config.

    Args:
        name: ``sgd``, ``sgd_momentum`` (momentum 0.9) or ``adam``.
        lr: learning rate.
    """
    import keras

    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=lr)
    if name == "sgd_momentum":
        return keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=lr)
    raise ValueError(f"train.optimizer must be one of {OPTIMIZERS}, got {name!r}")


def model_builders() -> dict[str, Callable]:
    """Map ``model.name`` values to their builders in src.models."""
    from src import models

    return {
        "model_a_scratch": models.build_model_a_scratch,
        "model_b_frozen": models.build_model_b_frozen,
        "model_c_finetune": models.build_model_c_finetune,
    }


def config_for_model(cfg: dict) -> dict:
    """Return a copy of ``cfg`` with ``precision.mode`` as PrecisionModel accepts it.

    ``mixed`` becomes ``fp32``: the bf16 compute comes from the Keras policy
    set in ``apply_precision_policy``, while weights stay fp32.
    """
    mode = cfg["precision"]["mode"]
    if mode not in PRECISION_CHOICES:
        raise ValueError(f"precision.mode must be one of {PRECISION_CHOICES}, got {mode!r}")
    out = copy.deepcopy(cfg)
    if mode == "mixed":
        out["precision"]["mode"] = "fp32"
    return out


def apply_precision_policy(mode: str) -> None:
    """Set the global Keras dtype policy for this run (call before building)."""
    import keras

    keras.mixed_precision.set_global_policy("mixed_bfloat16" if mode == "mixed" else "float32")


def change_name(config_file: str) -> str:
    """Short name for the one factor a config changes, used in the run ID.

    ``base.yaml`` and ``model_*.yaml`` are reference runs (``ref``); an
    ablation ``abl_<factor>_<value>.yaml`` becomes ``<factor>_<value>``.
    """
    stem = os.path.splitext(os.path.basename(config_file))[0]
    if stem.startswith("abl_"):
        return stem[len("abl_"):]
    return "ref"


def take_fraction(dataset, fraction: float, n_examples: int, batch_size: int):
    """Keep the first ``fraction`` of a batched dataset's batches (at least one).

    Meant for smoke runs. The training set is shuffled each epoch, so the kept
    images can differ between epochs; a fixed low-data subset belongs in
    src/data.py.
    """
    if fraction >= 1.0:
        return dataset
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"train fraction must be in (0, 1], got {fraction}")
    n_batches = max(1, math.ceil(n_examples * fraction / batch_size))
    return dataset.take(n_batches)


def predict_with_labels(model, dataset) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over a batched (image, label) dataset.

    Returns:
        (true labels of shape (N,), probabilities of shape (N, K) as float32).
    """
    labels, probs = [], []
    for x, y in dataset:
        probs.append(np.asarray(model(x, training=False), dtype=np.float32))
        labels.append(np.asarray(y))
    return np.concatenate(labels).astype(np.int64), np.concatenate(probs)


def _json_safe(value):
    """Turn NumPy values and NaN into plain JSON (NaN becomes null)."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def run(
    cfg: dict,
    *,
    author: str,
    config_file: str,
    data: tuple | None = None,
    builder: Callable | None = None,
    train_fraction: float | None = None,
    val_limit: int | None = None,
    epochs_cap: int | None = None,
    log_csv: str | None = LOG_CSV,
    curves_dir: str = CURVES_DIR,
    runs_dir: str = RUNS_DIR,
    save_weights: bool = True,
    verbose: int = 2,
) -> dict:
    """Train and validate one model as described by ``cfg``.

    Args:
        cfg: merged config (see configs/base.yaml); ``cfg["seed"]`` is used.
        author: name written in the log.
        config_file: config path, recorded in the log and used for the run ID.
        data: ``(train_ds, val_ds, class_names, train_labels)``; loaded from
            src.data when None (tests pass small in-memory datasets).
        builder: ``builder(cfg, num_classes) -> PrecisionModel``; looked up
            from ``model.name`` when None.
        train_fraction: overrides ``data.train_fraction_used`` (smoke runs).
        val_limit: score only the first N validation images (smoke runs).
        epochs_cap: the ``--epochs`` override, if any; recorded in the log
            notes so a capped run is not mistaken for a full-budget one.
        log_csv: experiment log to append to; None skips logging (no row,
            curves are still saved).
        curves_dir, runs_dir: output folders.
        save_weights: write ``model.weights.h5`` to the run folder.
        verbose: Keras ``fit`` verbosity.

    Returns:
        Summary dict: run_id, val_macro_f1, val_accuracy, epochs_run, the log
        row and the output paths.
    """
    import keras

    seed = int(cfg["seed"])
    mode = cfg["precision"]["mode"]
    set_seeds(seed)
    apply_precision_policy(mode)
    try:
        # ---- data
        if data is None:
            from src.data import load_plantvillage, load_split_tables

            train_ds, val_ds, _test_unused, class_names = load_plantvillage(
                cfg["data"]["variant"], cfg)
            name_to_index = {n: i for i, n in enumerate(class_names)}
            train_labels = load_split_tables()["train"]["label"].map(name_to_index).to_numpy()
        else:
            train_ds, val_ds, class_names, train_labels = data
        num_classes = len(class_names)
        batch_size = int(cfg["train"]["batch_size"])

        fraction = float(train_fraction if train_fraction is not None
                         else cfg["data"].get("train_fraction_used", 1.0))
        train_ds = take_fraction(train_ds, fraction, len(train_labels), batch_size)
        if val_limit is not None:
            val_ds = val_ds.unbatch().take(int(val_limit)).batch(batch_size)

        class_weight = None
        if cfg["data"].get("class_weights"):
            from src.data import compute_class_weights

            class_weight = compute_class_weights(train_labels)

        # ---- model
        builder = builder or model_builders()[cfg["model"]["name"]]
        model = builder(config_for_model(cfg), num_classes)
        model.compile(
            optimizer=build_optimizer(cfg["train"]["optimizer"], float(cfg["train"]["lr"])),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        if mode in ("bf16_rtn", "bf16_sr"):
            model.quantize_weights()  # start from bf16-representable weights

        # ---- train
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(cfg["train"]["early_stopping_patience"]),
            restore_best_weights=True,
        )
        start = time.perf_counter()
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=int(cfg["train"]["epochs"]),
            class_weight=class_weight,
            callbacks=[early_stop],
            verbose=verbose,
        ).history
        train_time = time.perf_counter() - start

        # ---- validate (best weights already restored by EarlyStopping)
        y_true, y_prob = predict_with_labels(model, val_ds)
        metrics = evaluate(y_true, y_prob, class_names)
    finally:
        apply_precision_policy("fp32")  # never leak a mixed policy into the next run

    # ---- record
    model_short = MODEL_SHORT_NAMES.get(cfg["model"]["name"], cfg["model"]["name"])
    run_id = make_run_id(model_short, change_name(config_file), seed)
    run_dir = os.path.join(runs_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    augmentation = cfg["data"].get("augmentation") or []
    row = {
        "run_id": run_id,
        "date": dt.date.today().isoformat(),
        "author": author,
        "model": cfg["model"]["name"],
        "precision": mode,
        "optimizer": cfg["train"]["optimizer"],
        "lr": cfg["train"]["lr"],
        "batch_size": batch_size,
        "weight_decay": cfg["precision"].get("weight_decay", 0.0),
        "decay_mode": cfg["precision"].get("decay_mode", "fused"),
        "augmentation": "+".join(augmentation) if augmentation else "none",
        "class_weights": "balanced" if class_weight else "none",
        "seed": seed,
        "train_time_s": round(train_time, 1),
        "params": int(model.count_params()),
        "val_macro_f1": round(metrics["macro_f1"], 4),
        "config_file": os.path.basename(config_file),
    }
    row.update(history_to_row(history))
    notes = [row.get("notes", "")]
    if epochs_cap is not None:
        notes.append(f"epochs capped at {epochs_cap}")
    if fraction < 1.0:
        notes.append(f"train fraction {fraction}")
    if val_limit is not None:
        notes.append(f"val limited to {val_limit}")
    row["notes"] = "; ".join(n for n in notes if n)
    for key in ("train_loss", "val_loss", "mean_freeze_rate", "mean_update_ratio"):
        if key in row:
            row[key] = round(float(row[key]), 6)

    curves_path = save_curves(history, run_id, out_dir=curves_dir)
    cm_path = plot_confusion_matrix(
        metrics["confusion_matrix"], class_names, os.path.join(run_dir, "val_confusion_matrix.png"))
    with open(os.path.join(run_dir, "val_metrics.json"), "w") as f:
        json.dump(_json_safe({k: v for k, v in metrics.items() if k != "confusion_matrix"}),
                  f, indent=2)
    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(_json_safe(history), f, indent=2)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    weights_path = None
    if save_weights:
        weights_path = os.path.join(run_dir, "model.weights.h5")
        model.save_weights(weights_path)
    if log_csv is not None:
        append_run(row, path=log_csv)

    print(f"{run_id}: val macro-F1 {metrics['macro_f1']:.4f}, "
          f"val accuracy {metrics['accuracy']:.4f}, {row['epochs_run']} epochs, {train_time:.0f}s")
    return {
        "run_id": run_id,
        "val_macro_f1": float(metrics["macro_f1"]),
        "val_accuracy": float(metrics["accuracy"]),
        "epochs_run": int(row["epochs_run"]),
        "row": row,
        "model": model,
        "paths": {"curves": curves_path, "confusion_matrix": cm_path,
                  "run_dir": run_dir, "weights": weights_path},
    }


def main() -> None:
    """Parse arguments and run one training job."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="config file, relative to configs/")
    parser.add_argument("--author", required=True)
    parser.add_argument("--seed", type=int, default=None, help="overrides the config's seed")
    parser.add_argument("--epochs", type=int, default=None, help="overrides train.epochs")
    parser.add_argument("--train-fraction", type=float, default=None,
                        help="use this share of the training batches (smoke runs)")
    parser.add_argument("--val-limit", type=int, default=None,
                        help="score only the first N validation images (smoke runs)")
    parser.add_argument("--no-log", action="store_true",
                        help="don't append to experiments/log.csv (smoke runs)")
    parser.add_argument("--deterministic", action="store_true",
                        help="bit-exact reruns (TF op determinism); slower on GPU, "
                             "use for the final seeded runs")
    args = parser.parse_args()

    if args.deterministic:
        import tensorflow as tf

        tf.config.experimental.enable_op_determinism()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    run(cfg, author=args.author, config_file=args.config,
        train_fraction=args.train_fraction, val_limit=args.val_limit,
        epochs_cap=args.epochs, log_csv=None if args.no_log else LOG_CSV)


if __name__ == "__main__":
    main()
