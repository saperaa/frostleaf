"""Compare two trained runs side by side (Phase 3 ablations #21 and #22).

Owner: Data Engineer.

Every run written by src/train.py has a folder experiments/runs/<run_id>/
with ``val_metrics.json`` (from src.evaluate.evaluate) and ``history.json``
(the Keras history). This module reads two such folders and reports what an
ablation on the data side needs:

* macro-F1 first, accuracy second, for both runs;
* per-class recall for all classes, ordered by the number of TRAINING images,
  with the k smallest classes (default 5) called out, which is what the
  class-imbalance ablation (#21) is about;
* the train/validation gap at the best epoch (lowest val_loss, the weights
  EarlyStopping restores), which is what the augmentation ablation (#22) is
  about: less augmentation should mean a larger gap (more overfitting).

Usage:
    python -m src.compare_runs \\
        --a 20261210-1100-modelC-ref-s42 --label-a "class weights on" \\
        --b 20261210-1400-modelC-classweights_off-s42 --label-b "class weights off" \\
        --name classweights

Outputs go to experiments/figures/ablations/<name>/: ``per_class_recall.csv``,
``per_class_recall.png``, ``curves.png`` and ``summary.md`` (paste-ready for
the PR). Only validation results are read; the test set is never touched.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.config import PROJECT_ROOT

RUNS_DIR = os.path.join(PROJECT_ROOT, "experiments", "runs")
ABLATIONS_DIR = os.path.join(PROJECT_ROOT, "experiments", "figures", "ablations")
TRAIN_SPLIT_CSV = os.path.join(PROJECT_ROOT, "data", "splits", "train.csv")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def resolve_run_dir(run: str, runs_dir: str = RUNS_DIR) -> str:
    """Accept a run ID or a path to a run folder and return the folder path."""
    path = run if os.path.isdir(run) else os.path.join(runs_dir, run)
    if not os.path.isfile(os.path.join(path, "val_metrics.json")):
        raise FileNotFoundError(f"no val_metrics.json in {path!r}; is {run!r} a finished run?")
    return path


def load_run(run_dir: str) -> tuple[dict, dict]:
    """Return ``(val_metrics, history)`` of one run folder written by src.train."""
    with open(os.path.join(run_dir, "val_metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    with open(os.path.join(run_dir, "history.json"), encoding="utf-8") as f:
        history = json.load(f)
    return metrics, history


def train_class_counts(path: str = TRAIN_SPLIT_CSV) -> dict[str, int]:
    """Number of TRAINING images per class, from the committed split table."""
    counts = pd.read_csv(path, usecols=["label"])["label"].value_counts()
    return {str(k): int(v) for k, v in counts.items()}


def smallest_classes(train_counts: dict[str, int], k: int = 5) -> list[str]:
    """The k classes with the fewest training images (ties broken by name)."""
    return [name for name, _ in sorted(train_counts.items(), key=lambda kv: (kv[1], kv[0]))[:k]]


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
def recall_table(metrics_a: dict, metrics_b: dict, train_counts: dict[str, int],
                 k_smallest: int = 5) -> pd.DataFrame:
    """Per-class validation recall of two runs, smallest training classes first.

    Args:
        metrics_a, metrics_b: ``val_metrics.json`` contents of runs A and B.
        train_counts: training images per class (``train_class_counts``).
        k_smallest: how many of the smallest classes to flag.

    Returns:
        One row per class with ``train_count``, ``val_support``, ``recall_a``,
        ``recall_b``, ``delta`` (= B - A) and ``smallest`` (bool), sorted by
        ``train_count`` ascending.
    """
    names = list(metrics_a["per_class"])
    if set(names) != set(metrics_b["per_class"]):
        raise ValueError("the two runs have different class lists")
    small = set(smallest_classes({n: train_counts.get(n, 0) for n in names}, k_smallest))
    rows = []
    for name in names:
        a, b = metrics_a["per_class"][name], metrics_b["per_class"][name]
        ra = np.nan if a["recall"] is None else float(a["recall"])
        rb = np.nan if b["recall"] is None else float(b["recall"])
        rows.append({
            "class": name,
            "train_count": int(train_counts.get(name, 0)),
            "val_support": int(a["support"]),
            "recall_a": ra,
            "recall_b": rb,
            "delta": rb - ra,
            "smallest": name in small,
        })
    table = pd.DataFrame(rows)
    return table.sort_values(["train_count", "class"], kind="stable").reset_index(drop=True)


def gap_at_best_epoch(history: dict) -> dict:
    """Train/validation gap at the epoch EarlyStopping restores (lowest val_loss).

    Returns:
        ``best_epoch`` (1-based), ``epochs_run``, ``train_loss``, ``val_loss``,
        ``loss_gap`` (= val - train) and, when accuracy was tracked,
        ``train_accuracy``, ``val_accuracy`` and ``accuracy_gap`` (= train - val).
        A larger gap means more overfitting.
    """
    val_loss = np.asarray(history["val_loss"], dtype=float)
    best = int(np.nanargmin(val_loss))
    out = {
        "best_epoch": best + 1,
        "epochs_run": int(val_loss.size),
        "train_loss": float(history["loss"][best]),
        "val_loss": float(val_loss[best]),
    }
    out["loss_gap"] = out["val_loss"] - out["train_loss"]
    if "accuracy" in history and "val_accuracy" in history:
        out["train_accuracy"] = float(history["accuracy"][best])
        out["val_accuracy"] = float(history["val_accuracy"][best])
        out["accuracy_gap"] = out["train_accuracy"] - out["val_accuracy"]
    return out


def compare(metrics_a: dict, history_a: dict, metrics_b: dict, history_b: dict,
            train_counts: dict[str, int], k_smallest: int = 5) -> dict:
    """Everything the PR needs for one A-vs-B ablation, as plain numbers.

    Returns:
        ``{"a": {...}, "b": {...}, "table": DataFrame}`` where each side has
        ``macro_f1``, ``accuracy``, ``small_mean_recall`` (mean recall over
        the k smallest classes), ``min_recall`` / ``min_recall_class`` and the
        ``gap_at_best_epoch`` fields.
    """
    table = recall_table(metrics_a, metrics_b, train_counts, k_smallest)
    sides = {}
    for key, metrics, history in (("a", metrics_a, history_a), ("b", metrics_b, history_b)):
        recalls = table[f"recall_{key}"]
        worst = int(recalls.idxmin())
        sides[key] = {
            "macro_f1": float(metrics["macro_f1"]),
            "accuracy": float(metrics["accuracy"]),
            "small_mean_recall": float(recalls[table["smallest"]].mean()),
            "min_recall": float(recalls.iloc[worst]),
            "min_recall_class": str(table["class"].iloc[worst]),
            **gap_at_best_epoch(history),
        }
    return {"a": sides["a"], "b": sides["b"], "table": table}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _short(name: str) -> str:
    """``Tomato___Early_blight`` -> ``Tomato: Early blight`` for plot labels."""
    plant, _, disease = name.partition("___")
    return f"{plant.replace('_', ' ')}: {disease.replace('_', ' ')}" if disease else name


def plot_recall(table: pd.DataFrame, label_a: str, label_b: str, path: str) -> str:
    """Horizontal grouped bars of per-class recall; the smallest classes are bold."""
    n = len(table)
    fig = Figure(figsize=(9, max(4.0, 0.28 * n + 1.5)))
    ax = fig.subplots()
    y = np.arange(n)
    ax.barh(y - 0.2, table["recall_a"], height=0.4, label=label_a, color="#4C78A8")
    ax.barh(y + 0.2, table["recall_b"], height=0.4, label=label_b, color="#F58518")
    ax.set_yticks(y)
    labels = [f"{_short(c)} ({t})" for c, t in zip(table["class"], table["train_count"])]
    ax.set_yticklabels(labels, fontsize=7)
    for tick, small in zip(ax.get_yticklabels(), table["smallest"]):
        if small:
            tick.set_fontweight("bold")
    ax.invert_yaxis()  # smallest training class at the top
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("validation recall")
    ax.set_title("Per-class recall (training images in brackets; bold = smallest classes)", fontsize=9)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def plot_curves(history_a: dict, history_b: dict, label_a: str, label_b: str, path: str) -> str:
    """Loss and accuracy of both runs on one figure (solid = train, dashed = val)."""
    fig = Figure(figsize=(10, 4))
    axes = fig.subplots(1, 2)
    for (metric, title), ax in zip((("loss", "loss"), ("accuracy", "accuracy")), axes):
        for history, label, color in ((history_a, label_a, "#4C78A8"), (history_b, label_b, "#F58518")):
            if metric not in history:
                continue
            epochs = np.arange(1, len(history[metric]) + 1)
            ax.plot(epochs, history[metric], color=color, label=f"{label} train")
            if f"val_{metric}" in history:
                ax.plot(epochs, history[f"val_{metric}"], color=color, linestyle="--",
                        label=f"{label} val")
        ax.set_xlabel("epoch")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def summary_markdown(result: dict, run_a: str, run_b: str, label_a: str, label_b: str) -> str:
    """A short Markdown summary with the numbers, ready to paste into the PR."""
    a, b, table = result["a"], result["b"], result["table"]

    def row(name, key, fmt="{:.4f}"):
        va, vb = a.get(key), b.get(key)
        if va is None or vb is None:
            return None
        delta = vb - va if isinstance(va, (int, float)) else ""
        delta = ("{:+.4f}".format(delta) if isinstance(delta, float) else
                 ("{:+d}".format(delta) if isinstance(delta, int) else ""))
        return f"| {name} | {fmt.format(va)} | {fmt.format(vb)} | {delta} |"

    lines = [
        f"| | {label_a} | {label_b} | B - A |",
        "|---|---|---|---|",
        row("**val macro-F1**", "macro_f1"),
        row("val accuracy", "accuracy"),
        row(f"mean recall, {int(table['smallest'].sum())} smallest classes", "small_mean_recall"),
        row("lowest per-class recall", "min_recall"),
        row("best epoch (lowest val_loss)", "best_epoch", "{:d}"),
        row("epochs run", "epochs_run", "{:d}"),
        row("loss gap at best epoch (val - train)", "loss_gap"),
        row("accuracy gap at best epoch (train - val)", "accuracy_gap"),
    ]
    lines = [line for line in lines if line]
    lines += [
        "",
        f"Lowest-recall class: A = {_short(a['min_recall_class'])}, B = {_short(b['min_recall_class'])}.",
        "",
        "Smallest training classes:",
        "",
        "| class | train images | val images | recall A | recall B | B - A |",
        "|---|---|---|---|---|---|",
    ]
    for r in table[table["smallest"]].itertuples():
        lines.append(f"| {_short(r[1])} | {r.train_count} | {r.val_support} | "
                     f"{r.recall_a:.3f} | {r.recall_b:.3f} | {r.delta:+.3f} |")
    lines += ["", f"A = `{run_a}`, B = `{run_b}` (validation set only)."]
    return "\n".join(lines) + "\n"


def write_report(run_a: str, run_b: str, label_a: str, label_b: str, name: str,
                 *, runs_dir: str = RUNS_DIR, out_root: str = ABLATIONS_DIR,
                 train_counts: dict[str, int] | None = None, k_smallest: int = 5) -> dict:
    """Load two runs, compare them and save the CSV, the two figures and summary.md.

    Returns:
        The ``compare`` result plus ``paths`` to the written files.
    """
    dir_a, dir_b = resolve_run_dir(run_a, runs_dir), resolve_run_dir(run_b, runs_dir)
    metrics_a, history_a = load_run(dir_a)
    metrics_b, history_b = load_run(dir_b)
    counts = train_counts if train_counts is not None else train_class_counts()
    result = compare(metrics_a, history_a, metrics_b, history_b, counts, k_smallest)

    out_dir = os.path.join(out_root, name)
    os.makedirs(out_dir, exist_ok=True)
    id_a, id_b = os.path.basename(os.path.normpath(dir_a)), os.path.basename(os.path.normpath(dir_b))
    paths = {
        "table": os.path.join(out_dir, "per_class_recall.csv"),
        "recall_plot": plot_recall(result["table"], label_a, label_b,
                                   os.path.join(out_dir, "per_class_recall.png")),
        "curves": plot_curves(history_a, history_b, label_a, label_b,
                              os.path.join(out_dir, "curves.png")),
        "summary": os.path.join(out_dir, "summary.md"),
    }
    result["table"].round(4).to_csv(paths["table"], index=False)
    with open(paths["summary"], "w", encoding="utf-8") as f:
        f.write(summary_markdown(result, id_a, id_b, label_a, label_b))
    result["paths"] = paths
    return result


def main() -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="run ID or run folder of the reference run")
    parser.add_argument("--b", required=True, help="run ID or run folder of the ablation run")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    parser.add_argument("--name", required=True, help="output folder under experiments/figures/ablations/")
    parser.add_argument("--k-smallest", type=int, default=5)
    args = parser.parse_args()
    result = write_report(args.a, args.b, args.label_a, args.label_b, args.name,
                          k_smallest=args.k_smallest)
    with open(result["paths"]["summary"], encoding="utf-8") as f:
        print(f.read())
    print("saved:", ", ".join(result["paths"].values()))


if __name__ == "__main__":
    main()
