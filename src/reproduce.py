"""One command that reproduces the final model's test metrics (#30).

Two ways to reproduce, both checked against the committed numbers in
``experiments/figures/final/per_run.csv`` (written once by ``src.final_eval``):

* **From the weights (default, minutes on a GPU).** Loads the 3 final run
  folders (seeds 42, 43, 44) and scores the PlantVillage test split again.
  Missing weights are downloaded first when ``models/final/weights.json``
  gives a URL for the run (``{"<run_id>": "<url>"}``; Google Drive links
  need ``gdown``, which Colab has). The macro-F1 and accuracy of every run
  must match the committed ones to within ``--tol`` (default 0.001, which
  allows for a different GPU or TF build).
* **From scratch (``--retrain``, about 3 GPU-hours).** Trains
  ``configs/final.yaml`` with seeds 42, 43 and 44 and ``--deterministic`` into
  ``experiments/reproduce/runs/`` (the main log is not touched), then scores
  them. Training on other hardware is not bit-exact, so compare the
  mean ± std with ``--tol 0.01``.

Re-scoring here does not count as a second use of the test set: the model and
all its settings are already frozen, nothing is chosen from these numbers, and
the outputs go to ``experiments/reproduce/`` (git-ignored), never to
``experiments/figures/final/``.

Usage:
    python -m src.reproduce                      # final runs from experiments/log.csv
    python -m src.reproduce --runs <s42> <s43> <s44>
    python -m src.reproduce --plantdoc           # also PlantDoc crops and full photos
    python -m src.reproduce --retrain --tol 0.01
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

import pandas as pd

from src.config import PROJECT_ROOT
from src.final_eval import ALL_SETS, FINAL_DIR, FINAL_SEEDS, PLANTDOC_SETS, RUNS_DIR

OUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "reproduce")
WEIGHTS_MANIFEST = os.path.join(PROJECT_ROOT, "models", "final", "weights.json")
METRICS = ("macro_f1", "accuracy")


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------
def _download(url: str, path: str) -> None:
    """Fetch ``url`` to ``path`` (Google Drive through gdown, anything else directly)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if "drive.google.com" in url:
        import gdown

        gdown.download(url, path, quiet=False, fuzzy=True)
    else:
        urllib.request.urlretrieve(url, path)
    if not os.path.isfile(path):
        raise RuntimeError(f"download of {url} did not produce {path}")


def ensure_weights(run_ids, runs_dir: str = RUNS_DIR, manifest: str = WEIGHTS_MANIFEST,
                   download=_download) -> list[str]:
    """Make sure every run folder has its weights; download the missing ones.

    Returns:
        The run IDs whose weights were downloaded.

    Raises:
        FileNotFoundError: a run folder or its weights are missing and the
            manifest has no URL for it.
    """
    urls = {}
    if os.path.isfile(manifest):
        with open(manifest, encoding="utf-8") as f:
            urls = json.load(f)
    fetched = []
    for run_id in run_ids:
        run_dir = os.path.join(runs_dir, run_id)
        if not os.path.isfile(os.path.join(run_dir, "config.json")):
            raise FileNotFoundError(f"{run_dir}/config.json not found: the run folder is not in the repo")
        weights = os.path.join(run_dir, "model.weights.h5")
        if os.path.isfile(weights):
            continue
        if run_id not in urls:
            raise FileNotFoundError(
                f"{weights} is missing and {manifest} has no URL for {run_id}. "
                "Copy the weights from Drive or add the link to the manifest.")
        print(f"downloading the weights of {run_id}")
        download(urls[run_id], weights)
        fetched.append(run_id)
    return fetched


# ---------------------------------------------------------------------------
# Comparison with the committed numbers
# ---------------------------------------------------------------------------
def load_reference(final_dir: str = FINAL_DIR) -> pd.DataFrame:
    """The committed per-run results of #28.

    Reads ``per_run.csv`` when it is there; otherwise rebuilds the same table
    from ``summary.json``, which keeps every per-seed value in run order.
    """
    path = os.path.join(final_dir, "per_run.csv")
    if os.path.isfile(path):
        return pd.read_csv(path)
    summary_path = os.path.join(final_dir, "summary.json")
    if not os.path.isfile(summary_path):
        raise FileNotFoundError(f"{path} and {summary_path} not found: run the final evaluation "
                                "(#28) first")
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    runs = list(summary["runs"].items())  # run_id -> seed, in scoring order
    rows = []
    for set_name, part in summary["sets"].items():
        for i, (run_id, seed) in enumerate(runs):
            row = {"run_id": run_id, "seed": seed, "set": set_name,
                   "n_samples": part["n_samples"]}
            for m in METRICS:
                row[m] = part[m]["values"][i]
            rows.append(row)
    return pd.DataFrame(rows)


def compare(reference: pd.DataFrame, reproduced: pd.DataFrame, tol: float, *,
            by_seed: bool = False) -> pd.DataFrame:
    """One row per (run or seed, set, metric) with both values and pass/fail.

    Args:
        reference, reproduced: ``per_run.csv`` tables (run_id, seed, set, metrics).
        tol: largest allowed absolute difference.
        by_seed: match rows on the seed instead of the run ID (``--retrain``
            makes new run IDs), and also compare the mean over the seeds.
    """
    key = "seed" if by_seed else "run_id"
    merged = reference.merge(reproduced, on=[key, "set"], suffixes=("_ref", "_new"))
    if merged.empty:
        raise ValueError("no run/set in common between the committed and the reproduced results")
    rows = []
    for r in merged.itertuples(index=False):
        for m in METRICS:
            ref, new = getattr(r, f"{m}_ref"), getattr(r, f"{m}_new")
            rows.append({key: getattr(r, key), "set": r.set, "metric": m,
                         "committed": ref, "reproduced": new, "diff": new - ref})
    if by_seed:
        for name, part in merged.groupby("set"):
            for m in METRICS:
                ref, new = part[f"{m}_ref"].mean(), part[f"{m}_new"].mean()
                rows.append({key: "mean", "set": name, "metric": m,
                             "committed": ref, "reproduced": new, "diff": new - ref})
    out = pd.DataFrame(rows)
    out["ok"] = out["diff"].abs() <= tol
    return out


def report(table: pd.DataFrame, tol: float) -> str:
    """The comparison as Markdown."""
    key = table.columns[0]
    lines = [f"| {key} | set | metric | committed | reproduced | diff | within {tol:g} |",
             "|---|---|---|---|---|---|---|"]
    for r in table.itertuples(index=False):
        lines.append(f"| {r[0]} | {r.set} | {r.metric} | {r.committed:.4f} | {r.reproduced:.4f} | "
                     f"{r.diff:+.4f} | {'yes' if r.ok else 'NO'} |")
    verdict = "REPRODUCED" if table["ok"].all() else "NOT REPRODUCED"
    return "\n".join(lines) + f"\n\n{verdict}: {int(table['ok'].sum())}/{len(table)} within {tol:g}\n"


# ---------------------------------------------------------------------------
# The two paths
# ---------------------------------------------------------------------------
def retrain(out_dir: str = OUT_DIR, seeds=FINAL_SEEDS, author: str = "reproduce") -> list[str]:
    """Train configs/final.yaml once per seed, deterministically, outside the main log."""
    import tensorflow as tf

    from src.config import load_config
    from src.train import run

    tf.config.experimental.enable_op_determinism()
    runs_dir = os.path.join(out_dir, "runs")
    run_ids = []
    for seed in seeds:
        cfg = load_config("final.yaml")
        cfg["seed"] = seed
        result = run(cfg, author=author, config_file="final.yaml",
                     log_csv=os.path.join(out_dir, "log.csv"),
                     curves_dir=os.path.join(out_dir, "curves"), runs_dir=runs_dir)
        run_ids.append(result["run_id"])
    return run_ids


def reproduce(run_ids=None, *, retrain_models: bool = False, plantdoc: bool = False,
              tol: float = 1e-3, out_dir: str = OUT_DIR, runs_dir: str = RUNS_DIR,
              final_dir: str = FINAL_DIR, score=None) -> tuple[pd.DataFrame, str]:
    """Score the final model again and compare with the committed results.

    ``score`` overrides ``src.final_eval.score_final`` (tests).

    Returns:
        ``(comparison table, Markdown report)``; the report is also written to
        ``<out_dir>/reproduce.md``.
    """
    from src.final_eval import final_run_ids, require_frozen_config, score_final

    require_frozen_config()
    reference = load_reference(final_dir)
    if retrain_models:
        run_ids = retrain(out_dir)
        runs_dir = os.path.join(out_dir, "runs")
    else:
        run_ids = run_ids or final_run_ids()
        ensure_weights(run_ids, runs_dir)
    sets = [s for s in ALL_SETS if plantdoc or s not in PLANTDOC_SETS]
    score = score or score_final
    score_dir = os.path.join(out_dir, "scores")
    score(run_ids, sets=sets, runs_dir=runs_dir, out_dir=score_dir, allow_rescore=True)
    reproduced = pd.read_csv(os.path.join(score_dir, "per_run.csv"))
    table = compare(reference, reproduced, tol, by_seed=retrain_models)
    text = report(table, tol)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "reproduce.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return table, text


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; exit code 1 when a number is not reproduced."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=None,
                        help="final run IDs (default: found in experiments/log.csv)")
    parser.add_argument("--retrain", action="store_true",
                        help="train the 3 seeds again instead of loading the weights")
    parser.add_argument("--plantdoc", action="store_true", help="also score the PlantDoc sets")
    parser.add_argument("--tol", type=float, default=None,
                        help="allowed absolute difference (default 0.001, or 0.01 with --retrain)")
    args = parser.parse_args(argv)

    tol = args.tol if args.tol is not None else (0.01 if args.retrain else 1e-3)
    table, text = reproduce(args.runs, retrain_models=args.retrain, plantdoc=args.plantdoc, tol=tol)
    print(text)
    return 0 if table["ok"].all() else 1


if __name__ == "__main__":
    sys.exit(main())
