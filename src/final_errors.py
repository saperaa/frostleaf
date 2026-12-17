"""Error analysis of the final model on the test set and PlantDoc (#28).

Owner: Evaluation & Deployment Engineer.

Runs AFTER ``python -m src.final_eval`` and reads its saved predictions
(experiments/figures/final/predictions/<run_id>_<set>.npz). Nothing is
scored again; images are read only to draw them (and their Grad-CAM).

A sample counts as a *consistent error* when all final seeds predict the
same wrong class, so a single seed's noise does not decide what is
analysed. Errors are ranked by the mean probability the seeds give to that
wrong class (most confident first) and grouped by error type:

* ``class_absent_from_set``  the model picked a PlantVillage class the set
                             does not contain (e.g. a PlantDoc leaf called
                             Orange Haunglongbing, which PlantDoc lacks);
* ``wrong_crop``             predicted class belongs to another crop;
* ``healthy_vs_diseased``    right crop, but healthy <-> diseased mixed up;
* ``lookalike_disease``      right crop, wrong disease (EDA finding 5).

Outputs in experiments/figures/final/errors/ (CSVs go through Git LFS):
    errors_<set>.csv         every consistent error, with type, file and confidences
    error_types.csv          error count per type and set (consistent errors and per seed)
    worst_<set>.png          the k most confident consistent errors, with Grad-CAM of seed 42
    errors.md                tables for the PR and the report

Usage:
    python -m src.final_errors                         # final runs from experiments/log.csv
    python -m src.final_errors --runs <s42> <s43> <s44> --k 20 --no-gradcam
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from src.evaluate import crop_of, short_name
from src.final_eval import FINAL_DIR, RUNS_DIR, SET_TITLES

ERROR_TYPES = ("class_absent_from_set", "wrong_crop", "healthy_vs_diseased", "lookalike_disease")
TYPE_TITLES = {
    "class_absent_from_set": "predicted a class the set does not have",
    "wrong_crop": "wrong crop",
    "healthy_vs_diseased": "right crop, healthy vs diseased",
    "lookalike_disease": "right crop, look-alike disease",
}
ANALYSED_SETS = ("test", "plantdoc_crops", "plantdoc_full")


def error_type(true_name: str, pred_name: str, set_classes: set[str]) -> str:
    """Classify one mistake (see the module docstring for the four types)."""
    if pred_name not in set_classes:
        return "class_absent_from_set"
    if crop_of(true_name) != crop_of(pred_name):
        return "wrong_crop"
    if "healthy" in true_name.lower() or "healthy" in pred_name.lower():
        return "healthy_vs_diseased"
    return "lookalike_disease"


def load_predictions(run_ids: list[str], set_name: str, final_dir: str = FINAL_DIR):
    """``(y_true (N,), probs (S, N, K))`` from the saved predictions of the S runs."""
    y_true, probs = None, []
    for run_id in run_ids:
        data = np.load(os.path.join(final_dir, "predictions", f"{run_id}_{set_name}.npz"))
        if y_true is None:
            y_true = data["y_true"].astype(int)
        elif not np.array_equal(y_true, data["y_true"]):
            raise ValueError(f"{run_id}: {set_name} labels differ from the first run's (order changed?)")
        probs.append(data["y_prob"].astype(np.float32))
    return y_true, np.stack(probs)


def consistent_errors(y_true, probs, class_names: list[str], ids=None) -> pd.DataFrame:
    """Samples every run gets wrong with the SAME class, most confident first.

    Args:
        y_true: (N,) true labels.
        probs: (S, N, K) probabilities of S runs.
        class_names: the K class names.
        ids: optional (N,) identifiers (file names) to carry along.

    Returns:
        DataFrame with index (position in the set), id, true, predicted,
        true_name, predicted_name, type, confidence_mean (mean probability
        of the predicted class), true_prob_mean.
    """
    y_true = np.asarray(y_true).astype(int)
    preds = probs.argmax(axis=2)                       # (S, N)
    same = np.all(preds == preds[0], axis=0) & (preds[0] != y_true)
    idx = np.flatnonzero(same)
    pred = preds[0, idx]
    present = {class_names[k] for k in np.unique(y_true)}
    conf = probs[:, idx, pred].mean(axis=0)
    true_prob = probs[:, idx, y_true[idx]].mean(axis=0)
    table = pd.DataFrame({
        "index": idx,
        "id": (np.asarray(ids)[idx] if ids is not None else idx),
        "true": y_true[idx],
        "predicted": pred,
        "true_name": [class_names[k] for k in y_true[idx]],
        "predicted_name": [class_names[k] for k in pred],
        "confidence_mean": conf,
        "true_prob_mean": true_prob,
    })
    table.insert(6, "type", [error_type(t, p, present)
                             for t, p in zip(table["true_name"], table["predicted_name"])])
    return table.sort_values("confidence_mean", ascending=False, kind="stable").reset_index(drop=True)


def type_counts(set_name: str, y_true, probs, class_names: list[str], errors: pd.DataFrame) -> pd.DataFrame:
    """Errors per type: consistent errors, and every seed's own errors (mean ± std)."""
    present = {class_names[k] for k in np.unique(y_true)}
    per_seed = []
    for p in probs:
        pred = p.argmax(axis=1)
        wrong = np.flatnonzero(pred != y_true)
        kinds = pd.Series([error_type(class_names[y_true[i]], class_names[pred[i]], present) for i in wrong],
                          dtype=object)
        per_seed.append(kinds.value_counts())
    rows = []
    n = int(len(y_true))
    for kind in ERROR_TYPES:
        seeds = np.array([float(c.get(kind, 0)) for c in per_seed])
        rows.append({"set": set_name, "type": kind, "n_samples": n,
                     "consistent_errors": int((errors["type"] == kind).sum()),
                     "per_seed_mean": seeds.mean(),
                     "per_seed_std": seeds.std(ddof=1) if seeds.size > 1 else float("nan")})
    rows.append({"set": set_name, "type": "all", "n_samples": n,
                 "consistent_errors": int(len(errors)),
                 "per_seed_mean": float(np.mean([c.sum() for c in per_seed])),
                 "per_seed_std": float(np.std([c.sum() for c in per_seed], ddof=1)) if len(per_seed) > 1
                 else float("nan")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# File identifiers and images (same order as src.final_eval's pipelines)
# ---------------------------------------------------------------------------
def set_ids(set_name: str, class_names: list[str], cfg: dict) -> np.ndarray:
    """File identifier of every sample, in the order src.final_eval scored them."""
    if set_name == "test":
        from src.data import SPLITS_DIR, _rows_for_splits

        splits, _ = _rows_for_splits(cfg["data"]["variant"], SPLITS_DIR)
        meta = splits["test"].sort_values("file_hash", kind="stable").reset_index(drop=True)
        return meta["image_id"].to_numpy(str)
    from src.data import list_plantdoc_examples

    examples, _ = list_plantdoc_examples(class_names, mode=set_name.split("_")[1])
    return examples["rel_path"].to_numpy(str)


def set_dataset(set_name: str, class_names: list[str], cfg: dict):
    """The unshuffled pipeline src.final_eval scored (for drawing images only)."""
    from src.final_eval import load_eval_datasets

    return load_eval_datasets(cfg, class_names, [set_name])[set_name]


def draw_worst(set_name: str, errors: pd.DataFrame, dataset, path: str, model=None, k: int = 20) -> str | None:
    """Grid of the k most confident consistent errors, with Grad-CAM if a model is given."""
    from src.error_analysis import _cams, collect_images
    from src.evaluate import plot_image_grid

    top = errors.head(k)
    if top.empty:
        return None
    images = collect_images(dataset, top["index"])
    stack = np.stack([images[i] for i in top["index"]])
    cams = _cams(model, stack, top["predicted"].to_numpy())[0] if model is not None else None
    titles = [f"{TYPE_TITLES[t]}\ntrue: {short_name(tn)}\npred: {short_name(pn)} ({c:.0%})"
              for t, tn, pn, c in zip(top["type"], top["true_name"], top["predicted_name"],
                                      top["confidence_mean"])]
    what = " + Grad-CAM of seed 42" if model is not None else ""
    return plot_image_grid(stack, titles, path, cols=5, overlays=cams,
                           suptitle=f"{SET_TITLES[set_name]}: {len(top)} most confident errors made by "
                                    f"every seed{what}")


def errors_markdown(counts: pd.DataFrame, worst: dict[str, pd.DataFrame], n_runs: int) -> str:
    """Tables for the PR / report (numbers from error_types.csv and errors_<set>.csv)."""
    lines = ["# Error analysis of the final model (#28)", "",
             f"Consistent error = all {n_runs} seeds predict the same wrong class. Per-seed counts are "
             "mean ± std over the seeds. Source: `experiments/figures/final/errors/`.", "",
             "| set | error type | consistent errors | per seed |", "|---|---|---|---|"]
    for r in counts.itertuples(index=False):
        title = "**all**" if r.type == "all" else TYPE_TITLES[r.type]
        per_seed = f"{r.per_seed_mean:.1f}" + ("" if np.isnan(r.per_seed_std) else f" ± {r.per_seed_std:.1f}")
        lines.append(f"| {SET_TITLES[r.set]} | {title} | {r.consistent_errors} | {per_seed} |")
    for set_name, table in worst.items():
        if table.empty:
            continue
        lines += ["", f"Most confident errors, {SET_TITLES[set_name]} (`worst_{set_name}.png`):", "",
                  "| # | file | true | predicted | conf. | type |", "|---|---|---|---|---|---|"]
        for i, r in enumerate(table.itertuples(index=False), 1):
            lines.append(f"| {i} | `{r.id}` | {short_name(r.true_name)} | {short_name(r.predicted_name)} | "
                         f"{r.confidence_mean:.0%} | {TYPE_TITLES[r.type]} |")
    return "\n".join(lines) + "\n"


def analyze_errors(run_ids: list[str], *, sets=ANALYSED_SETS, final_dir: str = FINAL_DIR,
                   runs_dir: str = RUNS_DIR, k: int = 20, gradcam: bool = True,
                   ids: dict | None = None, datasets: dict | None = None, model=None,
                   builder=None) -> dict:
    """Write every output listed in the module docstring.

    Args:
        run_ids: the final runs (their predictions must exist in ``final_dir``).
        k: errors drawn and listed per set (the issue asks for at least 20 in total).
        gradcam: overlay Grad-CAM of the first run (seed 42) on the drawn images.
        ids, datasets, model: pass to skip loading (tests); ``datasets=False``
            skips the image grids.
    """
    from src.error_analysis import load_run_info, rebuild_model

    cfg, class_names = load_run_info(os.path.join(runs_dir, run_ids[0]))
    out_dir = os.path.join(final_dir, "errors")
    os.makedirs(out_dir, exist_ok=True)
    if gradcam and model is None and datasets is not False:
        model = rebuild_model(cfg, len(class_names),
                              os.path.join(runs_dir, run_ids[0], "model.weights.h5"), builder)
    if not gradcam:
        model = None

    counts, worst, paths = [], {}, {}
    for set_name in sets:
        if not os.path.isfile(os.path.join(final_dir, "predictions", f"{run_ids[0]}_{set_name}.npz")):
            print(f"{set_name}: no saved predictions, skipped")
            continue
        y_true, probs = load_predictions(run_ids, set_name, final_dir)
        names = (ids or {}).get(set_name)
        if names is None and ids is None:
            names = set_ids(set_name, class_names, cfg)
        if names is not None and len(names) != len(y_true):
            raise ValueError(f"{set_name}: {len(names)} file names for {len(y_true)} predictions")
        errors = consistent_errors(y_true, probs, class_names, names)
        paths[f"errors_{set_name}"] = os.path.join(out_dir, f"errors_{set_name}.csv")
        errors.round(4).to_csv(paths[f"errors_{set_name}"], index=False)
        counts.append(type_counts(set_name, y_true, probs, class_names, errors))
        worst[set_name] = errors.head(k)
        if datasets is not False:
            ds = (datasets or {}).get(set_name)
            if ds is None:
                ds = set_dataset(set_name, class_names, cfg)
            png = draw_worst(set_name, errors, ds, os.path.join(out_dir, f"worst_{set_name}.png"), model, k)
            if png:
                paths[f"worst_{set_name}"] = png
        print(f"{set_name}: {len(errors)} consistent errors of {len(y_true)}")

    table = pd.concat(counts, ignore_index=True) if counts else pd.DataFrame()
    paths["error_types"] = os.path.join(out_dir, "error_types.csv")
    table.round(2).to_csv(paths["error_types"], index=False)
    paths["errors_md"] = os.path.join(out_dir, "errors.md")
    with open(paths["errors_md"], "w", encoding="utf-8") as f:
        f.write(errors_markdown(table, worst, len(run_ids)))
    return {"counts": table, "worst": worst, "paths": paths}


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    from src.final_eval import final_run_ids

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=None, help="final run IDs (default: from the log)")
    parser.add_argument("--sets", nargs="+", default=list(ANALYSED_SETS), choices=ANALYSED_SETS)
    parser.add_argument("--k", type=int, default=20, help="errors drawn and listed per set")
    parser.add_argument("--no-gradcam", action="store_true", help="draw the images without Grad-CAM")
    args = parser.parse_args(argv)
    result = analyze_errors(args.runs or final_run_ids(), sets=args.sets, k=args.k,
                            gradcam=not args.no_gradcam)
    with open(result["paths"]["errors_md"], encoding="utf-8") as f:
        print(f.read())


if __name__ == "__main__":
    main()
