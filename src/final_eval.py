"""Final scoring (#28): the 3 final seeds, once on the PlantVillage test split and on PlantDoc.

Owner: Evaluation & Deployment Engineer.

Phase 4 rules this module enforces:
* **Configuration frozen first.** It refuses to run until configs/final.yaml
  exists (written by step 1 of #26), and checks that the scored runs share
  one configuration except for the seed.
* **The test set is used once.** After a successful scoring the run IDs are
  recorded in ``<out>/scored.json``; scoring the same runs again is refused
  unless ``--allow-rescore`` is passed (and the PR must then say why). Every
  prediction is saved (``predictions/<run_id>_<set>.npz``), so tables and
  figures are rebuilt from files, never by touching the test set again.
* **3 seeds, mean ± std.** Every number is given per seed and as mean ±
  sample standard deviation (ddof = 1) over the seeds.

Evaluation sets:
* ``test``            the PlantVillage official test split (38 classes);
* ``test_shared``     the same predictions restricted to the PlantVillage
                      classes that PlantDoc also has (no extra pass);
* ``plantdoc_crops``  each annotated PlantDoc leaf, cut out with its box
                      (the main field set, see report/plantdoc_image_survey.md);
* ``plantdoc_full``   whole PlantDoc photos (2,186 usable photos expected).
Exclusions in data/plantdoc_exclude.csv are applied by src.data.

Lab-to-field gap = PlantVillage macro-F1 minus PlantDoc macro-F1, per seed,
then mean ± std. The fair version compares ``test_shared`` with PlantDoc,
because PlantDoc only covers some classes.

Outputs in experiments/figures/final/ (CSVs go through Git LFS):
    summary.json, summary.md            every headline number, mean ± std
    per_class_recall.csv                class x set: recall per seed, mean, std
    per_run.csv                         one row per (run, set)
    confusion_matrix_<set>.png          summed over the seeds, row-normalised
    <run_id>/<set>_metrics.json         full src.evaluate.evaluate output per run
    predictions/<run_id>_<set>.npz      y_true, y_prob (float32)
    scored.json                         the guard described above

Usage:
    python -m src.final_eval --runs <id_s42> <id_s43> <id_s44>
    python -m src.final_eval                  # the final runs found in experiments/log.csv
    python -m src.final_eval --smoke --runs <id>   # pipeline check on 256 VALIDATION images,
                                                   # PlantDoc only counted, nothing recorded
"""

from __future__ import annotations

import argparse
import copy
import json
import os

import numpy as np
import pandas as pd

from src.config import CONFIG_DIR, PROJECT_ROOT
from src.evaluate import evaluate, plot_confusion_matrix, short_name

RUNS_DIR = os.path.join(PROJECT_ROOT, "experiments", "runs")
LOG_CSV = os.path.join(PROJECT_ROOT, "experiments", "log.csv")
FINAL_DIR = os.path.join(PROJECT_ROOT, "experiments", "figures", "final")
SMOKE_DIR = os.path.join(PROJECT_ROOT, "experiments", "figures", "final_smoke")
FINAL_CONFIG = os.path.join(CONFIG_DIR, "final.yaml")
FINAL_SEEDS = (42, 43, 44)
PLANTDOC_SETS = ("plantdoc_crops", "plantdoc_full")
ALL_SETS = ("test", "test_shared") + PLANTDOC_SETS
SET_TITLES = {
    "test": "PlantVillage test",
    "test_shared": "PlantVillage test, PlantDoc classes only",
    "plantdoc_crops": "PlantDoc leaf crops",
    "plantdoc_full": "PlantDoc full photos",
}


# ---------------------------------------------------------------------------
# Which runs, and are they allowed to touch the test set?
# ---------------------------------------------------------------------------
def require_frozen_config(path: str = FINAL_CONFIG) -> None:
    """Raise unless configs/final.yaml exists (the configuration is frozen)."""
    if not os.path.isfile(path):
        raise RuntimeError(
            f"{path} does not exist: the final configuration is not frozen yet (#26 step 1). "
            "The test set may only be used after it.")


def final_config_files(path: str = FINAL_CONFIG) -> set[str]:
    """``final.yaml`` plus the config it inherits (the step-1 winner, run as seed 42)."""
    import yaml

    with open(path, encoding="utf-8") as f:
        parent = (yaml.safe_load(f) or {}).get("inherit")
    return {"final.yaml"} | ({os.path.basename(parent)} if parent else set())


def final_run_ids(log_csv: str = LOG_CSV, config_path: str = FINAL_CONFIG,
                  seeds=FINAL_SEEDS) -> list[str]:
    """The final run of each seed, read from experiments/log.csv.

    A row qualifies when its ``config_file`` is final.yaml or the config
    final.yaml inherits, its seed is one of ``seeds``, and it is a full run
    (no "capped", "fraction" or "limited" in its notes). The latest such row
    per seed wins.

    Raises:
        RuntimeError: if a seed has no qualifying row.
    """
    log = pd.read_csv(log_csv, dtype={"notes": str})
    notes = log["notes"].fillna("")
    full = ~notes.str.contains("capped|fraction|limited", regex=True)
    ok = log[log["config_file"].isin(final_config_files(config_path)) & full]
    ids, missing = [], []
    for seed in seeds:
        rows = ok[pd.to_numeric(ok["seed"], errors="coerce") == seed]
        if rows.empty:
            missing.append(seed)
        else:
            ids.append(str(rows.sort_values("run_id")["run_id"].iloc[-1]))
    if missing:
        raise RuntimeError(f"no final run in {log_csv} for seed(s) {missing}; "
                           "pass --runs explicitly or finish #26 first")
    return ids


def check_same_config(cfgs: dict[str, dict]) -> None:
    """Raise if the runs differ in anything but ``seed``."""
    def strip(cfg):
        out = copy.deepcopy(cfg)
        out.pop("seed", None)
        return json.dumps(out, sort_keys=True)

    reference = None
    for run_id, cfg in cfgs.items():
        if reference is None:
            reference = (run_id, strip(cfg))
        elif strip(cfg) != reference[1]:
            raise ValueError(f"{run_id} and {reference[0]} have different configurations "
                             "(only the seed may differ between the final runs)")


def check_not_scored(run_ids, sets, out_dir: str, allow_rescore: bool = False) -> None:
    """Refuse to score the test set or PlantDoc again for runs already scored."""
    path = os.path.join(out_dir, "scored.json")
    if allow_rescore or not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        done = json.load(f)
    again = sorted(set(run_ids) & set(done.get("run_ids", [])))
    if again and set(sets) & set(done.get("sets", [])):
        raise RuntimeError(
            f"{again} were already scored on {done['sets']} ({path}). The test set is used once: "
            "rebuild tables from the saved predictions, or pass --allow-rescore and say why in the PR.")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def shared_class_indices(class_names: list[str], class_map_path: str | None = None) -> list[int]:
    """Indices of the PlantVillage classes that PlantDoc also has (data/plantdoc_class_map.csv)."""
    from src.data import PLANTDOC_CLASS_MAP

    mapped = set(pd.read_csv(class_map_path or PLANTDOC_CLASS_MAP)["plantvillage_class"])
    return [i for i, name in enumerate(class_names) if name in mapped]


def _eval_cfg(cfg: dict) -> dict:
    """The run's config with the decoded-image cache off (scoring never iterates train)."""
    out = copy.deepcopy(cfg)
    out["data"]["cache"] = False
    return out


def load_eval_datasets(cfg: dict, class_names: list[str], sets, *, smoke: bool = False) -> dict:
    """Build the evaluation pipelines once (they do not depend on the seed).

    With ``smoke`` the "test" pipeline is the first 256 VALIDATION images, so
    the test split stays untouched.
    """
    from src.data import load_plantdoc_shared_classes, load_plantvillage

    cfg = _eval_cfg(cfg)
    out = {}
    if "test" in sets or "test_shared" in sets:
        _train_unused, val_ds, test_ds, names = load_plantvillage(cfg["data"]["variant"], cfg)
        if names != class_names:
            raise ValueError("class order of the data does not match the runs' val_metrics.json")
        out["test"] = (val_ds.unbatch().take(256).batch(int(cfg["train"]["batch_size"]))
                       if smoke else test_ds)
    for name in PLANTDOC_SETS:
        if name in sets:
            ds, _mapping = load_plantdoc_shared_classes(class_names, mode=name.split("_")[1], cfg=cfg)
            out[name] = ds
    return out


def count_dataset(ds) -> dict[int, int]:
    """Images per label in a batched (image, label) dataset (labels only are read)."""
    counts: dict[int, int] = {}
    for _, labels in ds:
        for y in np.asarray(labels).astype(int):
            counts[int(y)] = counts.get(int(y), 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def restrict(y_true, y_prob, keep: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Keep the samples whose TRUE class is in ``keep``; all K columns stay.

    The model still chooses among all classes, so predicting a class PlantDoc
    does not have counts as a mistake, as it does on PlantDoc itself.
    """
    y_true = np.asarray(y_true).astype(int)
    mask = np.isin(y_true, keep)
    return y_true[mask], np.asarray(y_prob)[mask]


def _json_safe(value):
    """NumPy -> plain JSON (NaN -> null)."""
    from src.train import _json_safe as safe

    return safe(value)


def score_run(run_id: str, model, datasets: dict, class_names: list[str], sets,
              shared: list[int], out_dir: str) -> dict[str, dict]:
    """Score one model on every requested set; save metrics and predictions.

    Returns:
        ``{set name: evaluate(...) result}``.
    """
    from src.train import predict_with_labels

    preds = {}
    for name, ds in datasets.items():
        preds[name] = predict_with_labels(model, ds)
    if "test_shared" in sets and "test" in preds:
        preds["test_shared"] = restrict(*preds["test"], shared)

    run_dir = os.path.join(out_dir, run_id)
    pred_dir = os.path.join(out_dir, "predictions")
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    results = {}
    for name in [s for s in ALL_SETS if s in sets and s in preds]:
        y_true, y_prob = preds[name]
        metrics = evaluate(y_true, y_prob, class_names)
        results[name] = metrics
        np.savez_compressed(os.path.join(pred_dir, f"{run_id}_{name}.npz"),
                            y_true=y_true.astype(np.int16), y_prob=y_prob.astype(np.float32))
        with open(os.path.join(run_dir, f"{name}_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(_json_safe(metrics), f, indent=2)
        print(f"{run_id} {name:15s} n={metrics['n_samples']:6d}  macro-F1 {metrics['macro_f1']:.4f}  "
              f"accuracy {metrics['accuracy']:.4f}")
    return results


def mean_std(values) -> dict:
    """``{"mean", "std", "n", "values"}``; std is the sample std (ddof=1), NaN for one value."""
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], dtype=np.float64)
    return {"mean": float(v.mean()) if v.size else float("nan"),
            "std": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
            "n": int(v.size), "values": [float(x) for x in v]}


def lab_to_field_gaps(results: dict[str, dict[str, dict]]) -> dict[str, dict]:
    """Per-seed macro-F1 gaps between PlantVillage and each PlantDoc set, as mean ± std.

    Keys like ``test - plantdoc_crops`` (all 38 classes in the lab number) and
    ``test_shared - plantdoc_crops`` (the fair comparison, same classes).
    """
    gaps = {}
    for lab in ("test", "test_shared"):
        for field in PLANTDOC_SETS:
            per_run = [r[lab]["macro_f1"] - r[field]["macro_f1"]
                       for r in results.values() if lab in r and field in r]
            if per_run:
                gaps[f"{lab} - {field}"] = mean_std(per_run)
    return gaps


def aggregate(results: dict[str, dict[str, dict]], class_names: list[str], seeds: dict[str, int]) -> dict:
    """Combine per-run results into the summary (mean ± std over the seeds)."""
    sets = [s for s in ALL_SETS if any(s in r for r in results.values())]
    summary = {"runs": {run_id: seeds.get(run_id) for run_id in results}, "sets": {},
               "std": "sample standard deviation over seeds (ddof=1)"}
    for name in sets:
        rows = [r[name] for r in results.values() if name in r]
        summary["sets"][name] = {
            "title": SET_TITLES[name],
            "n_samples": rows[0]["n_samples"],
            "n_classes_present": len(class_names) - len(rows[0]["absent_classes"]),
            "macro_f1": mean_std([r["macro_f1"] for r in rows]),
            "accuracy": mean_std([r["accuracy"] for r in rows]),
            "roc_auc_macro": mean_std([r["roc_auc_macro"] for r in rows]),
        }
    summary["lab_to_field_gap_macro_f1"] = lab_to_field_gaps(results)
    return summary


def per_class_recall_table(results: dict[str, dict[str, dict]], class_names: list[str]) -> pd.DataFrame:
    """One row per (class, set): support and recall per run, mean and std."""
    rows = []
    run_ids = list(results)
    for name in ALL_SETS:
        if not any(name in r for r in results.values()):
            continue
        for cls in class_names:
            recalls = {run: results[run][name]["per_class"][cls]["recall"]
                       for run in run_ids if name in results[run]}
            support = next(results[run][name]["per_class"][cls]["support"]
                           for run in run_ids if name in results[run])
            if support == 0:
                continue
            stats = mean_std(list(recalls.values()))
            rows.append({"set": name, "class": cls, "support": support,
                         **{f"recall_{run}": v for run, v in recalls.items()},
                         "recall_mean": stats["mean"], "recall_std": stats["std"]})
    return pd.DataFrame(rows)


def _fmt(stats: dict, digits: int = 4) -> str:
    """``0.9712 ± 0.0021`` (or just the mean for one seed)."""
    if np.isnan(stats["mean"]):
        return "n/a"
    if np.isnan(stats["std"]):
        return f"{stats['mean']:.{digits}f}"
    return f"{stats['mean']:.{digits}f} ± {stats['std']:.{digits}f}"


def summary_markdown(summary: dict, recall: pd.DataFrame, *, smoke: bool = False) -> str:
    """The summary as Markdown, ready for the PR and report/ (numbers from summary.json)."""
    runs = ", ".join(f"`{r}` (seed {s})" for r, s in summary["runs"].items())
    lines = [
        "# Final evaluation (#28)" + (" — SMOKE CHECK on validation, not a result" if smoke else ""),
        "",
        f"Runs: {runs}. Mean ± sample std over the seeds. Built by `python -m src.final_eval`; "
        "source: `experiments/figures/final/summary.json`.",
        "",
        "| set | images | classes | macro-F1 | accuracy | macro ROC-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in summary["sets"].items():
        title = s["title"].replace("test", "validation (smoke)") if smoke else s["title"]
        lines.append(f"| {title} | {s['n_samples']:,} | {s['n_classes_present']} | "
                     f"{_fmt(s['macro_f1'])} | {_fmt(s['accuracy'])} | {_fmt(s['roc_auc_macro'])} |")
    if summary["lab_to_field_gap_macro_f1"]:
        lines += ["", "Lab-to-field gap (macro-F1, PlantVillage minus PlantDoc, per seed):", "",
                  "| comparison | gap |", "|---|---|"]
        for key, stats in summary["lab_to_field_gap_macro_f1"].items():
            lab, field = key.split(" - ")
            lines.append(f"| {SET_TITLES[lab]} vs {SET_TITLES[field]} | {_fmt(stats)} |")
    for name in ("test", "plantdoc_crops"):
        part = recall[recall["set"] == name] if len(recall) else recall
        if len(part):
            worst = part.sort_values("recall_mean").head(8)
            lines += ["", f"Lowest recall, {SET_TITLES[name]}:", "",
                      "| class | images | recall |", "|---|---|---|"]
            for r in worst.itertuples(index=False):
                lines.append(f"| {short_name(r[1])} | {r.support} | "
                             f"{_fmt({'mean': r.recall_mean, 'std': r.recall_std}, 3)} |")
    return "\n".join(lines) + "\n"


def score_final(run_ids: list[str], *, sets=ALL_SETS, runs_dir: str = RUNS_DIR,
                out_dir: str = FINAL_DIR, models: dict | None = None, datasets: dict | None = None,
                builder=None, allow_rescore: bool = False, smoke: bool = False,
                config_path: str = FINAL_CONFIG, class_map_path: str | None = None) -> dict:
    """Score the final runs and write every output listed in the module docstring.

    Args:
        run_ids: run folders under ``runs_dir`` (one per seed).
        sets: evaluation sets to score (subset of ALL_SETS).
        models, datasets: pass to skip loading (tests): ``{run_id: model}``
            and ``{"test": ds, "plantdoc_crops": ds, ...}``.
        builder: model builder override (tests).
        allow_rescore: bypass the scored-once guard.
        smoke: validation instead of test, PlantDoc only counted, nothing
            recorded in scored.json; writes to ``out_dir`` as given.

    Returns:
        The summary dict (also saved as summary.json) plus ``paths``.
    """
    from src.error_analysis import load_run_info, rebuild_model

    sets = [s for s in ALL_SETS if s in sets]
    if not smoke:
        require_frozen_config(config_path)
        check_not_scored(run_ids, sets, out_dir, allow_rescore)
    infos = {r: load_run_info(os.path.join(runs_dir, r)) for r in run_ids}
    cfgs = {r: info[0] for r, info in infos.items()}
    check_same_config(cfgs)
    class_names = infos[run_ids[0]][1]
    if any(info[1] != class_names for info in infos.values()):
        raise ValueError("the runs disagree on the class order")
    shared = shared_class_indices(class_names, class_map_path)

    score_sets = [s for s in sets if not (smoke and s in PLANTDOC_SETS)]
    if datasets is None:
        datasets = load_eval_datasets(cfgs[run_ids[0]], class_names, sets, smoke=smoke)
    if smoke:  # PlantDoc labels are not looked at by predictions: only count images per class
        for name in PLANTDOC_SETS:
            if name in datasets:
                counts = count_dataset(datasets.pop(name))
                print(f"{name}: {sum(counts.values())} images in {len(counts)} classes")
    needed = set(score_sets) | ({"test"} if "test_shared" in score_sets else set())
    datasets = {k: v for k, v in datasets.items() if k in needed}

    results = {}
    for run_id in run_ids:
        model = (models or {}).get(run_id)
        if model is None:
            weights = os.path.join(runs_dir, run_id, "model.weights.h5")
            model = rebuild_model(cfgs[run_id], len(class_names), weights, builder)
        results[run_id] = score_run(run_id, model, datasets, class_names, score_sets, shared, out_dir)

    seeds = {r: int(cfgs[r]["seed"]) for r in run_ids}
    summary = aggregate(results, class_names, seeds)
    recall = per_class_recall_table(results, class_names)
    paths = {}
    os.makedirs(out_dir, exist_ok=True)
    paths["summary_json"] = os.path.join(out_dir, "summary.json")
    with open(paths["summary_json"], "w", encoding="utf-8") as f:
        json.dump(_json_safe(summary), f, indent=2)
    paths["summary_md"] = os.path.join(out_dir, "summary.md")
    with open(paths["summary_md"], "w", encoding="utf-8") as f:
        f.write(summary_markdown(summary, recall, smoke=smoke))
    paths["per_class_recall"] = os.path.join(out_dir, "per_class_recall.csv")
    recall.round(4).to_csv(paths["per_class_recall"], index=False)
    per_run = pd.DataFrame([
        {"run_id": r, "seed": seeds[r], "set": name, "n_samples": m["n_samples"],
         "macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "roc_auc_macro": m["roc_auc_macro"]}
        for r, by_set in results.items() for name, m in by_set.items()])
    paths["per_run"] = os.path.join(out_dir, "per_run.csv")
    per_run.round(4).to_csv(paths["per_run"], index=False)
    for name in summary["sets"]:
        pooled = sum(np.asarray(results[r][name]["confusion_matrix"]) for r in run_ids)
        paths[f"confusion_matrix_{name}"] = plot_confusion_matrix(
            pooled, class_names, os.path.join(out_dir, f"confusion_matrix_{name}.png"))
    if not smoke:
        with open(os.path.join(out_dir, "scored.json"), "w", encoding="utf-8") as f:
            json.dump({"run_ids": list(run_ids), "sets": score_sets}, f, indent=2)
    print(f"final evaluation written to {out_dir}")
    return {**summary, "paths": paths}


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=None,
                        help="final run IDs (default: found in experiments/log.csv)")
    parser.add_argument("--sets", nargs="+", default=list(ALL_SETS), choices=ALL_SETS)
    parser.add_argument("--smoke", action="store_true",
                        help="pipeline check on 256 validation images; test split untouched")
    parser.add_argument("--allow-rescore", action="store_true",
                        help="score runs that scored.json says were already scored")
    args = parser.parse_args(argv)

    run_ids = args.runs or final_run_ids()
    out_dir = SMOKE_DIR if args.smoke else FINAL_DIR
    summary = score_final(run_ids, sets=args.sets, out_dir=out_dir,
                          allow_rescore=args.allow_rescore, smoke=args.smoke)
    with open(summary["paths"]["summary_md"], encoding="utf-8") as f:
        print(f.read())


if __name__ == "__main__":
    main()
