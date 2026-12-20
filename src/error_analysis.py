"""Error analysis of trained runs: confusion matrix, ROC, failures, Grad-CAM (#25).

Owner: Evaluation & Deployment Engineer.

For each run trained by src/train.py (folder experiments/runs/<run_id>/ with
``config.json``, ``val_metrics.json`` and ``model.weights.h5``) this rebuilds
the model from its config, loads the weights, scores the VALIDATION set again
and saves to experiments/figures/<run_id>/:

* ``confusion_matrix.png``   row-normalised (diagonal = recall);
* ``roc_curves.png``         one-vs-rest ROC, the 5 lowest-AUC classes in colour;
* ``top_confusions.csv``     the 15 largest confusions, flagged same-crop or not;
* ``worst_predictions.csv`` / ``.png``  the 20 most confidently wrong images;
* ``gradcam.png``            Grad-CAM on 8 images: 4 correct, 4 wrong;
* ``gradcam_corn_common_rust.png``  Grad-CAM on 8 Corn Common rust images;
* ``background_attention.csv``  share of Grad-CAM mass on the background for a
  fixed sample of validation images plus every Corn Common rust image;
* ``summary.json`` / ``summary.md``  the numbers above in one place.

With several runs it also writes experiments/figures/background_attention_by_model.csv
and .md, which answer "does Model A look at the background more than Models B and C?"
(the shortcut risk from EDA finding 6).

The test set and PlantDoc are never touched (Phase 4, #28).

Usage:
    python -m src.error_analysis --runs <run_id> [<run_id> ...]
    python -m src.error_analysis --all            # every run folder that has weights
    python -m src.error_analysis --runs <run_id> --val-limit 512   # quick check
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.evaluate import (
    background_attention,
    evaluate,
    grad_cam,
    gradcam_model,
    leaf_mask,
    most_confused_pairs,
    plot_confusion_matrix,
    plot_image_grid,
    plot_roc_curves,
    short_name,
    worst_from_arrays,
)

RUNS_DIR = os.path.join(PROJECT_ROOT, "experiments", "runs")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "experiments", "figures")
CORN_RUST = "Corn_(maize)___Common_rust_"
MODEL_NAMES = {"model_a_scratch": "Model A", "model_b_frozen": "Model B", "model_c_finetune": "Model C"}


# ---------------------------------------------------------------------------
# Loading a run
# ---------------------------------------------------------------------------
def load_run_info(run_dir: str) -> tuple[dict, list[str]]:
    """Return ``(config, class_names)`` of a run folder written by src.train."""
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(run_dir, "val_metrics.json"), encoding="utf-8") as f:
        class_names = list(json.load(f)["per_class"])  # saved in class-index order
    return cfg, class_names


def rebuild_model(cfg: dict, num_classes: int, weights_path: str, builder=None):
    """Build the run's model exactly as src.train did and load its weights."""
    from src.train import apply_precision_policy, config_for_model, model_builders

    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"{weights_path} not found. Weights are git-ignored: copy the run folder "
            "from the Drive of whoever trained it (experiments/runs/<run_id>/model.weights.h5).")
    apply_precision_policy(cfg["precision"]["mode"])
    try:
        builder = builder or model_builders()[cfg["model"]["name"]]
        build_cfg = config_for_model(cfg)
        # The run's own weights are loaded next, so Model C's starting point
        # (model.init_from, Model B's weights) is not needed and may not exist here.
        build_cfg["model"].pop("init_from", None)
        # Same reason: do not download the ImageNet weights only to overwrite them,
        # so a saved model also loads without an internet connection.
        build_cfg["model"]["weights"] = None
        model = builder(build_cfg, num_classes)
        model.load_weights(weights_path)
    finally:
        apply_precision_policy("fp32")
    return model


def load_val_dataset(cfg: dict):
    """The validation pipeline of the run's config (fixed order, never augmented)."""
    from src.data import load_plantvillage

    _, val_ds, _test_unused, class_names = load_plantvillage(cfg["data"]["variant"], cfg)
    return val_ds, class_names


def collect_images(dataset, indices) -> dict[int, np.ndarray]:
    """Images at the given positions of an unshuffled batched dataset."""
    wanted = set(int(i) for i in indices)
    out: dict[int, np.ndarray] = {}
    offset = 0
    for images, _ in dataset:
        n = int(images.shape[0])
        for i in range(n):
            if offset + i in wanted:
                out[offset + i] = np.asarray(images[i], dtype=np.float32)
        offset += n
        if len(out) == len(wanted):
            break
    return out


def _cams(model, images: np.ndarray, classes, batch_size: int = 32):
    """Grad-CAM for many images in batches, sharing one gradient model."""
    grad_model, layer = gradcam_model(model)
    parts = [grad_cam(model, images[i:i + batch_size], classes[i:i + batch_size], grad_model=grad_model)
             for i in range(0, len(images), batch_size)]
    return (np.concatenate(parts) if parts else np.zeros((0,) + images.shape[1:3])), layer


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def pick_gradcam_examples(y_true, y_prob, n_correct: int = 4, n_wrong: int = 4,
                          seed: int = 42) -> tuple[list[int], list[int]]:
    """Indices for the Grad-CAM figure: random correct ones and the most confident mistakes.

    Correct images are drawn at random (seeded) from different classes when
    possible, so the figure is not four images of one easy class.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_prob).argmax(axis=1)
    rng = np.random.default_rng(seed)
    correct = np.flatnonzero(y_pred == y_true)
    picked: list[int] = []
    for i in rng.permutation(correct):
        if len(picked) == n_correct:
            break
        if y_true[i] not in {y_true[j] for j in picked}:
            picked.append(int(i))
    for i in rng.permutation(correct):  # fewer classes than n_correct: fill up
        if len(picked) == n_correct:
            break
        if int(i) not in picked:
            picked.append(int(i))
    wrong = worst_from_arrays(y_true, y_prob, k=n_wrong)["index"].tolist()
    return picked, [int(i) for i in wrong]


def analyze_run(run: str, *, runs_dir: str = RUNS_DIR, figures_dir: str = FIGURES_DIR,
                model=None, val_ds=None, builder=None, val_limit: int | None = None,
                k_worst: int = 20, n_attention: int = 256, seed: int = 42) -> dict:
    """Write every error-analysis figure and table for one trained run.

    Args:
        run: run ID (folder under ``runs_dir``) or a path to a run folder.
        model, val_ds: pass both to skip rebuilding/loading (tests).
        builder: model builder override, as in src.train.run.
        val_limit: analyse only the first N validation images (quick check).
        k_worst: number of worst predictions to keep (report needs >= 20).
        n_attention: validation images sampled (seeded) for background attention.

    Returns:
        The summary dict (also saved as summary.json) plus ``paths``.
    """
    run_dir = run if os.path.isdir(run) else os.path.join(runs_dir, run)
    run_id = os.path.basename(os.path.normpath(run_dir))
    cfg, class_names = load_run_info(run_dir)
    if model is None:
        model = rebuild_model(cfg, len(class_names), os.path.join(run_dir, "model.weights.h5"), builder)
    if val_ds is None:
        val_ds, loaded_names = load_val_dataset(cfg)
        if loaded_names != class_names:
            raise ValueError("class order of the data does not match the run's val_metrics.json")
    if val_limit is not None:
        val_ds = val_ds.unbatch().take(int(val_limit)).batch(int(cfg["train"]["batch_size"]))

    from src.train import predict_with_labels

    out_dir = os.path.join(figures_dir, run_id)
    os.makedirs(out_dir, exist_ok=True)
    paths: dict[str, str] = {}

    # ---- pass 1: predictions and the metrics figures
    y_true, y_prob = predict_with_labels(model, val_ds)
    y_pred = y_prob.argmax(axis=1)
    metrics = evaluate(y_true, y_prob, class_names)
    paths["confusion_matrix"] = plot_confusion_matrix(
        metrics["confusion_matrix"], class_names, os.path.join(out_dir, "confusion_matrix.png"))
    paths["roc_curves"] = plot_roc_curves(y_true, y_prob, class_names,
                                          os.path.join(out_dir, "roc_curves.png"))
    confusions = most_confused_pairs(metrics["confusion_matrix"], class_names, top=15)
    paths["top_confusions"] = os.path.join(out_dir, "top_confusions.csv")
    confusions.round(4).to_csv(paths["top_confusions"], index=False)

    worst = worst_from_arrays(y_true, y_prob, k=k_worst)
    worst.insert(2, "true_name", [class_names[i] for i in worst["true"]])
    worst.insert(4, "predicted_name", [class_names[i] for i in worst["predicted"]])
    paths["worst_predictions"] = os.path.join(out_dir, "worst_predictions.csv")
    worst.round(4).to_csv(paths["worst_predictions"], index=False)

    # ---- choose the images that need pixels
    correct_idx, wrong_idx = pick_gradcam_examples(y_true, y_prob, seed=seed)
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(len(y_true), size=min(n_attention, len(y_true)), replace=False))
    corn_index = class_names.index(CORN_RUST) if CORN_RUST in class_names else None
    corn_idx = np.flatnonzero(y_true == corn_index) if corn_index is not None else np.array([], int)
    attention_idx = np.union1d(sample, corn_idx).astype(int)
    needed = set(worst["index"]) | set(correct_idx) | set(wrong_idx) | set(attention_idx)

    # ---- pass 2: pixels for those images only
    images = collect_images(val_ds, needed)

    if len(worst):
        paths["worst_predictions_png"] = plot_image_grid(
            [images[i] for i in worst["index"]],
            [f"true: {short_name(class_names[t])}\npred: {short_name(class_names[p])} ({c:.0%})"
             for t, p, c in zip(worst["true"], worst["predicted"], worst["confidence"])],
            os.path.join(out_dir, "worst_predictions.png"), cols=5,
            suptitle=f"{run_id}: {len(worst)} most confident mistakes (validation)")

    # Grad-CAM, 4 correct + 4 wrong, explaining the PREDICTED class
    grid_idx = correct_idx + wrong_idx
    grid_images = np.stack([images[i] for i in grid_idx])
    grid_cams, layer = _cams(model, grid_images, y_pred[grid_idx])
    grid_masks = leaf_mask(grid_images)
    grid_bg = background_attention(grid_cams, grid_masks)
    titles = [f"{'correct' if i in correct_idx else 'WRONG'}: {short_name(class_names[y_pred[i]])} "
              f"({y_prob[i, y_pred[i]]:.0%})\ntrue: {short_name(class_names[y_true[i]])}\n"
              f"background ratio {r:.2f}" for i, r in zip(grid_idx, grid_bg["ratio"])]
    paths["gradcam"] = plot_image_grid(
        grid_images, titles, os.path.join(out_dir, "gradcam.png"), cols=4, overlays=grid_cams,
        suptitle=f"{run_id}: Grad-CAM of the predicted class at '{layer}' (top: 4 correct, bottom: 4 wrong)")

    # Background attention over the fixed sample + every Corn Common rust image
    att_images = np.stack([images[i] for i in attention_idx])
    att_cams, _ = _cams(model, att_images, y_pred[attention_idx])
    att = background_attention(att_cams, leaf_mask(att_images))
    att.insert(0, "index", attention_idx)
    att.insert(1, "true_name", [class_names[i] for i in y_true[attention_idx]])
    att.insert(2, "correct", y_pred[attention_idx] == y_true[attention_idx])
    att.insert(3, "in_random_sample", np.isin(attention_idx, sample))
    paths["background_attention"] = os.path.join(out_dir, "background_attention.csv")
    att.round(4).to_csv(paths["background_attention"], index=False)

    if corn_idx.size:
        show = [int(i) for i in corn_idx[:8]]
        pos = [int(np.flatnonzero(attention_idx == i)[0]) for i in show]
        paths["gradcam_corn"] = plot_image_grid(
            att_images[pos],
            [f"pred: {short_name(class_names[y_pred[i]])} ({y_prob[i, y_pred[i]]:.0%})\n"
             f"background ratio {att['ratio'].iloc[p]:.2f}" for i, p in zip(show, pos)],
            os.path.join(out_dir, "gradcam_corn_common_rust.png"), cols=4, overlays=att_cams[pos],
            suptitle=f"{run_id}: Grad-CAM on Corn Common rust (validation)")

    sampled = att[att["in_random_sample"]]
    corn = att[att["true_name"] == CORN_RUST]
    summary = {
        "run_id": run_id,
        "model": cfg["model"]["name"],
        "precision": cfg["precision"]["mode"],
        "n_val": int(y_true.size),
        "val_macro_f1": round(metrics["macro_f1"], 4),
        "val_accuracy": round(metrics["accuracy"], 4),
        "roc_auc_macro": round(metrics["roc_auc_macro"], 4),
        "n_errors": int(np.sum(y_pred != y_true)),
        "same_crop_error_share": (round(float(
            np.sum([metrics["confusion_matrix"][i, j]
                    for i in range(len(class_names)) for j in range(len(class_names))
                    if i != j and class_names[i].split("___")[0] == class_names[j].split("___")[0]])
            / max(1, int(np.sum(y_pred != y_true)))), 4)),
        "gradcam_layer": layer,
        "background_ratio_mean": _round(sampled["ratio"].mean()),
        "background_share_mean": _round(sampled["background_share"].mean()),
        "background_area_mean": _round(sampled["background_area"].mean()),
        "corn_rust_n": int(len(corn)),
        "corn_rust_recall": _round(metrics["per_class"].get(CORN_RUST, {}).get("recall", float("nan"))),
        "corn_rust_background_ratio_mean": _round(corn["ratio"].mean()) if len(corn) else None,
        "lowest_recall": sorted(
            ((n, round(v["recall"], 4)) for n, v in metrics["per_class"].items() if v["support"] > 0),
            key=lambda kv: kv[1])[:5],
    }
    paths["summary_json"] = os.path.join(out_dir, "summary.json")
    with open(paths["summary_json"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    paths["summary_md"] = os.path.join(out_dir, "summary.md")
    with open(paths["summary_md"], "w", encoding="utf-8") as f:
        f.write(summary_markdown(summary, confusions))
    print(f"{run_id}: figures in {out_dir}")
    return {**summary, "paths": paths}


def _round(value, digits: int = 4):
    """Round a float for JSON, turning NaN into None."""
    value = float(value)
    return None if np.isnan(value) else round(value, digits)


def summary_markdown(summary: dict, confusions: pd.DataFrame) -> str:
    """Per-run Markdown summary, ready to paste into the PR or the report."""
    def fmt(v):
        return "n/a" if v is None else v

    lines = [
        f"# Error analysis: `{summary['run_id']}`",
        "",
        f"{MODEL_NAMES.get(summary['model'], summary['model'])}, {summary['precision']}, "
        f"{summary['n_val']} validation images.",
        "",
        "| metric | value |",
        "|---|---|",
        f"| **val macro-F1** | {summary['val_macro_f1']} |",
        f"| val accuracy | {summary['val_accuracy']} |",
        f"| macro ROC-AUC | {summary['roc_auc_macro']} |",
        f"| errors | {summary['n_errors']} |",
        f"| errors between diseases of the same crop | {summary['same_crop_error_share']:.0%} |",
        f"| Grad-CAM background ratio (mean, random sample) | {fmt(summary['background_ratio_mean'])} |",
        f"| Corn Common rust: recall | {fmt(summary['corn_rust_recall'])} |",
        f"| Corn Common rust: Grad-CAM background ratio | {fmt(summary['corn_rust_background_ratio_mean'])} |",
        "",
        "Background ratio = share of Grad-CAM mass on background pixels / share of the image that is "
        "background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.",
        "",
        "Lowest recall: " + ", ".join(f"{short_name(n)} {r:.3f}" for n, r in summary["lowest_recall"]),
        "",
        "Largest confusions:",
        "",
        "| true | predicted | count | share of true | same crop |",
        "|---|---|---|---|---|",
    ]
    for r in confusions.head(10).itertuples(index=False):
        lines.append(f"| {short_name(r.true)} | {short_name(r.predicted)} | {r.count} | "
                     f"{r.share_of_true:.1%} | {'yes' if r.same_crop else 'no'} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Across runs
# ---------------------------------------------------------------------------
def compare_background(summaries: list[dict], figures_dir: str = FIGURES_DIR) -> pd.DataFrame:
    """One row per analysed run: does the model look at the background?

    Saves background_attention_by_model.csv and .md in ``figures_dir``.
    """
    keys = ["run_id", "model", "precision", "val_macro_f1", "background_ratio_mean",
            "background_share_mean", "corn_rust_recall", "corn_rust_background_ratio_mean"]
    table = pd.DataFrame([{k: s.get(k) for k in keys} for s in summaries], columns=keys)
    table = table.sort_values(["model", "run_id"]).reset_index(drop=True)
    os.makedirs(figures_dir, exist_ok=True)
    table.to_csv(os.path.join(figures_dir, "background_attention_by_model.csv"), index=False)
    lines = [
        "| run | model | precision | val macro-F1 | background ratio | Corn rust recall | Corn rust background ratio |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples(index=False):
        lines.append(f"| `{r.run_id}` | {MODEL_NAMES.get(r.model, r.model)} | {r.precision} | "
                     f"{r.val_macro_f1} | {r.background_ratio_mean} | {r.corn_rust_recall} | "
                     f"{r.corn_rust_background_ratio_mean} |")
    with open(os.path.join(figures_dir, "background_attention_by_model.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return table


def runs_with_weights(runs_dir: str = RUNS_DIR) -> list[str]:
    """Run IDs under ``runs_dir`` whose folder holds trained weights."""
    if not os.path.isdir(runs_dir):
        return []
    return sorted(r for r in os.listdir(runs_dir)
                  if os.path.isfile(os.path.join(runs_dir, r, "model.weights.h5")))


def main() -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--runs", nargs="+", help="run IDs or run folders")
    group.add_argument("--all", action="store_true", help="every run folder that has weights")
    parser.add_argument("--val-limit", type=int, default=None,
                        help="analyse only the first N validation images (quick check)")
    args = parser.parse_args()

    runs = runs_with_weights() if args.all else args.runs
    if not runs:
        raise SystemExit("no runs with weights found in experiments/runs/")
    summaries = [analyze_run(r, val_limit=args.val_limit) for r in runs]
    table = compare_background(summaries)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
