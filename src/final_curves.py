"""Test-set ROC curves and the most common confusions of the final model (rubric 5.1 and 5.3).

Nothing is scored here. The ROC curves are drawn from the predictions saved by
``src.final_eval`` (attached to the ``final-model-weights`` release), and the
confusions from the committed confusion matrices of the 3 seeds.

Usage:
    gh release download final-model-weights --pattern "final_predictions_s4?_test.zip"
    # unzip the .npz files into experiments/figures/final/predictions/, then
    python -m src.final_curves
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from src.evaluate import crop_of, plot_roc_curves, short_name
from src.final_eval import FINAL_DIR


def load_test_matrices(run_ids: list[str], final_dir: str = FINAL_DIR) -> tuple[np.ndarray, list[str]]:
    """Stacked test confusion matrices (runs, K, K) and the class names, from ``test_metrics.json``."""
    matrices, names = [], None
    for run_id in run_ids:
        with open(os.path.join(final_dir, run_id, "test_metrics.json"), encoding="utf-8") as f:
            metrics = json.load(f)
        if names not in (None, list(metrics["per_class"])):
            raise ValueError(f"{run_id} has a different class order")
        names = list(metrics["per_class"])
        matrices.append(np.asarray(metrics["confusion_matrix"], dtype=int))
    return np.stack(matrices), names


def confusion_pairs(matrices: np.ndarray, class_names: list[str], top: int = 8) -> pd.DataFrame:
    """The class pairs mixed up most often, both directions added, over all seeds.

    Returns:
        One row per pair: the two classes, errors in each direction, their sum,
        the share of all errors, and whether the crop is the same.
    """
    total = np.asarray(matrices).sum(axis=0)
    errors = total.copy()
    np.fill_diagonal(errors, 0)
    rows = []
    for i in range(len(class_names)):
        for j in range(i + 1, len(class_names)):
            both = int(errors[i, j] + errors[j, i])
            if both:
                rows.append({"class_1": short_name(class_names[i]), "class_2": short_name(class_names[j]),
                             "1_as_2": int(errors[i, j]), "2_as_1": int(errors[j, i]), "errors": both,
                             "share_of_errors": both / errors.sum(),
                             "same_crop": crop_of(class_names[i]) == crop_of(class_names[j])})
    table = pd.DataFrame(rows, columns=["class_1", "class_2", "1_as_2", "2_as_1", "errors",
                                        "share_of_errors", "same_crop"])
    return table.sort_values("errors", ascending=False, kind="stable").head(top).reset_index(drop=True)


def confusions_markdown(table: pd.DataFrame, n_runs: int, n_errors: int) -> str:
    """Markdown of the pair table."""
    lines = ["# Most common confusions of the final model on the test set", "",
             f"Both directions added, summed over the {n_runs} seeds ({n_errors} errors in total). Built by "
             "`python -m src.final_curves` from the committed confusion matrices; nothing is scored again.", "",
             "| class 1 | class 2 | 1 predicted as 2 | 2 predicted as 1 | errors | share of all errors | same crop |",
             "|---|---|---:|---:|---:|---:|---|"]
    for r in table.to_dict("records"):
        lines.append(f"| {r['class_1']} | {r['class_2']} | {r['1_as_2']} | {r['2_as_1']} | {r['errors']} "
                     f"| {r['share_of_errors']:.1%} | {'yes' if r['same_crop'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """Write top_confusions_test.md and, when the predictions are there, roc_curves_test.png."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final-dir", default=FINAL_DIR)
    args = parser.parse_args(argv)

    with open(os.path.join(args.final_dir, "summary.json"), encoding="utf-8") as f:
        runs = json.load(f)["runs"]
    matrices, names = load_test_matrices(list(runs), args.final_dir)
    n_errors = int(matrices.sum() - np.trace(matrices.sum(axis=0)))
    path = os.path.join(args.final_dir, "errors", "top_confusions_test.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(confusions_markdown(confusion_pairs(matrices, names), len(runs), n_errors))
    print("saved", path)

    run_id = next(r for r, seed in runs.items() if seed == 42)
    saved = os.path.join(args.final_dir, "predictions", f"{run_id}_test.npz")
    if not os.path.isfile(saved):
        print(f"{saved} not found: download it from the release to draw the ROC curves (see --help)")
        return
    data = np.load(saved)
    print("saved", plot_roc_curves(data["y_true"], data["y_prob"], names,
                                   os.path.join(args.final_dir, "roc_curves_test.png"), log_x=True))


if __name__ == "__main__":
    main()
