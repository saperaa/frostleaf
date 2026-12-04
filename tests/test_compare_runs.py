"""Tests for src/compare_runs.py on hand-made run folders (no training needed)."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from src.compare_runs import (
    compare,
    gap_at_best_epoch,
    recall_table,
    smallest_classes,
    train_class_counts,
    write_report,
)
from src.evaluate import evaluate

CLASSES = [f"Plant___disease_{i}" for i in range(7)]
COUNTS = {name: count for name, count in zip(CLASSES, [500, 40, 300, 10, 200, 25, 60])}


def _metrics(y_true, y_pred):
    """val_metrics.json as src.train writes it (NaN -> None, no confusion matrix)."""
    probs = np.eye(len(CLASSES))[y_pred]
    m = evaluate(y_true, probs, CLASSES)
    m.pop("confusion_matrix")
    return json.loads(json.dumps(m, default=float).replace("NaN", "null"))


def _history(val_loss, loss=None, acc=None, val_acc=None):
    n = len(val_loss)
    return {
        "loss": loss or [1.0 / (i + 1) for i in range(n)],
        "val_loss": val_loss,
        "accuracy": acc or [0.5 + 0.1 * i for i in range(n)],
        "val_accuracy": val_acc or [0.4 + 0.05 * i for i in range(n)],
    }


def _write_run(root, run_id, metrics, history):
    run_dir = os.path.join(root, run_id)
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "val_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f)
    with open(os.path.join(run_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f)
    return run_dir


Y_TRUE = np.repeat(np.arange(7), 4)
# run A misses every image of class 3 (the smallest), run B gets it right
PRED_A = np.where(Y_TRUE == 3, 0, Y_TRUE)
PRED_B = Y_TRUE.copy()
PRED_B[0] = 1  # but B loses one image of the largest class


def test_smallest_classes_orders_by_train_count():
    assert smallest_classes(COUNTS, k=3) == ["Plant___disease_3", "Plant___disease_5",
                                             "Plant___disease_1"]


def test_train_class_counts_reads_the_committed_split():
    counts = train_class_counts()
    assert len(counts) == 38
    assert all(c > 0 for c in counts.values())


def test_recall_table_sorted_by_train_count_and_flags_smallest():
    table = recall_table(_metrics(Y_TRUE, PRED_A), _metrics(Y_TRUE, PRED_B), COUNTS, k_smallest=2)
    assert list(table["train_count"]) == sorted(COUNTS.values())
    assert list(table.loc[table["smallest"], "class"]) == ["Plant___disease_3", "Plant___disease_5"]
    row = table.set_index("class").loc["Plant___disease_3"]
    assert row["recall_a"] == 0.0 and row["recall_b"] == 1.0 and row["delta"] == 1.0
    assert table.set_index("class").loc["Plant___disease_0", "delta"] == pytest.approx(-0.25)


def test_recall_table_rejects_different_class_lists():
    a = _metrics(Y_TRUE, PRED_A)
    b = _metrics(Y_TRUE, PRED_B)
    b["per_class"].pop(CLASSES[0])
    with pytest.raises(ValueError):
        recall_table(a, b, COUNTS)


def test_gap_is_taken_at_the_lowest_val_loss_epoch():
    gap = gap_at_best_epoch(_history([0.9, 0.5, 0.6, 0.7]))
    assert gap["best_epoch"] == 2 and gap["epochs_run"] == 4
    assert gap["loss_gap"] == pytest.approx(0.5 - 0.5)
    assert gap["accuracy_gap"] == pytest.approx(0.6 - 0.45)


def test_compare_reports_small_class_recall_and_worst_class():
    result = compare(_metrics(Y_TRUE, PRED_A), _history([1.0, 0.8]),
                     _metrics(Y_TRUE, PRED_B), _history([1.0, 0.9, 0.7]), COUNTS, k_smallest=2)
    assert result["a"]["small_mean_recall"] == pytest.approx(0.5)  # class 3 = 0, class 5 = 1
    assert result["b"]["small_mean_recall"] == pytest.approx(1.0)
    assert result["a"]["min_recall_class"] == "Plant___disease_3"
    assert result["b"]["macro_f1"] > result["a"]["macro_f1"]


def test_write_report_saves_csv_figures_and_summary(tmp_path):
    runs = tmp_path / "runs"
    _write_run(str(runs), "run-a", _metrics(Y_TRUE, PRED_A), _history([1.0, 0.8]))
    _write_run(str(runs), "run-b", _metrics(Y_TRUE, PRED_B), _history([1.0, 0.9, 0.7]))
    result = write_report("run-a", "run-b", "weights on", "weights off", "classweights",
                          runs_dir=str(runs), out_root=str(tmp_path / "out"),
                          train_counts=COUNTS, k_smallest=2)
    for path in result["paths"].values():
        assert os.path.isfile(path) and os.path.getsize(path) > 0
    table = pd.read_csv(result["paths"]["table"])
    assert len(table) == len(CLASSES)
    summary = open(result["paths"]["summary"], encoding="utf-8").read()
    assert "val macro-F1" in summary and "weights off" in summary and "`run-b`" in summary
    assert "Plant: disease 3" in summary


def test_unknown_run_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_report("missing", "missing", "a", "b", "x", runs_dir=str(tmp_path),
                     out_root=str(tmp_path), train_counts=COUNTS)
