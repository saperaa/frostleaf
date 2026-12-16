"""Tests for src/final_errors.py (#28 error analysis) on saved fake predictions; no data needed."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from src.final_errors import analyze_errors, consistent_errors, error_type, load_predictions

CLASSES = ["Apple___Apple_scab", "Apple___Black_rot", "Apple___healthy",
           "Orange___Haunglongbing_(Citrus_greening)", "Tomato___healthy"]


def test_error_type():
    present = {"Apple___Apple_scab", "Apple___Black_rot", "Apple___healthy", "Tomato___healthy"}
    assert error_type("Apple___Apple_scab", "Orange___Haunglongbing_(Citrus_greening)", present) \
        == "class_absent_from_set"
    assert error_type("Apple___Apple_scab", "Tomato___healthy", present) == "wrong_crop"
    assert error_type("Apple___Apple_scab", "Apple___healthy", present) == "healthy_vs_diseased"
    assert error_type("Apple___Apple_scab", "Apple___Black_rot", present) == "lookalike_disease"


def _probs(preds, conf=0.8, k=len(CLASSES)):
    p = np.full((len(preds), k), (1 - conf) / (k - 1), np.float32)
    p[np.arange(len(preds)), preds] = conf
    return p


def test_consistent_errors_need_every_seed_to_agree():
    y = np.array([0, 0, 1, 2, 4])
    probs = np.stack([
        _probs([0, 1, 0, 3, 4], conf=0.9),   # wrong on 1, 2, 3
        _probs([0, 1, 2, 3, 4], conf=0.7),   # wrong on 1, 3 (2 differs: right)
        _probs([0, 1, 0, 3, 4], conf=0.5),
    ])
    table = consistent_errors(y, probs, CLASSES, ids=np.array(list("abcde")))
    assert list(table["index"]) == [1, 3]
    assert list(table["id"]) == ["b", "d"]
    assert table["confidence_mean"].iloc[0] == pytest.approx(0.7)
    assert list(table["type"]) == ["lookalike_disease", "class_absent_from_set"]


def _save(final_dir, run_id, set_name, y, p):
    os.makedirs(os.path.join(final_dir, "predictions"), exist_ok=True)
    np.savez_compressed(os.path.join(final_dir, "predictions", f"{run_id}_{set_name}.npz"),
                        y_true=y.astype(np.int16), y_prob=p)


def test_analyze_errors_writes_tables_and_markdown(tmp_path):
    final_dir, runs_dir = str(tmp_path / "final"), str(tmp_path / "runs")
    rng = np.random.default_rng(0)
    y = rng.integers(0, len(CLASSES), size=60)
    runs = ["r42", "r43", "r44"]
    base = rng.integers(0, len(CLASSES), size=60)
    for run in runs:
        os.makedirs(os.path.join(runs_dir, run))
        with open(os.path.join(runs_dir, run, "config.json"), "w") as f:
            json.dump({"seed": 42, "data": {"variant": "color", "image_size": 2}}, f)
        with open(os.path.join(runs_dir, run, "val_metrics.json"), "w") as f:
            json.dump({"per_class": {c: {} for c in CLASSES}}, f)
        for set_name in ("test", "plantdoc_crops"):
            _save(final_dir, run, set_name, y, _probs(base, conf=float(rng.uniform(0.5, 0.9))))
    ids = {"test": np.array([f"t{i}.jpg" for i in range(60)]),
           "plantdoc_crops": np.array([f"p{i}.jpg" for i in range(60)])}

    out = analyze_errors(runs, final_dir=final_dir, runs_dir=runs_dir, k=5, gradcam=False,
                         ids=ids, datasets=False)
    wrong = int(np.sum(base != y))
    errors = pd.read_csv(out["paths"]["errors_test"])
    assert len(errors) == wrong and errors["id"].str.startswith("t").all()
    counts = pd.read_csv(out["paths"]["error_types"])
    total = counts[(counts["set"] == "test") & (counts["type"] == "all")].iloc[0]
    assert total["consistent_errors"] == wrong and total["per_seed_mean"] == wrong
    assert counts[(counts["set"] == "test") & (counts["type"] != "all")]["consistent_errors"].sum() == wrong
    md = open(out["paths"]["errors_md"], encoding="utf-8").read()
    assert "PlantDoc leaf crops" in md and md.count("| `t") == 5
    assert "plantdoc_full" not in out["worst"]  # no saved predictions: skipped


def test_label_mismatch_between_runs_is_an_error(tmp_path):
    y = np.array([0, 1, 2])
    _save(str(tmp_path), "a", "test", y, _probs([0, 1, 2]))
    _save(str(tmp_path), "b", "test", y[::-1].copy(), _probs([0, 1, 2]))
    with pytest.raises(ValueError, match="order"):
        load_predictions(["a", "b"], "test", str(tmp_path))


def test_worst_grid_is_drawn_from_the_scored_order(tmp_path):
    import tensorflow as tf

    final_dir, runs_dir = str(tmp_path / "final"), str(tmp_path / "runs")
    y = np.array([0, 1, 2, 4, 0, 1])
    preds = np.array([1, 1, 0, 4, 3, 1])  # 3 errors
    for run in ("r42", "r43"):
        os.makedirs(os.path.join(runs_dir, run))
        with open(os.path.join(runs_dir, run, "config.json"), "w") as f:
            json.dump({"seed": 42, "data": {"variant": "color", "image_size": 8}}, f)
        with open(os.path.join(runs_dir, run, "val_metrics.json"), "w") as f:
            json.dump({"per_class": {c: {} for c in CLASSES}}, f)
        _save(final_dir, run, "test", y, _probs(preds))
    images = np.random.default_rng(1).random((6, 8, 8, 3)).astype(np.float32)
    ds = tf.data.Dataset.from_tensor_slices((images, y.astype(np.int32))).batch(4)
    out = analyze_errors(["r42", "r43"], sets=["test"], final_dir=final_dir, runs_dir=runs_dir,
                         k=20, gradcam=False, ids={"test": np.arange(6).astype(str)},
                         datasets={"test": ds})
    assert os.path.isfile(out["paths"]["worst_test"])
    assert len(out["worst"]["test"]) == 3
