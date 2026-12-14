"""Tests for src/final_eval.py (#28) on tiny models and in-memory sets; no data needed."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from src.final_eval import (
    aggregate,
    check_not_scored,
    check_same_config,
    final_run_ids,
    lab_to_field_gaps,
    mean_std,
    require_frozen_config,
    restrict,
    score_final,
    shared_class_indices,
)

CLASSES = ["Apple___Apple_scab", "Apple___healthy", "Orange___Haunglongbing_(Citrus_greening)",
           "Tomato___healthy"]  # Orange is NOT in the PlantDoc class map


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------
def test_mean_std_uses_sample_std():
    stats = mean_std([0.9, 0.92, 0.94])
    assert stats["mean"] == pytest.approx(0.92)
    assert stats["std"] == pytest.approx(0.02)  # ddof=1
    assert np.isnan(mean_std([0.5])["std"])


def test_restrict_keeps_rows_of_the_given_true_classes_and_all_columns():
    y = np.array([0, 2, 1, 2, 3])
    p = np.eye(4)[[0, 2, 1, 0, 3]]
    yt, pt = restrict(y, p, [0, 1, 3])
    assert list(yt) == [0, 1, 3] and pt.shape == (3, 4)


def test_shared_classes_come_from_the_plantdoc_class_map():
    assert shared_class_indices(CLASSES) == [0, 1, 3]


def test_requires_frozen_config(tmp_path):
    with pytest.raises(RuntimeError, match="not frozen"):
        require_frozen_config(str(tmp_path / "final.yaml"))
    (tmp_path / "final.yaml").write_text("inherit: final_candidate_lr1e-4.yaml\n")
    require_frozen_config(str(tmp_path / "final.yaml"))


def test_check_same_config_allows_only_the_seed_to_differ():
    a = {"seed": 42, "train": {"lr": 1e-4}}
    check_same_config({"r42": a, "r43": {**a, "seed": 43}})
    with pytest.raises(ValueError, match="different configurations"):
        check_same_config({"r42": a, "r43": {"seed": 43, "train": {"lr": 1e-5}}})


def test_scored_once_guard(tmp_path):
    (tmp_path / "scored.json").write_text(json.dumps({"run_ids": ["r42"], "sets": ["test"]}))
    with pytest.raises(RuntimeError, match="used once"):
        check_not_scored(["r42", "r43"], ["test"], str(tmp_path))
    check_not_scored(["r42"], ["test"], str(tmp_path), allow_rescore=True)
    check_not_scored(["r44"], ["test"], str(tmp_path))


def test_final_run_ids_from_the_log(tmp_path):
    (tmp_path / "final.yaml").write_text("inherit: final_candidate_lr1e-4.yaml\n")
    log = pd.DataFrame([
        {"run_id": "20261210-0100-modelC-ref-s42", "seed": 42, "config_file": "final_candidate_lr1e-4.yaml", "notes": ""},
        {"run_id": "20261210-0200-modelC-ref-s42", "seed": 42, "config_file": "final_candidate_lr1e-5.yaml", "notes": ""},
        {"run_id": "20261211-0100-modelC-ref-s43", "seed": 43, "config_file": "final.yaml", "notes": "epochs capped at 1"},
        {"run_id": "20261211-0200-modelC-ref-s43", "seed": 43, "config_file": "final.yaml", "notes": ""},
        {"run_id": "20261211-0300-modelC-ref-s44", "seed": 44, "config_file": "final.yaml", "notes": None},
    ])
    log.to_csv(tmp_path / "log.csv", index=False)
    ids = final_run_ids(str(tmp_path / "log.csv"), str(tmp_path / "final.yaml"))
    assert ids == ["20261210-0100-modelC-ref-s42", "20261211-0200-modelC-ref-s43",
                   "20261211-0300-modelC-ref-s44"]
    with pytest.raises(RuntimeError, match="45"):
        final_run_ids(str(tmp_path / "log.csv"), str(tmp_path / "final.yaml"), seeds=(42, 45))


def test_gap_is_per_seed_difference():
    results = {
        "a": {"test": {"macro_f1": 0.98}, "test_shared": {"macro_f1": 0.97}, "plantdoc_crops": {"macro_f1": 0.40}},
        "b": {"test": {"macro_f1": 0.96}, "test_shared": {"macro_f1": 0.95}, "plantdoc_crops": {"macro_f1": 0.44}},
    }
    gaps = lab_to_field_gaps(results)
    assert gaps["test - plantdoc_crops"]["mean"] == pytest.approx(0.55)
    assert gaps["test_shared - plantdoc_crops"]["values"] == pytest.approx([0.57, 0.51])
    assert "test - plantdoc_full" not in gaps


# ---------------------------------------------------------------------------
# End to end with stand-in models and datasets
# ---------------------------------------------------------------------------
class _TableModel:
    """Returns the probability row stored for each image (image pixel [0,0,0] = row id)."""

    def __init__(self, table):
        self.table = np.asarray(table, np.float32)

    def __call__(self, images, training=False):
        assert training is False
        ids = np.asarray(images)[:, 0, 0, 0].round().astype(int)
        return self.table[ids]


def _dataset(labels, offset):
    """Batched (image, label) set whose images carry their global row id."""
    import tensorflow as tf

    ids = np.arange(len(labels)) + offset
    images = np.zeros((len(labels), 2, 2, 3), np.float32)
    images[:, 0, 0, 0] = ids
    return tf.data.Dataset.from_tensor_slices((images, np.asarray(labels, np.int32))).batch(3)


def _write_run(runs_dir, run_id, seed):
    os.makedirs(os.path.join(runs_dir, run_id))
    with open(os.path.join(runs_dir, run_id, "config.json"), "w") as f:
        json.dump({"seed": seed, "data": {"image_size": 2, "variant": "color"},
                   "train": {"batch_size": 3}, "model": {"name": "x"}, "precision": {"mode": "fp32"}}, f)
    with open(os.path.join(runs_dir, run_id, "val_metrics.json"), "w") as f:
        json.dump({"per_class": {c: {} for c in CLASSES}}, f)


@pytest.fixture
def setup(tmp_path):
    runs_dir = str(tmp_path / "runs")
    test_y = [0, 1, 2, 3, 0, 1, 2, 3]
    field_y = [0, 1, 3, 3]
    rng = np.random.default_rng(0)
    models = {}
    for seed in (42, 43, 44):
        run_id = f"r{seed}"
        _write_run(runs_dir, run_id, seed)
        probs = rng.dirichlet(np.ones(4), size=len(test_y) + len(field_y))
        probs[: len(test_y)][np.arange(len(test_y)), test_y] += 2.0  # good in the lab
        models[run_id] = _TableModel(probs / probs.sum(axis=1, keepdims=True))
    datasets = {"test": _dataset(test_y, 0), "plantdoc_crops": _dataset(field_y, len(test_y))}
    (tmp_path / "final.yaml").write_text("inherit: final_candidate_lr1e-4.yaml\n")
    return {"runs_dir": runs_dir, "models": models, "datasets": datasets,
            "out": str(tmp_path / "final"), "config": str(tmp_path / "final.yaml")}


def test_score_final_writes_every_output_and_guards_rescoring(setup):
    kwargs = dict(sets=["test", "test_shared", "plantdoc_crops"], runs_dir=setup["runs_dir"],
                  out_dir=setup["out"], models=setup["models"], config_path=setup["config"])
    summary = score_final(["r42", "r43", "r44"], datasets=dict(setup["datasets"]), **kwargs)

    assert summary["sets"]["test"]["macro_f1"]["mean"] == pytest.approx(1.0)
    assert summary["sets"]["test"]["n_samples"] == 8
    assert summary["sets"]["test_shared"]["n_samples"] == 6  # Orange rows dropped
    assert summary["sets"]["plantdoc_crops"]["n_samples"] == 4
    assert summary["sets"]["test"]["macro_f1"]["n"] == 3
    assert "test - plantdoc_crops" in summary["lab_to_field_gap_macro_f1"]
    for name in ("summary.json", "summary.md", "per_class_recall.csv", "per_run.csv",
                 "confusion_matrix_test.png", "confusion_matrix_plantdoc_crops.png", "scored.json",
                 os.path.join("predictions", "r43_plantdoc_crops.npz"),
                 os.path.join("r44", "test_shared_metrics.json")):
        assert os.path.isfile(os.path.join(setup["out"], name)), name
    saved = np.load(os.path.join(setup["out"], "predictions", "r42_test.npz"))
    assert saved["y_prob"].shape == (8, 4) and list(saved["y_true"]) == [0, 1, 2, 3, 0, 1, 2, 3]
    per_run = pd.read_csv(os.path.join(setup["out"], "per_run.csv"))
    assert len(per_run) == 9
    md = open(os.path.join(setup["out"], "summary.md"), encoding="utf-8").read()
    assert "±" in md and "Lab-to-field gap" in md

    with pytest.raises(RuntimeError, match="used once"):
        score_final(["r42"], datasets=dict(setup["datasets"]), **kwargs)


def test_score_final_refuses_before_the_config_is_frozen(setup, tmp_path):
    with pytest.raises(RuntimeError, match="not frozen"):
        score_final(["r42"], runs_dir=setup["runs_dir"], out_dir=setup["out"],
                    models=setup["models"], datasets=dict(setup["datasets"]),
                    config_path=str(tmp_path / "missing.yaml"))


def test_smoke_only_counts_plantdoc_and_records_nothing(setup, capsys):
    summary = score_final(["r42"], runs_dir=setup["runs_dir"], out_dir=setup["out"],
                          models=setup["models"], datasets=dict(setup["datasets"]), smoke=True,
                          config_path="/does/not/exist.yaml")
    assert "plantdoc_crops" not in summary["sets"]
    assert "plantdoc_crops: 4 images in 3 classes" in capsys.readouterr().out
    assert not os.path.exists(os.path.join(setup["out"], "scored.json"))


def test_aggregate_counts_present_classes():
    from src.evaluate import evaluate

    m = evaluate([0, 1, 1], np.eye(4)[[0, 1, 0]], CLASSES)
    s = aggregate({"a": {"plantdoc_crops": m}}, CLASSES, {"a": 42})
    assert s["sets"]["plantdoc_crops"]["n_classes_present"] == 2
