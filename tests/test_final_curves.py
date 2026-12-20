"""Tests for src/final_curves.py on small fake results; no data needed."""

import json
import os

import numpy as np

from src.final_curves import confusion_pairs, main

CLASSES = ["Apple___Apple_scab", "Apple___healthy", "Tomato___healthy"]


def test_confusion_pairs_adds_both_directions_and_seeds():
    one = np.array([[5, 2, 0], [1, 6, 0], [1, 0, 4]])
    table = confusion_pairs(np.stack([one, one]), CLASSES)
    assert list(table["errors"]) == [6, 2]
    first = table.iloc[0]
    assert (first["1_as_2"], first["2_as_1"], first["share_of_errors"]) == (4, 2, 0.75)
    assert list(table["same_crop"]) == [True, False]


def test_main_writes_confusions_and_roc(tmp_path):
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 20)
    p = rng.dirichlet(np.ones(3), size=60)
    (tmp_path / "summary.json").write_text(json.dumps({"runs": {"r42": 42}}))
    os.makedirs(tmp_path / "r42")
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (y, p.argmax(1)), 1)
    (tmp_path / "r42" / "test_metrics.json").write_text(
        json.dumps({"per_class": {c: {} for c in CLASSES}, "confusion_matrix": cm.tolist()}))
    main(["--final-dir", str(tmp_path)])  # without predictions: the table only
    assert (tmp_path / "errors" / "top_confusions_test.md").exists()
    assert not (tmp_path / "roc_curves_test.png").exists()
    os.makedirs(tmp_path / "predictions")
    np.savez(tmp_path / "predictions" / "r42_test.npz", y_true=y, y_prob=p)
    main(["--final-dir", str(tmp_path)])
    assert (tmp_path / "roc_curves_test.png").stat().st_size > 0
