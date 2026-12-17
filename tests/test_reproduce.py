"""Tests for src/reproduce.py (#30): weights manifest, comparison, end-to-end with a fake scorer."""

import json
import os

import pandas as pd
import pytest

from src import reproduce as rp


def _per_run(rows):
    return pd.DataFrame(rows, columns=["run_id", "seed", "set", "n_samples", "macro_f1",
                                       "accuracy", "roc_auc_macro"])


REF = _per_run([
    ("r42", 42, "test", 100, 0.9700, 0.9800, 0.999),
    ("r43", 43, "test", 100, 0.9600, 0.9750, 0.999),
    ("r44", 44, "test", 100, 0.9650, 0.9790, 0.999),
])


def _run_folder(root, run_id, weights=True):
    d = os.path.join(root, run_id)
    os.makedirs(d)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"seed": 42}, f)
    if weights:
        open(os.path.join(d, "model.weights.h5"), "w").close()


def test_compare_same_numbers_pass():
    table = rp.compare(REF, REF.copy(), 1e-3)
    assert len(table) == 6 and table["ok"].all()


def test_compare_flags_a_difference_over_tol():
    new = REF.copy()
    new.loc[1, "macro_f1"] += 0.01
    table = rp.compare(REF, new, 1e-3)
    bad = table[~table["ok"]]
    assert list(bad["run_id"]) == ["r43"] and list(bad["metric"]) == ["macro_f1"]
    assert "NOT REPRODUCED" in rp.report(table, 1e-3)


def test_compare_by_seed_matches_new_run_ids_and_adds_the_mean():
    new = REF.copy()
    new["run_id"] = ["x42", "x43", "x44"]
    new["macro_f1"] += [0.004, -0.004, 0.0]
    table = rp.compare(REF, new, 0.01, by_seed=True)
    assert table["ok"].all()
    mean = table[(table["seed"] == "mean") & (table["metric"] == "macro_f1")]
    assert abs(float(mean["diff"].iloc[0])) < 1e-9


def test_compare_without_common_rows_raises():
    other = REF.copy()
    other["run_id"] = ["a", "b", "c"]
    with pytest.raises(ValueError):
        rp.compare(REF, other, 1e-3)


def test_ensure_weights_downloads_only_missing(tmp_path):
    runs = tmp_path / "runs"
    _run_folder(runs, "r42")
    _run_folder(runs, "r43", weights=False)
    manifest = tmp_path / "weights.json"
    manifest.write_text(json.dumps({"r43": "https://example.com/r43.h5"}))
    calls = []

    def fake_download(url, path):
        calls.append(url)
        open(path, "w").close()

    fetched = rp.ensure_weights(["r42", "r43"], str(runs), str(manifest), fake_download)
    assert fetched == ["r43"] and calls == ["https://example.com/r43.h5"]
    assert os.path.isfile(runs / "r43" / "model.weights.h5")


def test_ensure_weights_without_url_raises(tmp_path):
    runs = tmp_path / "runs"
    _run_folder(runs, "r42", weights=False)
    with pytest.raises(FileNotFoundError, match="no URL"):
        rp.ensure_weights(["r42"], str(runs), str(tmp_path / "missing.json"))


def test_reproduce_end_to_end_with_fake_scorer(tmp_path, monkeypatch):
    final_dir = tmp_path / "final"
    final_dir.mkdir()
    REF.to_csv(final_dir / "per_run.csv", index=False)
    runs = tmp_path / "runs"
    for r in ("r42", "r43", "r44"):
        _run_folder(runs, r)
    monkeypatch.setattr("src.final_eval.require_frozen_config", lambda *a, **k: None)
    seen = {}

    def fake_score(run_ids, *, sets, runs_dir, out_dir, allow_rescore):
        seen.update(sets=sets, allow_rescore=allow_rescore, out_dir=out_dir)
        os.makedirs(out_dir, exist_ok=True)
        REF.to_csv(os.path.join(out_dir, "per_run.csv"), index=False)

    table, text = rp.reproduce(["r42", "r43", "r44"], out_dir=str(tmp_path / "out"),
                               runs_dir=str(runs), final_dir=str(final_dir), score=fake_score)
    assert table["ok"].all() and "REPRODUCED" in text
    assert "plantdoc_crops" not in seen["sets"] and seen["allow_rescore"]
    assert str(final_dir) not in seen["out_dir"]  # never writes over the committed results
    assert (tmp_path / "out" / "reproduce.md").is_file()


def test_reproduce_needs_committed_results(tmp_path, monkeypatch):
    monkeypatch.setattr("src.final_eval.require_frozen_config", lambda *a, **k: None)
    with pytest.raises(FileNotFoundError, match="#28"):
        rp.reproduce(["r42"], final_dir=str(tmp_path), out_dir=str(tmp_path / "out"))


def test_load_reference_falls_back_to_summary_json(tmp_path):
    summary = {
        "runs": {"r42": 42, "r43": 43},
        "sets": {"test": {"n_samples": 10,
                          "macro_f1": {"values": [0.91, 0.93]},
                          "accuracy": {"values": [0.95, 0.96]}}},
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    ref = rp.load_reference(str(tmp_path))
    assert list(ref.run_id) == ["r42", "r43"]
    assert list(ref.seed) == [42, 43]
    assert ref.loc[ref.run_id == "r43", "macro_f1"].item() == 0.93
    assert ref.loc[ref.run_id == "r42", "accuracy"].item() == 0.95
