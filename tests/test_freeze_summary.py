"""Tests for src/freeze_summary.py on hand-made run folders."""

import json
import math

import pytest

from src.freeze_summary import _label_and_run, freeze_table, summary_markdown, write_report


def _run(f1, backbone, head):
    """(val_metrics, history) for a fake 2-epoch run with the given freeze rates."""
    metrics = {"macro_f1": f1, "accuracy": f1 + 0.05}
    history = {
        "loss": [1.0, 0.8],
        "freeze_rate": [(b + h) / 2 for b, h in zip(backbone, head)],
        "freeze_rate_backbone": backbone,
        "freeze_rate_head": head,
        "update_ratio_backbone": [1 - b for b in backbone],
        "update_ratio_head": [1 - h for h in head],
    }
    return metrics, history


def test_table_means_over_epochs_per_group():
    """Each freeze/update column is the mean over epochs; order follows the input."""
    table = freeze_table({"fp32": _run(0.9, [0.0, 0.0], [0.0, 0.0]),
                          "bf16_rtn": _run(0.5, [0.8, 1.0], [0.2, 0.4])})
    assert list(table["run"]) == ["fp32", "bf16_rtn"]
    row = table.iloc[1]
    assert row["freeze_rate_backbone"] == pytest.approx(0.9)
    assert row["freeze_rate_head"] == pytest.approx(0.3)
    assert row["update_ratio_backbone"] == pytest.approx(0.1)
    assert row["epochs"] == 2
    assert math.isnan(row["update_ratio"])  # not in this history -> NaN, not an error


def test_markdown_shows_rates_as_percent():
    """Freeze rates print as percentages, missing values as a dash."""
    md = summary_markdown(freeze_table({"bf16_rtn": _run(0.5, [0.8, 1.0], [0.2, 0.4])}))
    assert "| bf16_rtn | 0.5000 | 0.5500 | 2 | 60.0% | 90.0% | 30.0% |" in md


def test_write_report_reads_run_folders(tmp_path):
    """write_report loads run folders and writes the CSV, Markdown and figure."""
    runs = {}
    for label, run in {"fp32": _run(0.9, [0, 0], [0, 0]),
                       "bf16_rtn": _run(0.5, [0.8, 1.0], [0.2, 0.4])}.items():
        folder = tmp_path / "runs" / label
        folder.mkdir(parents=True)
        (folder / "val_metrics.json").write_text(json.dumps(run[0]))
        (folder / "history.json").write_text(json.dumps(run[1]))
        runs[label] = str(folder)
    table = write_report(runs, "precision_test", out_root=str(tmp_path / "figs"))
    assert len(table) == 2
    for name in ("freeze_summary.csv", "freeze_summary.md", "freeze_per_epoch.png"):
        assert (tmp_path / "figs" / "precision_test" / name).is_file()


def test_label_and_run_parsing():
    """--run takes LABEL=RUN_ID."""
    assert _label_and_run("bf16_sr=20261211-modelC") == ("bf16_sr", "20261211-modelC")
    with pytest.raises(Exception):
        _label_and_run("no-equals-sign")
