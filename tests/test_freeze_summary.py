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


def test_seed_table_mean_and_sample_std():
    """Repeated seeds per label give the mean and the sample (ddof=1) std."""
    from src.freeze_summary import seed_table

    table = seed_table({"bf16_rtn": [_run(0.80, [0.9, 0.9], [0.9, 0.9]),
                                     _run(0.84, [0.7, 0.7], [0.9, 0.9]),
                                     _run(0.88, [0.8, 0.8], [0.9, 0.9])],
                        "fp32": [_run(0.95, [0.0, 0.0], [0.0, 0.0])]})
    rtn, fp32 = table.iloc[0], table.iloc[1]
    assert (rtn["run"], rtn["n"]) == ("bf16_rtn", 3)
    assert rtn["val_macro_f1_mean"] == pytest.approx(0.84)
    assert rtn["val_macro_f1_std"] == pytest.approx(0.04)  # sample std of .80/.84/.88
    assert rtn["freeze_rate_backbone_mean"] == pytest.approx(0.8)
    assert rtn["freeze_rate_head_std"] == pytest.approx(0.0)
    assert math.isnan(fp32["val_macro_f1_std"])  # one seed: no std


def test_seed_markdown_shows_mean_plus_minus_std():
    """Cells read mean ± std; percentages for freeze rates."""
    from src.freeze_summary import seed_markdown, seed_table

    md = seed_markdown(seed_table({"sr": [_run(0.80, [0.9, 0.9], [0.5, 0.5]),
                                          _run(0.84, [0.7, 0.7], [0.5, 0.5])]}))
    assert "| sr | 2 | 0.8200 ± 0.0283 |" in md
    assert "80.0 ± 14.1%" in md  # backbone freeze: mean 0.8, std 0.1414


def test_write_seed_report_and_grouping(tmp_path):
    """Repeated labels are grouped; the report writes per-run and mean ± std files."""
    from src.freeze_summary import group_runs, write_seed_report

    pairs = []
    for i, f1 in enumerate((0.80, 0.84, 0.88)):
        for label in ("fp32", "bf16_rtn"):
            folder = tmp_path / "runs" / f"{label}_s{42 + i}"
            folder.mkdir(parents=True)
            metrics, history = _run(f1, [0.9, 0.8], [0.6, 0.5])
            (folder / "val_metrics.json").write_text(json.dumps(metrics))
            (folder / "history.json").write_text(json.dumps(history))
            pairs.append((label, str(folder)))
    grouped = group_runs(pairs)
    assert list(grouped) == ["fp32", "bf16_rtn"] and all(len(v) == 3 for v in grouped.values())
    table = write_seed_report(grouped, "seeds_test", out_root=str(tmp_path / "figs"))
    assert list(table["n"]) == [3, 3]
    out = tmp_path / "figs" / "seeds_test"
    for name in ("freeze_per_run.csv", "freeze_seeds.csv", "freeze_seeds.md",
                 "freeze_per_epoch_seeds.png"):
        assert (out / name).is_file()
    assert "bf16_rtn_s43" in (out / "freeze_per_run.csv").read_text()
