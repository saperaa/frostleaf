"""Freeze rates per variable group across precision runs (Phase 3, #19: H1, H2).

Owner: Model Architect.

Every model in src/models.py reports, per epoch, ``freeze_rate`` (all
trainable weights) plus ``freeze_rate_backbone`` and ``freeze_rate_head``, and
the matching ``update_ratio_*`` values. src/train.py saves them in
experiments/runs/<run_id>/history.json. This module puts several runs side by
side:

* one table row per run: val macro-F1 (then accuracy), and the mean over
  epochs of each freeze rate and update ratio, overall and per group;
* one figure: backbone and head freeze rate per epoch, one line per run.

H1 reads the table as "Model C bf16_rtn freezes far more than Model A
bf16_rtn". H2 reads it as "bf16_sr recovers the fp32 macro-F1 at the same
storage cost".

Usage:
    python -m src.freeze_summary --name precision_modelC \\
        --run fp32=20261210-1100-modelC-ref-s42 \\
        --run bf16_rtn=20261211-0900-modelC-precision_bf16_rtn-s42 ...

Outputs go to experiments/figures/ablations/<name>/: ``freeze_summary.csv``,
``freeze_summary.md`` (paste-ready for the PR) and ``freeze_per_epoch.png``.
Only validation results are read.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.compare_runs import ABLATIONS_DIR, load_run, resolve_run_dir

GROUPS = ("", "_backbone", "_head")  # "" = all trainable weights


def summarise_run(label: str, metrics: dict, history: dict) -> dict:
    """One table row: macro-F1, accuracy and mean freeze/update metrics per group.

    Args:
        label: name shown for the run (e.g. ``bf16_rtn``).
        metrics: the run's ``val_metrics.json``.
        history: the run's ``history.json``.

    Returns:
        Dict with ``run``, ``val_macro_f1``, ``val_accuracy``, ``epochs`` and
        ``freeze_rate*`` / ``update_ratio*`` means (NaN when not reported,
        e.g. ``freeze_rate`` is absent for runs older than #17).
    """
    row = {
        "run": label,
        "val_macro_f1": float(metrics["macro_f1"]),
        "val_accuracy": float(metrics["accuracy"]),
        "epochs": len(history["loss"]),
    }
    for metric in ("freeze_rate", "update_ratio"):
        for group in GROUPS:
            key = metric + group
            values = history.get(key)
            row[key] = float(np.mean(values)) if values else float("nan")
    return row


def freeze_table(runs: dict[str, tuple[dict, dict]]) -> pd.DataFrame:
    """Build the summary table from ``{label: (metrics, history)}``, in the given order."""
    return pd.DataFrame([summarise_run(label, m, h) for label, (m, h) in runs.items()])


def summary_markdown(table: pd.DataFrame) -> str:
    """The table as Markdown, rates as percentages, for pasting into the PR."""
    cols = ["run", "val_macro_f1", "val_accuracy", "epochs",
            "freeze_rate", "freeze_rate_backbone", "freeze_rate_head",
            "update_ratio_backbone", "update_ratio_head"]
    header = ("| run | val macro-F1 | val accuracy | epochs | freeze (all) | freeze backbone"
              " | freeze head | update ratio backbone | update ratio head |")
    lines = [header, "|" + "---|" * len(cols)]

    def fmt(key, value):
        """Format one cell: rates as %, F1/accuracy/ratios to 4 places."""
        if isinstance(value, str):
            return value
        if key == "epochs":
            return str(int(value))
        if np.isnan(value):
            return "–"
        return f"{100 * value:.1f}%" if key.startswith("freeze") else f"{value:.4f}"

    for _, r in table.iterrows():
        lines.append("| " + " | ".join(fmt(c, r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def plot_freeze(runs: dict[str, tuple[dict, dict]], path: str) -> str:
    """Backbone and head freeze rate per epoch, one line per run; returns ``path``."""
    fig = Figure(figsize=(11, 4))
    for i, group in enumerate(("backbone", "head")):
        ax = fig.add_subplot(1, 2, i + 1)
        for label, (_, history) in runs.items():
            values = history.get(f"freeze_rate_{group}")
            if values:
                ax.plot(np.arange(1, len(values) + 1), 100 * np.asarray(values), marker="o",
                        label=label)
        ax.set_title(f"{group}: updates lost to rounding")
        ax.set_xlabel("epoch")
        ax.set_ylabel("freeze rate (%)")
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    return path


def write_report(runs: dict[str, str], name: str, out_root: str = ABLATIONS_DIR) -> pd.DataFrame:
    """Load ``{label: run_id_or_dir}``, write the CSV, Markdown and figure.

    Returns:
        The summary table.
    """
    loaded = {label: load_run(resolve_run_dir(run)) for label, run in runs.items()}
    out_dir = os.path.join(out_root, name)
    os.makedirs(out_dir, exist_ok=True)
    table = freeze_table(loaded)
    table.to_csv(os.path.join(out_dir, "freeze_summary.csv"), index=False)
    with open(os.path.join(out_dir, "freeze_summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_markdown(table))
    plot_freeze(loaded, os.path.join(out_dir, "freeze_per_epoch.png"))
    return table


def _label_and_run(text: str) -> tuple[str, str]:
    """Parse ``label=run_id`` from the command line."""
    label, sep, run = text.partition("=")
    if not sep or not label or not run:
        raise argparse.ArgumentTypeError(f"expected LABEL=RUN_ID, got {text!r}")
    return label, run


def main() -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", type=_label_and_run, required=True,
                        help="LABEL=RUN_ID (or run folder); repeat, in table order")
    parser.add_argument("--name", required=True,
                        help="output folder under experiments/figures/ablations/")
    args = parser.parse_args()
    table = write_report(dict(args.run), args.name)
    print(summary_markdown(table))


if __name__ == "__main__":
    main()
