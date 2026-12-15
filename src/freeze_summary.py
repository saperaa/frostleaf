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

Several seeds (#48): repeat a label once per seed and the report gives mean ± std
(sample std) instead, in ``freeze_seeds.csv`` / ``freeze_seeds.md``, with every run in
``freeze_per_run.csv`` and ``freeze_per_epoch_seeds.png`` (mean line, ±1 std band):

    python -m src.freeze_summary --name h1h2_seeds \\
        --run fp32=<seed 42 run> --run fp32=<seed 43 run> --run fp32=<seed 44 run> ...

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


# ----------------------------------------------------------------------------
# Several seeds per label: mean and standard deviation (#48)
# ----------------------------------------------------------------------------
SEED_COLUMNS = ["val_macro_f1", "val_accuracy"] + [
    metric + group for metric in ("freeze_rate", "update_ratio") for group in GROUPS
]


def seed_table(runs: dict[str, list[tuple[dict, dict]]]) -> pd.DataFrame:
    """Mean and sample standard deviation over seeds, one row per label.

    Args:
        runs: ``{label: [(metrics, history), ...]}``, one tuple per seed.

    Returns:
        Columns ``run`` and ``n``, then ``<col>_mean`` and ``<col>_std`` for every
        column in ``SEED_COLUMNS`` (std uses ddof=1; it is NaN when n == 1).
    """
    rows = []
    for label, seeds in runs.items():
        per_seed = freeze_table({f"{label}#{i}": run for i, run in enumerate(seeds)})
        row = {"run": label, "n": len(seeds)}
        for col in SEED_COLUMNS:
            values = per_seed[col].astype(float)
            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_std"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def seed_markdown(table: pd.DataFrame) -> str:
    """The seed table as Markdown, ``mean ± std``, rates as percentages."""
    cols = ["val_macro_f1", "val_accuracy", "freeze_rate", "freeze_rate_backbone",
            "freeze_rate_head", "update_ratio_backbone", "update_ratio_head"]
    header = ("| run | seeds | val macro-F1 | val accuracy | freeze (all) | freeze backbone"
              " | freeze head | update ratio backbone | update ratio head |")
    lines = [header, "|" + "---|" * (len(cols) + 2)]

    def fmt(col, mean, std):
        """``mean ± std``: percentages for freeze rates, 4 decimals otherwise."""
        if np.isnan(mean):
            return "–"
        scale, spec, unit = (100, ".1f", "%") if col.startswith("freeze") else (1, ".4f", "")
        if np.isnan(std):
            return f"{scale * mean:{spec}}{unit}"
        return f"{scale * mean:{spec}} ± {scale * std:{spec}}{unit}"

    for _, r in table.iterrows():
        cells = [fmt(c, r[f"{c}_mean"], r[f"{c}_std"]) for c in cols]
        lines.append(f"| {r['run']} | {int(r['n'])} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot_freeze_seeds(runs: dict[str, list[tuple[dict, dict]]], path: str) -> str:
    """Backbone and head freeze rate per epoch: mean line, ±1 std band, per label."""
    fig = Figure(figsize=(11, 4))
    for i, group in enumerate(("backbone", "head")):
        ax = fig.add_subplot(1, 2, i + 1)
        for label, seeds in runs.items():
            curves = [h.get(f"freeze_rate_{group}") for _, h in seeds]
            curves = [c for c in curves if c]
            if not curves:
                continue
            n = min(len(c) for c in curves)  # EarlyStopping may end seeds at different epochs
            values = 100 * np.asarray([c[:n] for c in curves], dtype=float)
            mean = values.mean(axis=0)
            epochs = np.arange(1, n + 1)
            ax.plot(epochs, mean, marker="o", label=f"{label} (n={len(curves)})")
            if len(curves) > 1:
                std = values.std(axis=0, ddof=1)
                ax.fill_between(epochs, mean - std, mean + std, alpha=0.2)
        ax.set_title(f"{group}: updates lost to rounding (mean ± 1 std)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("freeze rate (%)")
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    return path


def write_seed_report(runs: dict[str, list[str]], name: str,
                      out_root: str = ABLATIONS_DIR) -> pd.DataFrame:
    """Load ``{label: [run_id_or_dir, ...]}`` and write the seed summary files.

    Writes ``freeze_per_run.csv`` (one row per run, with its run ID),
    ``freeze_seeds.csv`` and ``freeze_seeds.md`` (mean ± std per label) and
    ``freeze_per_epoch_seeds.png`` to ``<out_root>/<name>/``.

    Returns:
        The mean ± std table.
    """
    loaded = {label: [load_run(resolve_run_dir(r)) for r in ids] for label, ids in runs.items()}
    out_dir = os.path.join(out_root, name)
    os.makedirs(out_dir, exist_ok=True)

    per_run = []
    for label, ids in runs.items():
        for run_id, (metrics, history) in zip(ids, loaded[label]):
            row = summarise_run(label, metrics, history)
            row["run_id"] = os.path.basename(os.path.normpath(run_id))
            per_run.append(row)
    pd.DataFrame(per_run).to_csv(os.path.join(out_dir, "freeze_per_run.csv"), index=False)

    table = seed_table(loaded)
    table.to_csv(os.path.join(out_dir, "freeze_seeds.csv"), index=False)
    with open(os.path.join(out_dir, "freeze_seeds.md"), "w", encoding="utf-8") as f:
        f.write(seed_markdown(table))
    plot_freeze_seeds(loaded, os.path.join(out_dir, "freeze_per_epoch_seeds.png"))
    return table


def group_runs(pairs: list[tuple[str, str]]) -> dict[str, list[str]]:
    """``[(label, run), ...]`` -> ``{label: [run, ...]}``, keeping first-seen label order."""
    grouped: dict[str, list[str]] = {}
    for label, run in pairs:
        grouped.setdefault(label, []).append(run)
    return grouped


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
                        help="LABEL=RUN_ID (or run folder); repeat, in table order. "
                             "Repeating a label (one run per seed) gives mean ± std.")
    parser.add_argument("--name", required=True,
                        help="output folder under experiments/figures/ablations/")
    args = parser.parse_args()
    grouped = group_runs(args.run)
    if any(len(ids) > 1 for ids in grouped.values()):
        print(seed_markdown(write_seed_report(grouped, args.name)))
    else:
        table = write_report({label: ids[0] for label, ids in grouped.items()}, args.name)
        print(summary_markdown(table))


if __name__ == "__main__":
    main()
