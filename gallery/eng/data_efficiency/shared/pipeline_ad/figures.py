#!/usr/bin/env python3
"""Paper figures and the primary-result table from ``analyze.py``'s outputs.

Reads ``analysis.out_dir``'s ``curves.csv`` and ``contrasts.csv`` (and, for the
scatter, the per-sentence scores) and writes to ``figures.out_dir`` (default
``results/figures/``), one set per experiment family F (A: pair classifier;
B: per-sentence scorer; ``figures.family_names`` renames a family, e.g. B -> C).
The test sets are ``analysis.groups``, in order:

- ``curves_F.pdf``: E1 by rating budget, R 1 vs R 5 with 95% CIs, against the
  zero-shot score and the human noise ceiling; one row per test set, one
  column per model;
- ``depth_F.pdf``: R 1 - R 5 in E1 at each matched budget (the primary contrast),
  per test set and model;
- ``scatter_F.pdf``: gold rating vs model score on the first test set, zero-shot
  and one trained run (``--cell``, ``--seed``), per model;
- ``depth_table_F.tex``: R 1 - R 5 on the first test set as a booktabs table.

Each figure is also written as a PNG for quick viewing. matplotlib is not a
project dependency, so run with ``uv run --with matplotlib python figures.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from analyze import load_sentences, read_scores  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from bead.cli.display import print_success  # noqa: E402

# test set -> label; its number within a family (A-1, B-2, ...) is its
# position in analysis.groups
TEST_LABELS = {
    "test_simple": "simple frames",
    "test_pp": "PP frames",
    "test_train": "training frames",
    "test_near": "near frames",
    "test_far": "far frames",
}
TRAINERS = {"A": "pair", "B": "bt"}
DEPTH_COLORS = {1: "#1f77b4", 5: "#d62728"}
DEPTH_LABELS = {1: "R1 (wide + shallow)", 5: "R5 (deep + narrow)"}
FULL_WIDTH = 6.75  # inches: a two-column paper's text width

type Row = dict[str, str]


def load_config(config_path: Path) -> dict[str, object]:
    """Load the YAML configuration file."""
    with open(config_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_csv(path: Path) -> list[Row]:
    """Read a CSV file into dictionaries."""
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def full_pool_size(conditions_path: Path) -> int | None:
    """Ratings in the full Experiment 1 pool (where ``all`` sits on the x-axis)."""
    with open(conditions_path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["budget"] == "all" and row["experiment"] == "exp1":
                return len(row["rating_ids"])
    return None


def style() -> None:
    """Small fonts and thin lines for print."""
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.2,
            "pdf.fonttype": 42,  # embed TrueType, as most venues require
        }
    )


def save(fig: Figure, out_dir: Path, name: str) -> None:
    """Write a figure as PDF and PNG."""
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def depth_budgets(rows: list[Row]) -> list[str]:
    """Return the depth contrast's matched budgets, ascending."""
    return [str(b) for b in sorted({int(r["budget"]) for r in rows})]


def budget_label(budget: str) -> str:
    """``1400`` -> ``1,400``."""
    return f"{int(budget):,}"


def budget_x(budget: str, full: int | None) -> float:
    """Return the number of ratings a budget stands for."""
    return float(full if budget == "all" and full else budget)


def curves_figure(
    curves: list[Row],
    models: list[str],
    full: int | None,
    family: str,
    groups: list[str],
    name: str,
) -> Figure:
    """E1 by budget: one row per test set, one column per model."""
    rows = [r for r in curves if r["metric"] == "e1" and r["family"] == family]
    fig, axes = plt.subplots(
        len(groups),
        len(models),
        figsize=(max(FULL_WIDTH / 2, FULL_WIDTH * len(models) / 2), 1.9 * len(groups)),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for i, group in enumerate(groups):
        for j, model in enumerate(models):
            ax: Axes = axes[i][j]
            mine = [r for r in rows if r["group"] == group and r["model"] == model]
            zero = next(r for r in mine if r["kind"] == "zero_shot")
            ax.axhspan(
                float(zero["ceiling_low"]),
                float(zero["ceiling_high"]),
                color="0.85",
                lw=0,
            )
            ax.axhline(float(zero["ceiling"]), color="0.4", lw=0.8)
            ax.axhline(float(zero["estimate"]), color="0.4", lw=0.8, ls="--")
            for depth, color in DEPTH_COLORS.items():
                points = sorted(
                    (
                        (budget_x(r["budget"], full), r)
                        for r in mine
                        if r["kind"] == "trained" and int(r["depth"]) == depth
                    ),
                    key=lambda p: p[0],
                )
                x = [p[0] for p in points]
                ax.fill_between(
                    x,
                    [float(p[1]["ci_low"]) for p in points],
                    [float(p[1]["ci_high"]) for p in points],
                    color=color,
                    alpha=0.18,
                    lw=0,
                )
                ax.plot(
                    x,
                    [float(p[1]["estimate"]) for p in points],
                    "o-",
                    color=color,
                    ms=3,
                    label=DEPTH_LABELS[depth],
                )
            ax.set_xscale("log")
            ticks = sorted(
                {budget_x(r["budget"], full) for r in mine if r["depth"] != "0"}
            )
            ax.set_xticks(ticks)
            # budgets from 600 up sit close together on a log axis, so every
            # other one after 600 keeps its tick but loses its label
            budgets = ticks[:-1] if full else ticks
            ax.set_xticklabels(
                [
                    ""
                    if full and k > 0 and k % 2 == 0
                    else f"{t / 1000:g}k"
                    if t >= 1000
                    else f"{t:.0f}"
                    for k, t in enumerate(budgets)
                ]
                + ([f"all\n({full:,})"] if full else [])
            )
            ax.minorticks_off()
            if i == 0:
                ax.set_title(model)
            if j == 0:
                label = TEST_LABELS.get(group, group)
                ax.set_ylabel(f"{name}-{i + 1} · {label}\nE1 (Spearman)")
            if i == len(groups) - 1:
                ax.set_xlabel("ratings in training data")
            ax.text(
                0.99, float(zero["ceiling"]), "human ceiling",
                transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6,
                color="0.3",
            )  # fmt: skip
            ax.text(
                0.99, float(zero["estimate"]), "zero-shot",
                transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6,
                color="0.3",
            )  # fmt: skip
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def depth_figure(
    contrasts: list[Row], models: list[str], family: str, groups: list[str], name: str
) -> Figure:
    """R 1 - R 5 in E1 per budget, one panel per test set."""
    rows = [
        r
        for r in contrasts
        if r["contrast"] == "depth" and r["metric"] == "e1" and r["family"] == family
    ]
    budgets = depth_budgets(rows)
    fig, axes = plt.subplots(
        1, len(groups), figsize=(FULL_WIDTH, 2.2), sharey=True, squeeze=False
    )
    offsets = np.linspace(-0.15, 0.15, len(models))
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    for i, (ax, group) in enumerate(zip(axes[0], groups, strict=True)):
        ax.axhline(0, color="0.4", lw=0.8)
        for k, model in enumerate(models):
            mine = {
                r["budget"]: r
                for r in rows
                if r["group"] == group and r["model"] == model
            }
            x = np.arange(len(budgets)) + offsets[k]
            est = np.array([float(mine[b]["estimate"]) for b in budgets])
            low = np.array([float(mine[b]["ci_low"]) for b in budgets])
            high = np.array([float(mine[b]["ci_high"]) for b in budgets])
            ax.errorbar(
                x,
                est,
                yerr=[est - low, high - est],
                fmt=markers[k % len(markers)],
                ms=3.5,
                capsize=2,
                lw=0.9,
                color=f"C{k}",
                label=model,
            )
        ax.set_xticks(range(len(budgets)))
        ax.set_xticklabels([budget_label(b) for b in budgets])
        label = TEST_LABELS.get(group, group)
        # three panels leave no room for the title on one line
        joiner = "\n" if len(groups) > 2 else ", "
        ax.set_title(f"{name}-{i + 1}: {label}{joiner}held-out verbs")
        ax.set_xlabel("ratings in training data")
    axes[0][0].set_ylabel("E1: R1 − R5")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(models), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def scatter_figure(
    base_dir: Path,
    config: dict[str, object],
    models: list[str],
    cell: str,
    seed: int,
    family: str,
    group: str,
) -> Figure:
    """Gold vs score on one test set: zero-shot (top), one trained run (bottom)."""
    paths: dict[str, str] = config["paths"]  # type: ignore[assignment]
    analysis: dict[str, object] = config["analysis"]  # type: ignore[assignment]
    rows = [
        r
        for r in load_sentences(base_dir / paths["sentences"])
        if r["groups"].get("exp1") == group  # type: ignore[union-attr]
    ]
    cells = [(str(r["verb"]), str(r["frame"])) for r in rows]
    gold = np.array([float(r["responsenorm"]) for r in rows])  # type: ignore[arg-type]
    frames = sorted({c[1] for c in cells})
    # many frames: one color and no legend
    many = len(frames) > 10
    depth, budget = cell.split("_")
    condition = f"exp1_n{budget}_{depth}_s{seed}"
    size = budget if budget == "all" else f"{int(budget):,}"
    fig, axes = plt.subplots(2, len(models), figsize=(FULL_WIDTH, 4.2), squeeze=False)
    for j, model in enumerate(models):
        sources = [
            (
                "zero-shot",
                read_scores(
                    base_dir / str(analysis["zero_shot_dir"]) / model / "scores.jsonl",
                    "logprob_sum",
                ),
            ),
            (
                f"{depth.upper()}, {size} ratings (seed {seed})",
                read_scores(
                    base_dir
                    / config["paths"]["runs_dirs"][TRAINERS[family]]  # type: ignore[index]
                    / f"{condition}__{model}"
                    / "scores.jsonl",
                    "score",
                ),
            ),
        ]
        for i, (label, scores) in enumerate(sources):
            ax: Axes = axes[i][j]
            y = np.array([scores[c] for c in cells])
            for k, frame in enumerate(frames):
                mask = np.array([c[1] == frame for c in cells])
                ax.scatter(
                    gold[mask],
                    y[mask],
                    s=4,
                    alpha=0.6,
                    color="C0" if many else f"C{k}",
                    lw=0,
                    label=frame,
                )
            rho = spearmanr(gold, y).statistic
            ax.set_title(f"{model}: {label}, ρ = {rho:.3f}")
            ax.set_xlabel("gold rating (responsenorm)")
            trained_label = (
                "mean win probability"
                if TRAINERS[family] == "pair"
                else "Bradley–Terry score"
            )
            ax.set_ylabel("log-probability" if i == 0 else trained_label)
    if not many:
        axes[0][0].legend(frameon=False, markerscale=2, loc="upper left")
    fig.tight_layout()
    return fig


def depth_table(
    contrasts: list[Row], models: list[str], family: str, group: str
) -> str:
    """Format R 1 - R 5 in E1 on one test set as a booktabs table."""
    rows = {
        (r["model"], r["budget"]): r
        for r in contrasts
        if r["contrast"] == "depth"
        and r["family"] == family
        and r["metric"] == "e1"
        and r["group"] == group
    }
    budgets = depth_budgets(list(rows.values()))

    def cell(r: Row) -> str:
        # math mode, so the sign prints as a minus, not a hyphen
        est, low, high = (float(r[k]) for k in ("estimate", "ci_low", "ci_high"))
        return f"${est:+.3f}$ [${low:+.3f}$, ${high:+.3f}$]"

    lines = [
        r"\begin{tabular}{l" + "c" * len(budgets) + "}",
        r"\toprule",
        "Model & " + " & ".join(budget_label(b) for b in budgets) + r" \\",
        r"\midrule",
        *(
            f"{m} & " + " & ".join(cell(rows[(m, b)]) for b in budgets) + r" \\"
            for m in models
        ),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def main(args: argparse.Namespace) -> None:
    """Write every figure and the table.

    Parameters
    ----------
    args
        Parsed command-line arguments.
    """
    base_dir = args.config.resolve().parent
    config = load_config(args.config)
    paths: dict[str, str] = config["paths"]  # type: ignore[assignment]
    analysis: dict[str, object] = config["analysis"]  # type: ignore[assignment]
    grid: dict[str, object] = config["grid"]  # type: ignore[assignment]
    models = [str(m).split("/")[-1] for m in grid["models"]]  # type: ignore[union-attr]
    figures: dict[str, object] = config.get("figures") or {}  # type: ignore[assignment]
    names: dict[str, str] = figures.get("family_names") or {}  # type: ignore[assignment]
    groups_by_experiment: dict[str, list[str]] = analysis["groups"]  # type: ignore[assignment]
    groups = [g for names_ in groups_by_experiment.values() for g in names_]
    in_dir = base_dir / str(analysis["out_dir"])
    out_dir = base_dir / str(figures.get("out_dir", "results/figures"))
    out_dir.mkdir(parents=True, exist_ok=True)
    curves = read_csv(in_dir / "curves.csv")
    contrasts = read_csv(in_dir / "contrasts.csv")
    full = full_pool_size(base_dir / paths["conditions"])

    style()
    families = sorted({r["family"] for r in curves})
    for f in families:
        n = names.get(f, f)
        save(curves_figure(curves, models, full, f, groups, n), out_dir, f"curves_{n}")
        save(depth_figure(contrasts, models, f, groups, n), out_dir, f"depth_{n}")
        save(
            scatter_figure(
                base_dir, config, models, args.cell, args.seed, f, groups[0]
            ),
            out_dir,
            f"scatter_{n}",
        )
        table = depth_table(contrasts, models, f, groups[0])
        (out_dir / f"depth_table_{n}.tex").write_text(table)
    print_success(
        f"Wrote curves, depth, scatter (PDF + PNG) and depth_table.tex for "
        f"{', '.join(names.get(f, f) for f in families)} to {out_dir}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paper figures from the analysis")
    parser.add_argument(
        "--config", type=Path, required=True, help="an experiment's config"
    )
    parser.add_argument(
        "--cell", default="r1_1400", help="trained cell in the scatter, e.g. r5_all"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of that run")
    main(parser.parse_args())
