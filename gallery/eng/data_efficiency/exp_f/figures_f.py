#!/usr/bin/env python3
"""Figures for experiment F from ``analyze_f1.py``'s and ``analyze_f2.py``'s tables.

Writes one figure per sub-experiment to ``results/figures/`` (PDF + PNG each):

- ``f1a``, ``f1b``: each run's within-frame ρ on its unseen frames by arm, with the arm
  means, zero-shot and experiment E-2's unseen-frame ρ;
  family − random for each family; and family − random for each frame, grouped
  by family.
- ``f2a``, ``f2b``: each run's pooled ρ on the test verbs by arm, with the arm
  means, zero-shot and experiment E-2's control.

A sub-experiment whose tables or rows are missing is skipped. matplotlib is not
a project dependency, so run from ``data_efficiency/`` with
``uv run --with matplotlib python -m exp_f.figures_f``.
"""

from __future__ import annotations

import csv
import math
import textwrap
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

BASE = Path(__file__).parent
ANALYSIS = BASE / "results" / "analysis"
OUT = BASE / "results" / "figures"

ARM_COLORS = {"family": "#2a78d6", "random": "#eb6834"}
ARM_LABELS = {"family": "family arm", "random": "random arm"}
INK = "#52514e"
BLACK = "#0b0b0b"
REFERENCE = "#8a8984"
BAND = "#f3f2ee"
FULL_WIDTH = 6.75  # inches
NAMES = {
    "f1a": "F-1a: PCA frame families",
    "f1b": "F-1b: frame-tree families",
    "f2a": "F-2a: PCA verb families",
    "f2b": "F-2b: VerbNet groups",
}

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": BLACK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.grid": True,
        "grid.color": "#e6e5e0",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)

type Row = dict[str, str]


def read_csv(path: Path) -> list[Row]:
    """Read a CSV file into dictionaries (empty if the file is missing)."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig: Figure, name: str) -> None:
    """Write a figure as PDF and PNG."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"{name} -> {OUT}")


def interval(row: Row, key: str = "estimate") -> tuple[float, float, float]:
    """Return a row's estimate and CI bounds for ``key``."""
    low = "ci_low" if key == "estimate" else f"{key}_ci_low"
    high = "ci_high" if key == "estimate" else f"{key}_ci_high"
    return float(row[key]), float(row[low]), float(row[high])


def signed(row: Row, key: str = "estimate") -> str:
    """Format an estimate with its CI, e.g. ``+0.051 [0.018, 0.093]``."""
    est, lo, hi = interval(row, key)
    return f"{est:+.3f} [{lo:.3f}, {hi:.3f}]"


def runs_panel(
    ax: Axes,
    runs: list[Row],
    value: str,
    means: dict[str, Row],
    diff: Row,
    references: list[tuple[str, float]],
    name: str,
    ylabel: str,
) -> None:
    """Plot each run's ρ by arm with arm means and reference lines.

    Parameters
    ----------
    ax
        Axes to draw on.
    runs
        Run rows of one sub-experiment, with ``arm`` and the ``value`` column.
    value
        Column holding the run's ρ.
    means
        Summary row (estimate and CI) of each arm's mean.
    diff
        Summary row of family − random.
    references
        ``(label, ρ)`` reference lines.
    name
        Sub-experiment name, first line of the title.
    ylabel
        The measure, for the y axis.
    """
    for x, arm in enumerate(("family", "random")):
        values = sorted(float(r[value]) for r in runs if r["arm"] == arm)
        offsets = np.linspace(-0.13, 0.13, len(values))
        ax.scatter(
            x + offsets,
            values,
            s=16,
            color=ARM_COLORS[arm],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        est, lo, hi = interval(means[arm])
        ax.errorbar(
            x + 0.3,
            est,
            yerr=[[est - lo], [hi - est]],
            fmt="_",
            color=BLACK,
            markersize=9,
            lw=1,
            capsize=2,
            zorder=4,
        )
        ax.text(x + 0.36, est, f"{est:.3f}", va="center", fontsize=7, color=BLACK)
    for label, level in references:
        ax.axhline(level, color=REFERENCE, ls="--", lw=0.8, zorder=1)
        ax.text(
            1.72,
            level + 0.004,
            f"{label} {level:.3f}",
            ha="right",
            va="bottom",
            fontsize=6.5,
            color=INK,
        )
    levels = [level for _, level in references]
    points = [float(r[value]) for r in runs]
    ax.set_ylim(min(levels + points) - 0.03, max(levels + points) + 0.045)
    ax.set_xlim(-0.4, 1.75)
    ax.set_xticks([0, 1], [ARM_LABELS["family"], ARM_LABELS["random"]])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"{name}\nRuns (dots) and arm means with 95% CI\n"
        f"family − random {signed(diff)}",
        loc="left",
        fontsize=8,
    )


def difference_axis(ax: Axes, rows: list[tuple[str, float, float, float]]) -> None:
    """Plot family − random estimates with CIs, one row per label, top down.

    Parameters
    ----------
    ax
        Axes to draw on.
    rows
        ``(label, estimate, ci_low, ci_high)``; a NaN estimate leaves the row
        empty.
    """
    ys = np.arange(len(rows))[::-1]
    for y, (_, est, lo, hi) in zip(ys, rows, strict=True):
        if math.isnan(est):
            continue
        clear = lo > 0 or hi < 0
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], color=INK, lw=0.9, zorder=2)
        ax.scatter(
            est,
            y,
            s=18,
            facecolor=INK if clear else "white",
            edgecolor=INK,
            linewidth=0.9,
            zorder=3,
        )
    ax.axvline(0, color=BLACK, lw=0.8, zorder=1)
    ax.set_yticks(ys, [label for label, *_ in rows])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("family − random (within-frame ρ)")


def f1(sub: str) -> None:
    """Draw one F-1 sub-experiment's figure.

    Parameters
    ----------
    sub
        ``f1a`` or ``f1b``.
    """
    runs = [r for r in read_csv(ANALYSIS / "f1_runs.csv") if r["sub"] == sub]
    families = [r for r in read_csv(ANALYSIS / "f1_families.csv") if r["sub"] == sub]
    frames = read_csv(ANALYSIS / "f1_frames.csv")
    summary = {r["measure"]: r for r in read_csv(ANALYSIS / "f1_summary.csv")}
    if not runs or f"{sub}_mean_family" not in summary:
        print(f"{sub}: no analysis tables, skipped")
        return

    fig = plt.figure(figsize=(FULL_WIDTH, 7.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1.25, 1])
    runs_panel(
        fig.add_subplot(grid[0, 0]),
        runs,
        "unseen_e1",
        {arm: summary[f"{sub}_mean_{arm}"] for arm in ARM_COLORS},
        summary[f"{sub}_mean_diff_paired_by_frame"],
        [
            ("zero-shot", float(summary["mean_zero_shot"]["estimate"])),
            ("E-2 unseen frame", float(summary["mean_e2_unseen"]["estimate"])),
        ],
        NAMES[sub],
        "within-frame ρ on unseen frames (test verbs)",
    )

    ax = fig.add_subplot(grid[1, 0])
    family_rows = []
    for r in families:
        name = r["name"] or "PCA family"
        label = textwrap.fill(f"F{r['family']} {name} ({r['n_frames']})", 26)
        family_rows.append((label, *interval(r, "family_minus_random")))
    difference_axis(ax, family_rows)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_title("By family (number of frames)", loc="left", fontsize=8)

    ax = fig.add_subplot(grid[:, 1])
    key = f"{sub}_family_minus_random"
    tested = [r for r in frames if r[key] != "nan"]
    tested.sort(key=lambda r: (int(r[f"{sub}_family"]), -float(r[key])))
    difference_axis(ax, [(r["frame"], *interval(r, key)) for r in tested])
    ax.tick_params(axis="y", labelsize=6)
    ys = np.arange(len(tested))[::-1]
    members: dict[int, list[int]] = {}
    for y, r in zip(ys, tested, strict=True):
        members.setdefault(int(r[f"{sub}_family"]), []).append(int(y))
    for i, (family, rows_y) in enumerate(sorted(members.items())):
        if i % 2 == 0:
            ax.axhspan(min(rows_y) - 0.5, max(rows_y) + 0.5, color=BAND, zorder=0)
        ax.text(
            1.01,
            (min(rows_y) + max(rows_y)) / 2,
            f"F{family}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=7,
            color=INK,
        )
    ax.set_title(
        "By frame, grouped by family (filled: 95% CI excludes 0)",
        loc="left",
        fontsize=8,
    )
    fig.tight_layout()
    save(fig, sub)


def f2(sub: str) -> None:
    """Draw one F-2 sub-experiment's figure.

    Parameters
    ----------
    sub
        ``f2a`` or ``f2b``.
    """
    runs = [r for r in read_csv(ANALYSIS / "f2_runs.csv") if r["sub"] == sub]
    summary = {r["measure"]: r for r in read_csv(ANALYSIS / "f2_summary.csv")}
    if not runs or f"{sub}_pooled_family" not in summary:
        print(f"{sub}: no analysis tables, skipped")
        return
    fig, ax = plt.subplots(figsize=(FULL_WIDTH * 0.5, 3.2))
    runs_panel(
        ax,
        runs,
        "pooled_e1",
        {arm: summary[f"{sub}_pooled_{arm}"] for arm in ARM_COLORS},
        summary[f"{sub}_pooled_diff"],
        [
            ("zero-shot", float(summary["zero_shot_pooled"]["estimate"])),
            ("E-2 control", float(summary["e2_control_pooled"]["estimate"])),
        ],
        NAMES[sub],
        "pooled ρ (test verbs × 50 frames)",
    )
    fig.tight_layout()
    save(fig, sub)


def main() -> None:
    """Draw every sub-experiment's figure."""
    for sub in ("f1a", "f1b"):
        f1(sub)
    for sub in ("f2a", "f2b"):
        f2(sub)


if __name__ == "__main__":
    main()
