#!/usr/bin/env python3
"""Figures for experiment E-1 from ``analyze_cv.py``'s outputs and the run scores.

Writes to ``results/figures/`` (PDF + PNG each):

- ``e_summary``: held-out pooled and within-frame ρ of the trained models
  (fold mean, each fold, the fold-0 replicates) against the frame-mean and
  zero-shot baselines;
- ``e_frames``: per-frame held-out ρ against zero-shot (frames sorted by
  held-out ρ);
- ``e_agreement``: per fold, the held-out model's agreement with the nine
  models that trained on its verbs vs those nine's agreement with each other;
- ``e_scatter``: gold rating vs zero-shot and vs held-out model score over all
  50k sentences (each sentence scored by the model that did not see its verb);
- ``e_model_corr``: Spearman between every pair of models (zero-shot, the 10
  fold models, the fold-0 replicates) on all 50k sentences, and the scores of
  the least-agreeing trained pair.

matplotlib is not a project dependency, so run from ``data_efficiency/`` with
``uv run --with matplotlib python -m exp_e.e1.figures_e1``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from exp_e.e1.analyze_cv import (  # noqa: E402
    Grid,
    load_jsonl,
    load_scores,
    spearman,
    zscore,
)

BASE = Path(__file__).parent
ANALYSIS = BASE / "results" / "analysis"
RUNS = BASE / "results" / "runs"
OUT = BASE / "results" / "figures"

TRAINED = "#2a78d6"
ZERO = "#eb6834"
BASELINE = "#8a8984"
INK = "#52514e"
VOICE_COLORS = {"active": "#52514e", "passive": "#6250d6", "parenthetical": "#1baf7a"}
FULL_WIDTH = 6.75  # inches

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": "#0b0b0b",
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
    """Read a CSV file into dictionaries."""
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig: Figure, name: str) -> None:
    """Write a figure as PDF and PNG."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def summary(folds: list[Row], agreement: list[Row]) -> None:
    """Held-out pooled and within-frame ρ against the baselines."""
    get = {(r["fold"], r["metric"]): r for r in folds}
    reps = {r["measure"]: r for r in agreement}
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.4))
    for ax, metric in zip(axes, ["e1", "e4"], strict=True):
        bars: list[tuple[str, Row | None, str]] = [
            (
                "frame mean",
                get[("mean", "frame_mean_e1")] if metric == "e1" else None,
                BASELINE,
            )
        ]
        bars.append(("zero-shot BERT", get[("mean", f"zero_shot_{metric}")], ZERO))
        bars.append(("trained, held-out verbs", get[("mean", metric)], TRAINED))
        ys = np.arange(len(bars))[::-1]
        for y, (_, row, color) in zip(ys, bars, strict=True):
            if row is None:
                ax.text(
                    0.01,
                    y,
                    "undefined (constant within a frame)",
                    va="center",
                    color=INK,
                    fontsize=7,
                )
                continue
            est = float(row["estimate"])
            lo, hi = float(row["ci_low"]), float(row["ci_high"])
            ax.barh(y, est, height=0.55, color=color, alpha=0.9)
            ax.errorbar(
                est, y, xerr=[[est - lo], [hi - est]], color="#0b0b0b", lw=1, capsize=2
            )
            ax.text(
                0.015, y, f"{est:.3f}", va="center", color="white", fontweight="bold"
            )
        fold_values = [float(get[(str(k), metric)]["estimate"]) for k in range(10)]
        ax.scatter(
            fold_values,
            np.full(10, ys[-1]) + 0.42,
            s=9,
            color=TRAINED,
            edgecolor="white",
            lw=0.4,
            zorder=3,
            label="each fold",
        )
        rep_values = [
            float(reps[f"rerun_{metric}_rep{r}"]["estimate"]) for r in range(3)
        ]
        ax.scatter(
            rep_values,
            np.full(3, ys[-1]) - 0.42,
            s=12,
            marker="D",
            color="#0b0b0b",
            zorder=3,
            label="fold-0 replicates",
        )
        ax.set_yticks(ys, [b[0] for b in bars])
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.75, len(bars) - 0.4)
        if metric == "e4":
            ax.set_yticklabels([])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(
            "Spearman over all held-out sentences"
            if metric == "e1"
            else "Spearman over verbs within each frame, mean over frames"
        )
        ax.set_title(
            "Pooled ρ" if metric == "e1" else "Within-frame ρ",
            loc="left",
            fontweight="bold",
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        fontsize=7,
        bbox_to_anchor=(0.55, 1.06),
    )
    save(fig, "e_summary")


def frames(frame_rows: list[Row], voice: dict[str, str]) -> None:
    """Per-frame held-out ρ vs zero-shot."""
    rows = sorted(frame_rows, key=lambda r: float(r["heldout_e1"]))
    held = np.array([float(r["heldout_e1"]) for r in rows])
    zero = np.array([float(r["zero_shot_e1"]) for r in rows])
    names = [r["frame"] for r in rows]
    fig, ax = plt.subplots(figsize=(FULL_WIDTH * 0.62, 7.2))
    y = np.arange(len(rows))
    ax.hlines(y, zero, held, color="#c9c8c2", lw=1.2)
    ax.scatter(zero, y, s=14, color=ZERO, label="zero-shot BERT", zorder=3)
    ax.scatter(held, y, s=14, color=TRAINED, label="trained, held-out verbs", zorder=3)
    ax.set_yticks(y, names, fontsize=6)
    for tick, name in zip(ax.get_yticklabels(), names, strict=True):
        tick.set_color(VOICE_COLORS[voice[name]])
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("within-frame ρ (Spearman over its 1,000 verbs)")
    ax.set_title("Per frame, sorted by held-out ρ", loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.065), ncol=2, fontsize=7)
    ax.text(
        0.0,
        -0.1,
        "frame labels: gray = active, violet = passive, green = parenthetical",
        transform=ax.transAxes,
        fontsize=6,
        color=INK,
        va="top",
    )
    fig.tight_layout()
    save(fig, "e_frames")


def agreement(rows: list[Row]) -> None:
    """Held-out vs seen agreement per fold."""
    per_fold = sorted(
        (r for r in rows if r["measure"] == "fold"),
        key=lambda r: int(r["model_a"] or r["model_b"] or 0),
    )
    measures = {r["measure"]: r for r in rows}
    folds = list(range(len(per_fold)))
    held = [float(r["heldout_vs_seen"]) for r in per_fold]
    seen = [float(r["seen_pairwise_mean"]) for r in per_fold]
    fig, ax = plt.subplots(figsize=(FULL_WIDTH * 0.62, 2.5))
    ax.vlines(folds, held, seen, color="#c9c8c2", lw=1.2)
    ax.scatter(
        folds,
        seen,
        s=20,
        color=BASELINE,
        zorder=3,
        label="seen vs seen: the 9 models that trained on the verbs",
    )
    ax.scatter(
        folds,
        held,
        s=20,
        color=TRAINED,
        zorder=3,
        label="held-out vs seen: fold k's model vs each of the 9",
    )
    rep = float(measures["rerun_pairwise"]["estimate"])
    ax.axhline(rep, color="#0b0b0b", ls="--", lw=1)
    ax.text(
        len(folds) - 0.6,
        rep + 0.003,
        f"fold-0 replicates (same verbs) {rep:.3f}",
        ha="right",
        va="bottom",
        color=INK,
    )
    diff = measures["heldout_minus_seen"]
    ax.text(
        0.0,
        0.03,
        f"mean difference {float(diff['estimate']):+.3f} "
        f"[{float(diff['ci_low']):+.3f}, {float(diff['ci_high']):+.3f}]",
        transform=ax.transAxes,
        color="#0b0b0b",
    )
    ax.set_xticks(folds, [str(k) for k in folds])
    ax.set_xlabel("fold (its 100 verbs × 50 frames)")
    ax.set_ylabel("mean pairwise Spearman")
    ax.set_ylim(0.82, 0.95)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), fontsize=6.5)
    save(fig, "e_agreement")


def scatter(grid: Grid) -> None:
    """Gold vs zero-shot and vs held-out score over all sentences."""
    held = np.full_like(grid.gold, np.nan)
    for k in range(10):
        scores = zscore(load_scores(RUNS / f"fold{k}" / "scores.jsonl", grid))
        held[grid.fold == k] = scores[grid.fold == k]
    zero_path = BASE / "results" / "zero_shot" / "bert-base-uncased" / "scores.jsonl"
    zero = zscore(load_scores(zero_path, grid, "logprob_sum"))
    ok = ~np.isnan(grid.gold)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.9), sharey=True)
    panels = [
        ("a  Zero-shot BERT (PLL)", zero, ZERO, "zero-shot score (z)"),
        ("b  Trained, held-out verbs", held, TRAINED, "model score (z)"),
    ]
    for ax, (title, x, color, xlabel) in zip(axes, panels, strict=True):
        cmap = mpl.colors.LinearSegmentedColormap.from_list("c", ["#fcfcfb", color])
        hb = ax.hexbin(
            x[ok],
            grid.gold[ok],
            gridsize=45,
            cmap=cmap,
            bins="log",
            mincnt=1,
            linewidths=0,
        )
        ax.text(
            0.03,
            0.96,
            f"pooled ρ = {spearman(x[ok], grid.gold[ok]):.3f}",
            transform=ax.transAxes,
            va="top",
            color="#0b0b0b",
        )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.grid(visible=False)
        fig.colorbar(hb, ax=ax, label="sentences (log)", pad=0.02)
    axes[0].set_ylabel("gold (normalized rating)")
    fig.tight_layout()
    save(fig, "e_scatter")


def model_corr(grid: Grid) -> None:
    """Spearman between every pair of models on all sentences, with zero-shot."""
    zero_path = BASE / "results" / "zero_shot" / "bert-base-uncased" / "scores.jsonl"
    models = {"zero-shot": load_scores(zero_path, grid, "logprob_sum")}
    for k in range(10):
        models[f"fold {k}"] = load_scores(RUNS / f"fold{k}" / "scores.jsonl", grid)
        if k == 0:
            for r in (1, 2):
                path = RUNS / f"fold0_rep{r}" / "scores.jsonl"
                models[f"fold 0 rep {r}"] = load_scores(path, grid)
    names = list(models)
    flat = np.array([models[n].ravel() for n in names])
    ranks = np.array([np.argsort(np.argsort(x)) for x in flat], dtype=float)
    corr = np.corrcoef(ranks)

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(FULL_WIDTH, 3.6), gridspec_kw={"width_ratios": [1.45, 1]}
    )
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#104281"]
    )
    im = ax.imshow(corr, cmap=cmap, vmin=0.4, vmax=1.0)
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            ax.text(
                j,
                i,
                f"{corr[i, j]:.2f}"[1:],
                ha="center",
                va="center",
                fontsize=5,
                color="white" if corr[i, j] > 0.8 else "#0b0b0b",
            )
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.grid(visible=False)
    for edge in (0.5, 3.5):  # zero-shot | fold-0 trio | other folds
        ax.axhline(edge, color="#0b0b0b", lw=0.6)
        ax.axvline(edge, color="#0b0b0b", lw=0.6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="Spearman, 50k sentences")
    trained = corr[1:, 1:][np.triu_indices(len(names) - 1, 1)]
    zero_row = corr[0, 1:]
    ax.set_title(
        f"a  Trained vs trained {trained.min():.2f}–{trained.max():.2f};"
        f" zero-shot vs trained {zero_row.min():.2f}–{zero_row.max():.2f}",
        loc="left",
        fontweight="bold",
        fontsize=7,
    )

    sub = corr[1:, 1:].copy()
    np.fill_diagonal(sub, np.inf)
    i, j = np.unravel_index(np.argmin(sub), sub.shape)
    a, b = names[i + 1], names[j + 1]
    xa, xb = zscore(models[a].ravel()), zscore(models[b].ravel())
    hcmap = mpl.colors.LinearSegmentedColormap.from_list("c", ["#fcfcfb", TRAINED])
    bx.hexbin(xa, xb, gridsize=45, cmap=hcmap, bins="log", mincnt=1, linewidths=0)
    bx.text(
        0.04,
        0.96,
        f"Spearman {sub[i, j]:.3f}",
        transform=bx.transAxes,
        va="top",
        color="#0b0b0b",
    )
    bx.set_xlabel(f"{a} score (z)")
    bx.set_ylabel(f"{b} score (z)")
    bx.set_aspect("equal")
    bx.grid(visible=False)
    bx.set_title(
        "b  The least-agreeing trained pair", loc="left", fontweight="bold", fontsize=7
    )
    fig.tight_layout()
    save(fig, "e_model_corr")


def main() -> None:
    """Write every figure."""
    folds = read_csv(ANALYSIS / "folds.csv")
    agree = read_csv(ANALYSIS / "agreement.csv")
    sentences = load_jsonl(BASE / "items" / "sentences.jsonl")
    voice: dict[str, str] = {}
    for r in sentences:
        frame = str(r["frame"])
        voice[frame] = "parenthetical" if frame.startswith("S,") else str(r["voice"])
    summary(folds, agree)
    frames(read_csv(ANALYSIS / "frames.csv"), voice)
    agreement(agree)
    grid = Grid(sentences)
    scatter(grid)
    model_corr(grid)
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
