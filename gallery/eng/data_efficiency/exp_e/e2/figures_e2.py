#!/usr/bin/env python3
"""Figures for experiment E-2 from ``analyze_e2.py``'s tables.

Writes to ``results/figures/`` (PDF + PNG each):

- ``e2_summary``: mean within-frame ρ over the 50 held-out frames on the test verbs for
  the frame models (frame unseen) and the control (frame seen), against the
  verb-mean and zero-shot baselines, with the cost;
- ``e2_frames``: per frame, unseen- and seen-frame ρ next to zero-shot, and
  the cost with its CI (frames sorted by cost);
- ``e2_nearest``: each frame's cost against its highest correlation with
  another frame over the training verbs;
- ``e2_agreement``: per frame, the frame model's agreement with the models that
  saw the frame vs their agreement with each other, and the frame model's seed
  agreement vs the control's.

Frame labels are colored by voice (from experiment E-1's sentences). matplotlib
is not a project dependency, so run from ``data_efficiency/`` with
``uv run --with matplotlib python -m exp_e.e2.figures_e2``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from exp_e.e1.analyze_cv import load_jsonl  # noqa: E402

BASE = Path(__file__).parent
ANALYSIS = BASE / "results" / "analysis"
OUT = BASE / "results" / "figures"
SENTENCES = BASE.parent / "e1" / "items" / "sentences.jsonl"

UNSEEN = "#2a78d6"
ZERO = "#eb6834"
SEEN = "#0b0b0b"
SEEN_BAR = "#1baf7a"  # the control's bar in e2_summary, light enough to show its CI
BASELINE = "#8a8984"
INK = "#52514e"
MUTED = "#c9c8c2"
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


def col(rows: list[Row], key: str) -> np.ndarray:
    """One column as floats."""
    return np.array([float(r[key]) for r in rows])


def color_frame_labels(ax: Axes, names: list[str], voice: dict[str, str]) -> None:
    """Color the y tick labels by the frame's voice."""
    for tick, name in zip(ax.get_yticklabels(), names, strict=True):
        tick.set_color(VOICE_COLORS[voice[name]])


def voice_note(fig: Figure) -> None:
    """Explain the frame-label colors at the bottom of the figure."""
    fig.text(
        0.01,
        -0.01,
        "frame labels: gray = active, violet = passive, green = parenthetical",
        fontsize=6,
        color=INK,
        va="top",
    )


def summary(rows: list[Row]) -> None:
    """Mean within-frame ρ over the held-out frames against baselines, and the cost."""
    get = {r["measure"]: r for r in rows}
    bars = [
        ("verb-mean baseline", "mean_verb_mean", BASELINE),
        ("zero-shot BERT", "mean_zero_shot", ZERO),
        ("frame unseen (frame model)", "mean_unseen", UNSEEN),
        ("frame seen (control)", "mean_seen", SEEN_BAR),
    ]
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(FULL_WIDTH, 2.3), gridspec_kw={"width_ratios": [2.4, 1]}
    )
    ys = np.arange(len(bars))[::-1]
    for y, (_, key, color) in zip(ys, bars, strict=True):
        est, lo, hi = (float(get[key][k]) for k in ("estimate", "ci_low", "ci_high"))
        ax.barh(y, est, height=0.55, color=color)
        ax.errorbar(
            est, y, xerr=[[est - lo], [hi - est]], color="#0b0b0b", lw=1, capsize=2
        )
        ax.text(0.015, y, f"{est:.3f}", va="center", color="white", fontweight="bold")
    ax.set_yticks(ys, [b[0] for b in bars])
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("within-frame ρ (test verbs), mean over the 50 frames")
    ax.set_title(
        "a  Within-frame ρ on the held-out frame", loc="left", fontweight="bold"
    )

    cost = get["mean_cost"]
    est, lo, hi = (float(cost[k]) for k in ("estimate", "ci_low", "ci_high"))
    bx.axvline(0, color=INK, lw=0.8)
    bx.errorbar(
        est, 0, xerr=[[est - lo], [hi - est]], fmt="o", color=UNSEEN, ms=6, capsize=3
    )
    bx.text(
        est,
        0.25,
        f"{est:+.3f}\n[{lo:+.3f}, {hi:+.3f}]",
        ha="center",
        va="bottom",
        color="#0b0b0b",
    )
    kept = get["retained_share_of_means"]
    bx.text(
        0.5,
        0.12,
        "share of the control's gain over zero-shot kept:\n"
        + "{:.2f} [{:.2f}, {:.2f}]".format(
            *(float(kept[k]) for k in ("estimate", "ci_low", "ci_high"))
        ),
        transform=bx.transAxes,
        ha="center",
        fontsize=6.5,
        color=INK,
    )
    bx.set_xlim(-0.06, 0.02)
    bx.set_ylim(-0.9, 1.0)
    bx.set_yticks([])
    bx.spines["left"].set_visible(False)
    bx.grid(axis="y", visible=False)
    bx.set_xlabel("unseen − seen")
    bx.set_title("b  Cost of the unseen frame", loc="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "e2_summary")


def frames(rows: list[Row], voice: dict[str, str]) -> None:
    """Per-frame ρ and cost, sorted by cost."""
    rows = sorted(rows, key=lambda r: float(r["cost"]), reverse=True)
    names = [r["frame"] for r in rows]
    unseen, seen = col(rows, "unseen"), col(rows, "seen")
    zero = col(rows, "zero_shot")
    cost, lo, hi = (
        col(rows, "cost"),
        col(rows, "cost_ci_low"),
        col(rows, "cost_ci_high"),
    )
    y = np.arange(len(rows))
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(FULL_WIDTH, 7.4),
        sharey=True,
        gridspec_kw={"width_ratios": [1.5, 1]},
    )
    ax.hlines(y, zero, np.maximum(unseen, seen), color=MUTED, lw=1)
    ax.scatter(zero, y, s=14, color=ZERO, label="zero-shot BERT", zorder=3)
    ax.scatter(
        seen,
        y,
        s=22,
        facecolor="white",
        edgecolor=SEEN,
        lw=1,
        label="frame seen (control)",
        zorder=3,
    )
    ax.scatter(
        unseen, y, s=14, color=UNSEEN, label="frame unseen (frame model)", zorder=4
    )
    ax.set_yticks(y, names, fontsize=6)
    color_frame_labels(ax, names, voice)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("within-frame ρ (Spearman over the 200 test verbs)")
    ax.set_title("a  Per held-out frame", loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.06), ncol=2, fontsize=6.5)

    clear = hi < 0
    bx.axvline(0, color=INK, lw=0.8)
    for mask, color, label in (
        (~clear, BASELINE, "CI includes 0"),
        (clear, UNSEEN, "CI below 0"),
    ):
        bx.errorbar(
            cost[mask],
            y[mask],
            xerr=[cost[mask] - lo[mask], hi[mask] - cost[mask]],
            fmt="o",
            ms=3.5,
            color=color,
            elinewidth=1,
            capsize=0,
            label=label,
        )
    for i in np.flatnonzero(clear):
        bx.text(
            lo[i] - 0.006,
            y[i],
            f"{cost[i]:+.2f}",
            ha="right",
            va="center",
            fontsize=6,
            color="#0b0b0b",
        )
    bx.grid(axis="y", visible=False)
    bx.set_xlabel("cost: unseen − seen ρ (95% CI)")
    bx.set_title("b  Cost, sorted", loc="left", fontweight="bold")
    bx.set_xlim(min(lo.min() - 0.08, -0.05), max(hi.max() + 0.01, 0.02))
    bx.legend(loc="upper left", bbox_to_anchor=(0.0, -0.06), fontsize=6.5)
    fig.tight_layout()
    voice_note(fig)
    save(fig, "e2_frames")


def nearest(rows: list[Row], summary_rows: list[Row], voice: dict[str, str]) -> None:
    """Cost against the frame's highest correlation with another frame."""
    near, cost = col(rows, "nearest_r"), col(rows, "cost")
    clear = col(rows, "cost_ci_high") < 0
    fig, ax = plt.subplots(figsize=(FULL_WIDTH * 0.62, 3.0))
    ax.axhline(0, color=INK, lw=0.8)
    for v, color in VOICE_COLORS.items():
        idx = [i for i, r in enumerate(rows) if voice[r["frame"]] == v]
        ax.scatter(
            near[idx],
            cost[idx],
            s=18,
            color=color,
            edgecolor="white",
            lw=0.5,
            label=v,
            zorder=3,
        )
    for i in np.flatnonzero(clear):
        ax.annotate(
            rows[i]["frame"],
            (near[i], cost[i]),
            xytext=(4, -1),
            textcoords="offset points",
            fontsize=6,
            color="#0b0b0b",
            va="center",
        )
    rho = next(
        float(r["estimate"])
        for r in summary_rows
        if r["measure"] == "cost_vs_nearest_r_spearman_over_frames"
    )
    assert abs(rho - spearmanr(cost, near).statistic) < 1e-9
    ax.text(
        0.97,
        0.36,
        f"Spearman over frames = {rho:.2f}\nlabeled: cost CI below 0",
        transform=ax.transAxes,
        ha="right",
        color="#0b0b0b",
        fontsize=7,
    )
    ax.set_xlabel("highest correlation with another frame (training verbs)")
    ax.set_ylabel("cost: unseen − seen within-frame ρ")
    ax.set_title(
        "Frames without a close neighbour cost more", loc="left", fontweight="bold"
    )
    ax.legend(loc="lower right", fontsize=7)
    save(fig, "e2_nearest")


def agreement(rows: list[Row], voice: dict[str, str]) -> None:
    """Held-out vs seen agreement per frame, and seed agreement."""
    per: dict[str, dict[str, float]] = {}
    means: dict[str, Row] = {}
    for r in rows:
        if r["frame"] == "mean":
            means[r["measure"]] = r
        else:
            per.setdefault(r["frame"], {})[r["measure"]] = float(r["estimate"])
    names = sorted(
        per, key=lambda f: per[f]["heldout_vs_seen"] - per[f]["seen_pairwise"]
    )
    held = np.array([per[f]["heldout_vs_seen"] for f in names])
    seen = np.array([per[f]["seen_pairwise"] for f in names])
    y = np.arange(len(names))
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(FULL_WIDTH, 7.0),
        gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.5},
    )
    ax.hlines(y, held, seen, color=MUTED, lw=1.2)
    ax.scatter(
        seen,
        y,
        s=16,
        color=BASELINE,
        zorder=3,
        label="seen vs seen: the models that saw the frame",
    )
    ax.scatter(
        held,
        y,
        s=16,
        color=UNSEEN,
        zorder=3,
        label="unseen vs seen: the frame model vs each of them",
    )
    ax.set_yticks(y, names, fontsize=6)
    color_frame_labels(ax, names, voice)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean pairwise Spearman on the frame's test sentences")
    diff = means["heldout_minus_seen"]
    ax.set_title(
        f"a  Agreement, by gap\n(mean gap {float(diff['estimate']):+.3f})",
        loc="left",
        fontweight="bold",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.06), fontsize=6.5)

    sh = np.array([per[f]["seed_agreement_heldout"] for f in names])
    sc = np.array([per[f]["seed_agreement_control"] for f in names])
    lim = (min(sh.min(), sc.min()) - 0.01, max(sh.max(), sc.max()) + 0.01)
    bx.plot(lim, lim, color=INK, lw=0.8, ls=":")
    for v, color in VOICE_COLORS.items():
        idx = [i for i, f in enumerate(names) if voice[f] == v]
        bx.scatter(
            sc[idx],
            sh[idx],
            s=18,
            color=color,
            edgecolor="white",
            lw=0.5,
            label=v,
            zorder=3,
        )
    sd = means["seed_heldout_minus_control"]
    bx.text(
        0.04,
        0.96,
        f"frame model − control\n{float(sd['estimate']):+.3f} "
        f"[{float(sd['ci_low']):+.3f}, {float(sd['ci_high']):+.3f}]\n(dotted: equal)",
        transform=bx.transAxes,
        va="top",
        color="#0b0b0b",
        fontsize=7,
    )
    bx.set_xlim(lim)
    bx.set_ylim(lim)
    bx.set_aspect("equal")
    bx.set_xlabel("control: agreement between its seeds")
    bx.set_ylabel("frame model: agreement between its seeds")
    bx.set_title("b  Seed agreement on the frame", loc="left", fontweight="bold")
    bx.set_anchor("N")
    bx.legend(loc="upper left", bbox_to_anchor=(0.0, -0.18), fontsize=7)
    voice_note(fig)
    save(fig, "e2_agreement")


def main() -> None:
    """Write every figure."""
    voice: dict[str, str] = {}
    for r in load_jsonl(SENTENCES):
        frame = str(r["frame"])
        voice[frame] = "parenthetical" if frame.startswith("S,") else str(r["voice"])
    frame_rows = read_csv(ANALYSIS / "frames.csv")
    summary_rows = read_csv(ANALYSIS / "summary.csv")
    summary(summary_rows)
    frames(frame_rows, voice)
    nearest(frame_rows, summary_rows, voice)
    agreement(read_csv(ANALYSIS / "agreement.csv"), voice)
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
