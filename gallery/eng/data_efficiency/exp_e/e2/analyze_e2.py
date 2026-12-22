#!/usr/bin/env python3
"""Analyze experiment E-2: the cost of an unseen frame on unseen verbs.

Every run scored all sentences; the analysis uses the split's test verbs only.
Each run's scores are standardized over all sentences, and the seeds of a
configuration are averaged. Per held-out frame f, on the test verbs:

- **Unseen-frame E1:** Spearman with ``responsenorm`` of frame model f.
- **Seen-frame E1:** the same for the control (trained on every frame).
- **Cost:** unseen − seen, and the share of the control's gain over zero-shot
  that model f keeps, (unseen − zero-shot) / (seen − zero-shot).
- **References:** split-half noise ceiling, zero-shot, and a verb-mean baseline
  (each test verb's mean ``responsenorm`` over the other frames, ratings no
  model saw). Each frame's highest correlation with another frame over the
  training verbs is reported next to its cost, descriptively.
- **Agreement:** model f vs each other frame model (which saw frame f) and the
  control, next to those models' agreement with each other; and how well model
  f's seeds agree with each other next to the control's seeds, on frame f.

CIs come from one bootstrap that resamples test verbs and, separately for each
configuration, its seeds (replicate 0 is the data); the agreement CIs resample
verbs only. Writes ``frames.csv``, ``summary.csv`` and ``agreement.csv`` to
``results/analysis/`` (``--runs-dir`` analyzes another run directory, e.g.
the smoke runs, into its own ``analysis/``).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import rankdata

from bead.cli.display import console, print_header, print_info, print_success
from exp_e.e1.analyze_cv import (
    Grid,
    load_jsonl,
    load_scores,
    noise_ceiling,
    spearman,
    split_halves,
    summarize,
    write_csv,
    zscore,
)

CONTROL = "control"
RUN_NAME = re.compile(r"^(?:frame(\d{2})|control)_rep(\d+)(?:_p\d+)?$")


def load_runs(runs_dir: Path, grid: Grid) -> dict[str | int, dict[int, np.ndarray]]:
    """Standardized scores of every finished run, by configuration and seed.

    Parameters
    ----------
    runs_dir
        Directory of ``frame{ii}_rep{r}`` and ``control_rep{r}`` runs.
    grid
        Sentences as verbs x frames.

    Returns
    -------
    dict[str | int, dict[int, np.ndarray]]
        ``{frame index or "control": {rep: verbs x frames z-scores}}``.
    """
    runs: dict[str | int, dict[int, np.ndarray]] = defaultdict(dict)
    for metrics in sorted(runs_dir.glob("*/metrics.json")):
        match = RUN_NAME.match(metrics.parent.name)
        if not match:
            continue
        key: str | int = int(match[1]) if match[1] is not None else CONTROL
        scores = load_scores(metrics.parent / "scores.jsonl", grid)
        runs[key][int(match[2])] = zscore(scores)
    return dict(runs)


def rank_matrix_corr(x: np.ndarray) -> np.ndarray:
    """Spearman correlation matrix of the rows of ``x`` (models x items)."""
    return np.corrcoef(rankdata(x, axis=1))


def nearest_frames(grid: Grid, verbs: np.ndarray) -> list[tuple[str, float]]:
    """Each frame's most correlated other frame over ``verbs`` (Pearson)."""
    corr = np.corrcoef(grid.gold[verbs].T)
    np.fill_diagonal(corr, -np.inf)
    best = corr.argmax(axis=1)
    return [(grid.frames[k], float(corr[j, k])) for j, k in enumerate(best)]


def main(args: argparse.Namespace) -> None:
    """Score the E-2 runs and write the tables.

    Parameters
    ----------
    args
        Parsed command-line arguments.
    """
    base_dir = Path(__file__).parent
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    paths: dict[str, str] = config["paths"]
    settings: dict[str, int] = config["analysis"]
    rows = load_jsonl(base_dir / paths["sentences"])
    grid = Grid(rows)
    split = json.loads((base_dir / paths["split"]).read_text())
    if split["frames"] != grid.frames:
        raise ValueError("split frames differ from the sentences' frames")
    runs_dir = args.runs_dir or base_dir / paths["runs_dir"]
    out_dir = (
        runs_dir / "analysis" if args.runs_dir else base_dir / paths["analysis_dir"]
    )

    print_header("Loading")
    runs = load_runs(runs_dir, grid)
    frame_keys = sorted(k for k in runs if k != CONTROL)
    if CONTROL not in runs or not frame_keys:
        print_info(f"Need the control and at least one frame model in {runs_dir}.")
        return
    print_info(
        f"{len(frame_keys)} frame models "
        f"({sum(len(runs[k]) for k in frame_keys)} runs), "
        f"{len(runs[CONTROL])} control runs"
    )
    test = np.array(sorted(grid.v[v] for v in split["test_verbs"]))
    train = np.array(sorted(grid.v[v] for v in split["train_verbs"]))
    gold = grid.gold
    n_frames = len(grid.frames)
    verb_mean = (gold.sum(axis=1, keepdims=True) - gold) / (n_frames - 1)
    zero_path = base_dir / paths["zero_shot_dir"] / "bert-base-uncased" / "scores.jsonl"
    zero = load_scores(zero_path, grid, "logprob_sum") if zero_path.exists() else None
    test_verbs = set(split["test_verbs"])
    halves = split_halves(  # rater split-halves of the test verbs' cells
        grid,
        [r for r in load_jsonl(base_dir / paths["ratings"]) if r["verb"] in test_verbs],
        settings["n_splits"],
        settings["seed"],
    )
    nearest = nearest_frames(grid, train)

    print_header("Held-out frames")
    rng = np.random.default_rng(settings["seed"])
    n_boot = settings["n_bootstrap"]
    keys = [*frame_keys, CONTROL]
    seed_lists = {k: sorted(runs[k]) for k in keys}
    values: dict[str, list[list[float]]] = defaultdict(list)  # name -> [b][frame]
    for b in range(n_boot + 1):
        v = test if b == 0 else rng.choice(test, len(test))
        drawn = {
            k: seed_lists[k]
            if b == 0
            else list(rng.choice(seed_lists[k], len(seed_lists[k])))
            for k in keys
        }
        mean = {k: np.mean([runs[k][r] for r in drawn[k]], axis=0) for k in keys}
        row: dict[str, list[float]] = defaultdict(list)
        for j in frame_keys:
            unseen = spearman(mean[j][v, j], gold[v, j])
            seen = spearman(mean[CONTROL][v, j], gold[v, j])
            row["unseen"].append(unseen)
            row["seen"].append(seen)
            row["cost"].append(unseen - seen)
            row["verb_mean"].append(spearman(verb_mean[v, j], gold[v, j]))
            splits = halves if b == 0 else halves[b % len(halves)][None]
            row["ceiling"].append(
                float(
                    np.mean(
                        [
                            noise_ceiling(spearman(s[0][v, j], s[1][v, j]))
                            for s in splits
                        ]
                    )
                )
            )
            if zero is not None:
                zs = spearman(zero[v, j], gold[v, j])
                row["zero_shot"].append(zs)
                row["retained"].append(
                    (unseen - zs) / (seen - zs) if seen != zs else math.nan
                )
        for name, column in row.items():
            values[name].append(column)

    arrays = {name: np.array(column) for name, column in values.items()}  # b x frames
    frame_rows: list[dict[str, object]] = []
    for col, j in enumerate(frame_keys):
        record: dict[str, object] = {
            "frame": grid.frames[j],
            "frame_index": j,
            "n_seeds": len(runs[j]),
        }
        for name, array in arrays.items():
            stats = summarize(array[:, col])
            record[name] = stats["estimate"]
            if name in ("unseen", "seen", "cost", "retained"):
                record[f"{name}_ci_low"] = stats["ci_low"]
                record[f"{name}_ci_high"] = stats["ci_high"]
        record["nearest_frame"], record["nearest_r"] = nearest[j]
        frame_rows.append(record)

    summary: list[dict[str, object]] = []
    for name, array in arrays.items():
        if name == "retained":
            continue
        summary.append(
            {"measure": f"mean_{name}", **summarize(np.nanmean(array, axis=1))}
        )
    if "zero_shot" in arrays:
        gain_unseen = arrays["unseen"].mean(1) - arrays["zero_shot"].mean(1)
        gain_seen = arrays["seen"].mean(1) - arrays["zero_shot"].mean(1)
        summary.append(
            {"measure": "retained_share_of_means", **summarize(gain_unseen / gain_seen)}
        )
    costs = arrays["cost"]
    high = np.percentile(costs[1:], 97.5, axis=0) if n_boot else costs[0]
    low = np.percentile(costs[1:], 2.5, axis=0) if n_boot else costs[0]
    summary += [
        {"measure": "n_frames", "estimate": len(frame_keys)},
        {"measure": "n_frames_cost_ci_below_0", "estimate": int((high < 0).sum())},
        {"measure": "n_frames_cost_ci_above_0", "estimate": int((low > 0).sum())},
        {
            "measure": "cost_vs_nearest_r_spearman_over_frames",
            "estimate": spearman(
                costs[0], np.array([nearest[j][1] for j in frame_keys])
            ),
        },
    ]

    print_header("Agreement")
    # seed means on frame f's test cells; verb resampling only
    point = {k: np.mean([runs[k][r] for r in seed_lists[k]], axis=0) for k in keys}
    agree: dict[str, list[list[float]]] = defaultdict(list)
    rng = np.random.default_rng(settings["seed"] + 1)
    for b in range(n_boot + 1):
        v = test if b == 0 else rng.choice(test, len(test))
        row = defaultdict(list)
        for j in frame_keys:
            matrix = np.stack([point[k][v, j] for k in keys])  # keys x verbs
            corr = rank_matrix_corr(matrix)
            me = keys.index(j)
            control = len(keys) - 1
            others = [i for i in range(control) if i != me]
            row["heldout_vs_seen"].append(
                float(np.mean(corr[me, others])) if others else math.nan
            )
            row["seen_pairwise"].append(
                float(np.mean([corr[a, c] for a, c in combinations(others, 2)]))
                if len(others) > 1
                else math.nan
            )
            row["heldout_vs_control"].append(float(corr[me, control]))
            row["seen_vs_control"].append(
                float(np.mean(corr[others, control])) if others else math.nan
            )
            for name, key in (
                ("seed_agreement_heldout", j),
                ("seed_agreement_control", CONTROL),
            ):
                reps = seed_lists[key]
                row[name].append(
                    float(
                        np.mean(
                            [
                                spearman(runs[key][a][v, j], runs[key][c][v, j])
                                for a, c in combinations(reps, 2)
                            ]
                        )
                    )
                    if len(reps) > 1
                    else math.nan
                )
        for name, column in row.items():
            agree[name].append(column)
    agree_arrays = {name: np.array(column) for name, column in agree.items()}
    agreement_rows: list[dict[str, object]] = []
    diffs = {
        "heldout_minus_seen": ("heldout_vs_seen", "seen_pairwise"),
        "seed_heldout_minus_control": (
            "seed_agreement_heldout",
            "seed_agreement_control",
        ),
    }
    for name, array in agree_arrays.items():
        agreement_rows.append(
            {"frame": "mean", "measure": name, **summarize(np.nanmean(array, axis=1))}
        )
    for name, (a, c) in diffs.items():
        diff = np.nanmean(agree_arrays[a] - agree_arrays[c], axis=1)
        agreement_rows.append({"frame": "mean", "measure": name, **summarize(diff)})
    for col, j in enumerate(frame_keys):
        for name, array in agree_arrays.items():
            agreement_rows.append(
                {"frame": grid.frames[j], "measure": name, "estimate": array[0, col]}
            )

    write_csv(out_dir / "frames.csv", frame_rows)
    write_csv(out_dir / "summary.csv", summary)
    write_csv(out_dir / "agreement.csv", agreement_rows)
    for record in summary:
        console.print(record)
    for record in agreement_rows:
        if record["frame"] == "mean":
            console.print(record)
    print_success(f"Wrote frames.csv, summary.csv, agreement.csv to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_e2.yaml"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=None, help="analyze another run directory"
    )
    main(parser.parse_args())
