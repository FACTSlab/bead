#!/usr/bin/env python3
"""Analyze experiment F-1 (F-1a and F-1b): family-covering vs random frames.

Every run scored all sentences; the analysis uses the split's test verbs and,
for each run, the frames it did not train on (its test frames). Per run and
test frame, E1 is the Spearman over the test verbs of the run's scores with
``responsenorm``. Separately for F-1a (PCA families) and F-1b (frame-tree
families):

- **Run E1:** a run's mean E1 over its test frames; the arm's mean over runs.
- **Per frame:** each arm's mean E1 over the runs that did not train on the
  frame, and family − random, averaged over the frames both arms tested
  (paired by frame, so frame difficulty cancels).
- **Represented vs not (random arm):** a random-arm run covers only some
  families. Per frame, the mean E1 of the random runs that trained on a frame
  of its family minus the runs that did not, averaged over frames with both.
- **References (point estimates):** zero-shot, the split-half noise ceiling,
  and experiment E-2's unseen-frame and control E1 for the same frame on the
  same test verbs (49 or 50 training frames, 183k ratings).

CIs come from one bootstrap per sub-experiment that resamples test verbs and,
separately for each arm, its runs (replicate 0 is the data). Writes
``f1_runs.csv``, ``f1_frames.csv``, ``f1_families.csv`` and ``f1_summary.csv``
to ``results/analysis/`` (``--runs-dir`` analyzes another run directory, e.g.
the smoke runs, into its own ``analysis/``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import warnings
from pathlib import Path

import numpy as np
import yaml
from exp_e.e1.analyze_cv import (
    Grid,
    load_jsonl,
    load_scores,
    noise_ceiling,
    spearman,
    split_halves,
    summarize,
    write_csv,
)
from scipy.stats import rankdata

from bead.cli.display import console, print_header, print_info, print_success

SUBS = ("f1a", "f1b")
ARMS = ("family", "random")
COLUMN = {"family": "family_arm", "random": "random_arm", "diff": "family_minus_random"}


def frame_e1(scores: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """Spearman over verbs, per run and frame.

    Parameters
    ----------
    scores
        Runs x verbs x frames.
    gold
        Verbs x frames.

    Returns
    -------
    np.ndarray
        Runs x frames; NaN where a column has no spread.
    """
    rx = rankdata(scores, axis=1)
    rx -= rx.mean(axis=1, keepdims=True)
    ry = rankdata(gold, axis=0)
    ry -= ry.mean(axis=0, keepdims=True)
    num = (rx * ry[None]).sum(axis=1)
    denom = np.sqrt((rx**2).sum(axis=1) * (ry**2).sum(axis=0)[None])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, num / denom, math.nan)


def masked_mean(values: np.ndarray, mask: np.ndarray, axis: int) -> np.ndarray:
    """Mean of ``values`` where ``mask`` holds; NaN where nothing is selected."""
    count = mask.sum(axis=axis)
    total = np.where(mask, values, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), math.nan)


def contrasts(
    e1: np.ndarray,
    test: np.ndarray,
    represented: np.ndarray,
    arm_runs: dict[str, np.ndarray],
    families: np.ndarray,
) -> dict[str, np.ndarray]:
    """Every F-1 measure for one set of runs (indices may repeat).

    Parameters
    ----------
    e1
        Runs x frames E1.
    test
        Runs x frames: the frame is one of the run's test frames.
    represented
        Runs x frames: the frame's family is among the run's training families.
    arm_runs
        Run indices of each arm.
    families
        Family of every frame.

    Returns
    -------
    dict[str, np.ndarray]
        Scalars (0-d) and per-frame / per-family vectors, by name.
    """
    with warnings.catch_warnings():  # all-NaN slices are expected: NaN results
        warnings.simplefilter("ignore", RuntimeWarning)
        return _contrasts(e1, test, represented, arm_runs, families)


def _contrasts(
    e1: np.ndarray,
    test: np.ndarray,
    represented: np.ndarray,
    arm_runs: dict[str, np.ndarray],
    families: np.ndarray,
) -> dict[str, np.ndarray]:
    """Body of ``contrasts``."""
    out: dict[str, np.ndarray] = {}
    per_frame = {}
    for arm, idx in arm_runs.items():
        run_mean = masked_mean(e1[idx], test[idx], axis=1)
        out[f"mean_{arm}"] = np.nanmean(run_mean)
        per_frame[arm] = masked_mean(e1[idx], test[idx], axis=0)
        out[f"frame_{arm}"] = per_frame[arm]
    diff = per_frame["family"] - per_frame["random"]
    out["frame_diff"] = diff
    out["mean_diff_paired_by_frame"] = np.nanmean(diff)
    out["mean_diff_runs"] = out["mean_family"] - out["mean_random"]
    idx = arm_runs["random"]
    rep = masked_mean(e1[idx], test[idx] & represented[idx], axis=0)
    rest = masked_mean(e1[idx], test[idx] & ~represented[idx], axis=0)
    out["frame_random_represented"] = rep
    out["frame_random_unrepresented"] = rest
    out["random_represented_minus_not"] = np.nanmean(rep - rest)
    out["n_frames_represented_contrast"] = np.array(
        float(np.sum(~np.isnan(rep - rest)))
    )
    for arm in (*ARMS, "diff"):
        vector = diff if arm == "diff" else per_frame[arm]
        out[f"family_{arm}"] = np.array(
            [np.nanmean(vector[families == k]) for k in range(families.max() + 1)]
        )
    return out


def read_e2(path: Path) -> dict[str, dict[str, float]]:
    """Experiment E-2's per-frame unseen and control E1, if analyzed."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as handle:
        return {
            r["frame"]: {"unseen": float(r["unseen"]), "seen": float(r["seen"])}
            for r in csv.DictReader(handle)
        }


def best_epoch(metrics: dict[str, object]) -> int | None:
    """1-based epoch with the lowest dev cross-entropy, if logged."""
    log = metrics.get("dev_cross_entropy_per_epoch")
    if not isinstance(log, list) or not log:
        return None
    return int(np.argmin(np.asarray(log, dtype=float))) + 1


def main(args: argparse.Namespace) -> None:
    """Score the F-1 runs and write the tables.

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
    design = json.loads((base_dir / paths["design_f1"]).read_text())
    split = json.loads((base_dir / paths["split"]).read_text())
    for key in ("frames", "train_verbs", "dev_verbs"):
        if split[key] != design["split"][key]:
            raise ValueError(f"the split's {key} differ from the design's")
    rows = load_jsonl(base_dir / paths["sentences"])
    grid = Grid(rows)
    if design["frames"] != grid.frames:
        raise ValueError("the design's frames differ from the sentences' frames")
    runs_dir = args.runs_dir or base_dir / paths["runs_dir"]
    out_dir = (
        runs_dir / "analysis" if args.runs_dir else base_dir / paths["analysis_dir"]
    )

    print_header("Loading")
    design_runs: list[dict[str, object]] = design["runs"]
    found: dict[int, tuple[dict[str, object], np.ndarray]] = {}
    for path in sorted(runs_dir.glob("*/metrics.json")):
        metrics = json.loads(path.read_text())
        t = metrics.get("run_index")
        if (
            metrics.get("sub", "f1a") not in SUBS
            or not isinstance(t, int)
            or not 0 <= t < len(design_runs)
            or not str(metrics["run"]).startswith(str(design_runs[t]["id"]))
        ):
            continue
        if metrics["train_frames"] != design_runs[t]["train_frames"]:
            raise ValueError(f"{path.parent.name} was trained on another design")
        found[t] = (metrics, load_scores(path.parent / "scores.jsonl", grid))
    test_verbs = np.array(sorted(grid.v[v] for v in split["test_verbs"]))
    gold = grid.gold[test_verbs]

    # references, point estimates on the test verbs
    zero_path = base_dir / paths["zero_shot_dir"] / "bert-base-uncased" / "scores.jsonl"
    zero = load_scores(zero_path, grid, "logprob_sum") if zero_path.exists() else None
    test_set = set(split["test_verbs"])
    halves = split_halves(
        grid,
        [r for r in load_jsonl(base_dir / paths["ratings"]) if r["verb"] in test_set],
        settings["n_splits"],
        settings["seed"],
    )
    e2 = read_e2(base_dir / paths["e2_frames"])
    ceiling = [
        float(
            np.mean(
                [
                    noise_ceiling(spearman(s[0][test_verbs, j], s[1][test_verbs, j]))
                    for s in halves
                ]
            )
        )
        for j in range(len(grid.frames))
    ]
    zero_shot = [
        spearman(zero[test_verbs, j], gold[:, j]) if zero is not None else math.nan
        for j in range(len(grid.frames))
    ]
    e2_unseen = [e2.get(f, {}).get("unseen", math.nan) for f in grid.frames]
    e2_control = [e2.get(f, {}).get("seen", math.nan) for f in grid.frames]

    run_rows: list[dict[str, object]] = []
    frame_rows: list[dict[str, object]] = [
        {
            "frame": frame,
            "zero_shot": zero_shot[j],
            "ceiling": ceiling[j],
            "e2_unseen": e2_unseen[j],
            "e2_control": e2_control[j],
        }
        for j, frame in enumerate(grid.frames)
    ]
    family_rows: list[dict[str, object]] = []
    summary: list[dict[str, object]] = [
        {"measure": name, "estimate": float(np.nanmean(values))}
        for name, values in (
            ("mean_zero_shot", zero_shot),
            ("mean_ceiling", ceiling),
            ("mean_e2_unseen", e2_unseen),
            ("mean_e2_control", e2_control),
        )
    ]
    for sub in SUBS:
        order = sorted(t for t in found if design_runs[t].get("sub", "f1a") == sub)
        arms = np.array([str(design_runs[t]["arm"]) for t in order])
        counts = {arm: int((arms == arm).sum()) for arm in ARMS}
        print_info(f"{sub}: {len(order)} runs {counts}")
        if min(counts.values()) == 0:
            continue
        families = np.array([design["families"][sub][f] for f in grid.frames])
        names: list[str] = design.get("family_names", {}).get(sub, [])
        trained = np.array(
            [[f in design_runs[t]["train_frames"] for f in grid.frames] for t in order]  # type: ignore[operator]
        )
        covered = [set(families[row].tolist()) for row in trained]
        test = ~trained
        represented = np.array([[k in c for k in families] for c in covered])
        scores = np.stack([found[t][1][test_verbs] for t in order])
        arm_runs = {arm: np.flatnonzero(arms == arm) for arm in ARMS}

        rng = np.random.default_rng(settings["seed"])
        draws: dict[str, list[np.ndarray]] = {}
        for b in range(settings["n_bootstrap"] + 1):
            if b == 0:
                v, chosen = np.arange(len(test_verbs)), arm_runs
            else:
                v = rng.choice(len(test_verbs), len(test_verbs))
                chosen = {a: rng.choice(i, len(i)) for a, i in arm_runs.items()}
            e1 = frame_e1(scores[:, v], gold[v])
            result = contrasts(e1, test, represented, chosen, families)
            for name, value in result.items():
                draws.setdefault(name, []).append(np.atleast_1d(value))
        stacked = {name: np.stack(values) for name, values in draws.items()}
        e1_point = frame_e1(scores, gold)

        for row, t in enumerate(order):
            metrics = found[t][0]
            unrep = test[row] & ~represented[row]
            run_rows.append(
                {
                    "run": design_runs[t]["id"],
                    "sub": sub,
                    "arm": arms[row],
                    "draw": design_runs[t]["draw"],
                    "n_families_covered": len(covered[row]),
                    "n_test_frames": int(test[row].sum()),
                    "unseen_e1": float(np.nanmean(e1_point[row][test[row]])),
                    "represented_e1": float(
                        np.nanmean(e1_point[row][test[row] & represented[row]])
                    ),
                    "unrepresented_e1": float(np.nanmean(e1_point[row][unrep]))
                    if unrep.any()
                    else math.nan,
                    "n_train_pairs": metrics.get("n_train_pairs"),
                    "n_dev_pairs": metrics.get("n_dev_pairs"),
                    "epochs_run": metrics.get("epochs_run"),
                    "best_epoch": best_epoch(metrics),
                    "dev_cross_entropy": metrics.get("dev_cross_entropy"),
                    "train_frames": " | ".join(design_runs[t]["train_frames"]),  # type: ignore[arg-type]
                }
            )
        for j, record in enumerate(frame_rows):
            record[f"{sub}_family"] = int(families[j])
            for arm in ARMS:
                record[f"{sub}_n_{arm}_runs"] = int(test[arm_runs[arm], j].sum())
            for name in ("family", "random", "diff"):
                stats = summarize(stacked[f"frame_{name}"][:, j])
                col = f"{sub}_{COLUMN[name]}"
                record[col] = stats["estimate"]
                record[f"{col}_ci_low"] = stats["ci_low"]
                record[f"{col}_ci_high"] = stats["ci_high"]
            for name in ("random_represented", "random_unrepresented"):
                record[f"{sub}_{name}"] = float(stacked[f"frame_{name}"][0, j])
        for k in range(int(families.max()) + 1):
            record = {
                "sub": sub,
                "family": k,
                "name": names[k] if names else "",
                "n_frames": int((families == k).sum()),
            }
            for name in ("family", "random", "diff"):
                stats = summarize(stacked[f"family_{name}"][:, k])
                col = COLUMN[name]
                record[col] = stats["estimate"]
                record[f"{col}_ci_low"] = stats["ci_low"]
                record[f"{col}_ci_high"] = stats["ci_high"]
            family_rows.append(record)

        summary.extend(
            {"measure": f"{sub}_n_runs_{arm}", "estimate": counts[arm]} for arm in ARMS
        )
        for name in (
            "mean_family",
            "mean_random",
            "mean_diff_runs",
            "mean_diff_paired_by_frame",
            "random_represented_minus_not",
        ):
            summary.append(
                {"measure": f"{sub}_{name}", **summarize(stacked[name][:, 0])}
            )
        summary.append(
            {
                "measure": f"{sub}_n_frames_represented_contrast",
                "estimate": int(stacked["n_frames_represented_contrast"][0, 0]),
            }
        )
        epochs = [r["best_epoch"] for r in run_rows if r["sub"] == sub]
        summary.append(
            {
                "measure": f"{sub}_best_epoch_counts",
                "estimate": json.dumps(
                    {str(e): epochs.count(e) for e in sorted({e for e in epochs if e})}  # type: ignore[type-var]
                ),
            }
        )

    if not run_rows:
        print_info("Need at least one run of each arm in F-1a or F-1b.")
        return
    names_out = [f"f1_{n}.csv" for n in ("runs", "frames", "families", "summary")]
    for name, table in zip(
        names_out, (run_rows, frame_rows, family_rows, summary), strict=True
    ):
        write_csv(out_dir / name, table)
    for record in summary:
        console.print(record)
    print_success(f"Wrote {', '.join(names_out)} to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_f.yaml"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=None, help="analyze another run directory"
    )
    main(parser.parse_args())
