#!/usr/bin/env python3
"""Analyze experiment F-2: family-covering vs random training verbs.

Every run trained on its verbs x all frames and scored all sentences; the
analysis uses the split's 200 test verbs (never trained on) x all frames,
separately for F-2a (PCA families) and F-2b (VerbNet groups).

- **Run E1:** Spearman with ``responsenorm`` over all test sentences (test
  verbs x frames), as experiment E-1's E1; and the mean over test verbs of the
  per-verb E1 (Spearman over the verb's frames, its frame profile).
- **Family − random, paired by verb:** each arm's mean per-verb E1 over its
  runs, family − random averaged over test verbs.
- **Covered vs not (random arm):** a test verb is covered by a run if its PCA
  family (F-2a) or any of its VerbNet groups (F-2b) is among the run's training
  verbs' families. Per test verb, the mean per-verb E1 of the random runs that
  cover it minus those that do not, averaged over verbs with both. F-2b counts
  only test verbs in VerbNet.
- **References (point estimates):** zero-shot, the split-half noise ceiling of
  the pooled E1, and experiment E-2's control (all 750 training verbs x 50
  frames, 183k ratings; mean of its seeds' E1) on the same test verbs.

CIs come from one bootstrap that resamples test verbs and, separately for each
sub-experiment and arm, its runs (replicate 0 is the data). Writes
``f2_runs.csv``, ``f2_verbs.csv``, ``f2_summary.csv`` to
``results/analysis/`` (``--runs-dir``: another run directory, into its own
``analysis/``).
"""

from __future__ import annotations

import argparse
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
from exp_f.analyze_f1 import best_epoch, masked_mean

SUBS = ("f2a", "f2b")
ARMS = ("family", "random")


def row_e1(scores: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """Spearman over the last axis, per run and verb.

    Parameters
    ----------
    scores
        Runs x verbs x frames.
    gold
        Verbs x frames.

    Returns
    -------
    np.ndarray
        Runs x verbs; NaN where a row has no spread.
    """
    rx = rankdata(scores, axis=2)
    rx -= rx.mean(axis=2, keepdims=True)
    ry = rankdata(gold, axis=1)
    ry -= ry.mean(axis=1, keepdims=True)
    num = (rx * ry[None]).sum(axis=2)
    denom = np.sqrt((rx**2).sum(axis=2) * (ry**2).sum(axis=1)[None])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, num / denom, math.nan)


def pooled_e1(scores: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """Spearman over all verbs x frames, per run."""
    flat = scores.reshape(len(scores), -1)
    rx = rankdata(flat, axis=1)
    rx -= rx.mean(axis=1, keepdims=True)
    ry = rankdata(gold.ravel())
    ry -= ry.mean()
    return (rx @ ry) / np.sqrt((rx**2).sum(axis=1) * (ry**2).sum())


def measures(
    pooled: np.ndarray,
    per_verb: np.ndarray,
    covered: np.ndarray,
    eligible: np.ndarray,
    arm_runs: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """F-2 measures of one sub-experiment for one set of runs (may repeat).

    Parameters
    ----------
    pooled
        Pooled E1 of every run.
    per_verb
        Runs x test verbs E1.
    covered
        Runs x test verbs: the verb's family is covered by the run.
    eligible
        Test verbs with a family (F-2b: VerbNet members).
    arm_runs
        Run indices of each arm.

    Returns
    -------
    dict[str, np.ndarray]
        Scalars (0-d) and per-verb vectors, by name.
    """
    with warnings.catch_warnings():  # all-NaN slices are expected: NaN results
        warnings.simplefilter("ignore", RuntimeWarning)
        out: dict[str, np.ndarray] = {}
        verb_means = {}
        for arm, idx in arm_runs.items():
            out[f"pooled_{arm}"] = np.mean(pooled[idx])
            verb_means[arm] = np.nanmean(per_verb[idx], axis=0)
            out[f"verb_{arm}"] = verb_means[arm]
            out[f"mean_verb_{arm}"] = np.nanmean(verb_means[arm])
        out["pooled_diff"] = out["pooled_family"] - out["pooled_random"]
        diff = verb_means["family"] - verb_means["random"]
        out["verb_diff"] = diff
        out["mean_verb_diff_paired"] = np.nanmean(diff)
        idx = arm_runs["random"]
        yes = masked_mean(per_verb[idx], covered[idx] & eligible[None], axis=0)
        no = masked_mean(per_verb[idx], ~covered[idx] & eligible[None], axis=0)
        out["verb_random_covered"] = yes
        out["verb_random_uncovered"] = no
        out["random_covered_minus_not"] = np.nanmean(yes - no)
        out["n_verbs_covered_contrast"] = np.array(float(np.sum(~np.isnan(yes - no))))
        return out


def main(args: argparse.Namespace) -> None:
    """Score the F-2 runs and write the tables.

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
    design = json.loads((base_dir / paths["design_f2"]).read_text())
    split = json.loads((base_dir / paths["split"]).read_text())
    for key in ("frames", "train_verbs", "dev_verbs"):
        if split[key] != design["split"][key]:
            raise ValueError(f"the split's {key} differ from the design's")
    rows = load_jsonl(base_dir / paths["sentences"])
    grid = Grid(rows)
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
            metrics.get("sub") not in SUBS
            or not isinstance(t, int)
            or not 0 <= t < len(design_runs)
            or not str(metrics["run"]).startswith(str(design_runs[t]["id"]))
        ):
            continue
        if metrics.get("train_verbs") != design_runs[t]["train_verbs"]:
            raise ValueError(f"{path.parent.name} was trained on another design")
        found[t] = (metrics, load_scores(path.parent / "scores.jsonl", grid))
    test_names = sorted(split["test_verbs"])
    test = np.array([grid.v[v] for v in test_names])
    gold = grid.gold[test]
    pca, groups = design["pca_family"], design["verbnet_groups"]

    zero_path = base_dir / paths["zero_shot_dir"] / "bert-base-uncased" / "scores.jsonl"
    zero = load_scores(zero_path, grid, "logprob_sum") if zero_path.exists() else None
    controls = sorted(
        (base_dir / paths["e2_runs_dir"]).glob("control_rep*/scores.jsonl")
    )
    control_scores = [load_scores(p, grid)[test] for p in controls]
    test_set = set(test_names)
    halves = split_halves(
        grid,
        [r for r in load_jsonl(base_dir / paths["ratings"]) if r["verb"] in test_set],
        settings["n_splits"],
        settings["seed"],
    )
    ceiling = float(
        np.mean([noise_ceiling(spearman(s[0][test], s[1][test])) for s in halves])
    )
    references = {
        "zero_shot_pooled": spearman(zero[test], gold)
        if zero is not None
        else math.nan,
        "zero_shot_mean_verb": float(np.nanmean(row_e1(zero[test][None], gold)))
        if zero is not None
        else math.nan,
        "ceiling_pooled": ceiling,
        "e2_control_pooled": float(np.mean(pooled_e1(np.stack(control_scores), gold)))
        if control_scores
        else math.nan,
        "e2_control_mean_verb": float(
            np.nanmean(row_e1(np.stack(control_scores), gold))
        )
        if control_scores
        else math.nan,
        "n_e2_control_runs": len(control_scores),
    }

    run_rows: list[dict[str, object]] = []
    verb_rows: dict[str, dict[str, object]] = {
        v: {
            "verb": v,
            "pca_family": pca[v],
            "verbnet_groups": " ".join(groups.get(v, [])),
        }
        for v in test_names
    }
    summary: list[dict[str, object]] = [
        {"measure": name, "estimate": value} for name, value in references.items()
    ]
    for sub in SUBS:
        order = sorted(t for t in found if design_runs[t]["sub"] == sub)
        arms = np.array([str(design_runs[t]["arm"]) for t in order])
        counts = {arm: int((arms == arm).sum()) for arm in ARMS}
        print_info(f"{sub}: {len(order)} runs {counts}")
        if min(counts.values()) == 0:
            continue
        scores = np.stack([found[t][1][test] for t in order])
        if sub == "f2a":
            run_families = [
                {pca[v] for v in design_runs[t]["train_verbs"]}  # type: ignore[union-attr]
                for t in order
            ]
            covered = np.array(
                [[pca[v] in fams for v in test_names] for fams in run_families]
            )
            eligible = np.ones(len(test_names), dtype=bool)
        else:
            run_families = [
                {g for v in design_runs[t]["train_verbs"] for g in groups[v]}  # type: ignore[union-attr]
                for t in order
            ]
            covered = np.array(
                [
                    [any(g in fams for g in groups.get(v, [])) for v in test_names]
                    for fams in run_families
                ]
            )
            eligible = np.array([v in groups for v in test_names])
        arm_runs = {arm: np.flatnonzero(arms == arm) for arm in ARMS}

        rng = np.random.default_rng(settings["seed"])
        draws: dict[str, list[np.ndarray]] = {}
        for b in range(settings["n_bootstrap"] + 1):
            if b == 0:
                v, chosen = np.arange(len(test)), arm_runs
            else:
                v = rng.choice(len(test), len(test))
                chosen = {a: rng.choice(i, len(i)) for a, i in arm_runs.items()}
            result = measures(
                pooled_e1(scores[:, v], gold[v]),
                row_e1(scores[:, v], gold[v]),
                covered[:, v],
                eligible[v],
                chosen,
            )
            for name, value in result.items():
                draws.setdefault(name, []).append(np.atleast_1d(value))
        stacked = {name: np.stack(values) for name, values in draws.items()}

        pooled_point = pooled_e1(scores, gold)
        verb_point = row_e1(scores, gold)
        for row, t in enumerate(order):
            metrics = found[t][0]
            mask = eligible
            run_rows.append(
                {
                    "run": design_runs[t]["id"],
                    "sub": sub,
                    "arm": arms[row],
                    "draw": design_runs[t]["draw"],
                    "n_families_covered": len(run_families[row]),
                    "share_test_verbs_covered": float(covered[row][mask].mean()),
                    "pooled_e1": float(pooled_point[row]),
                    "mean_verb_e1": float(np.nanmean(verb_point[row])),
                    "n_train_pairs": metrics.get("n_train_pairs"),
                    "n_dev_pairs": metrics.get("n_dev_pairs"),
                    "epochs_run": metrics.get("epochs_run"),
                    "best_epoch": best_epoch(metrics),
                    "dev_cross_entropy": metrics.get("dev_cross_entropy"),
                }
            )
        for j, verb in enumerate(test_names):
            for name in ("family", "random", "diff"):
                stats = summarize(stacked[f"verb_{name}"][:, j])
                label = "family_minus_random" if name == "diff" else f"{name}_arm"
                col = f"{sub}_{label}"
                verb_rows[verb][col] = stats["estimate"]
            verb_rows[verb][f"{sub}_random_covered"] = float(
                stacked["verb_random_covered"][0, j]
            )
            verb_rows[verb][f"{sub}_random_uncovered"] = float(
                stacked["verb_random_uncovered"][0, j]
            )
        for name in ("family", "random"):
            summary.append(
                {"measure": f"{sub}_n_runs_{name}", "estimate": counts[name]}
            )
        for name in (
            "pooled_family",
            "pooled_random",
            "pooled_diff",
            "mean_verb_family",
            "mean_verb_random",
            "mean_verb_diff_paired",
            "random_covered_minus_not",
        ):
            summary.append(
                {"measure": f"{sub}_{name}", **summarize(stacked[name][:, 0])}
            )
        summary.append(
            {
                "measure": f"{sub}_n_verbs_covered_contrast",
                "estimate": int(stacked["n_verbs_covered_contrast"][0, 0]),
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
        print_info("Need at least one run of each arm in F-2a or F-2b.")
        return
    write_csv(out_dir / "f2_runs.csv", run_rows)
    write_csv(out_dir / "f2_verbs.csv", list(verb_rows.values()))
    write_csv(out_dir / "f2_summary.csv", summary)
    for record in summary:
        console.print(record)
    print_success(f"Wrote f2_runs.csv, f2_verbs.csv, f2_summary.csv to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_f.yaml"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=None, help="analyze another run directory"
    )
    main(parser.parse_args())
