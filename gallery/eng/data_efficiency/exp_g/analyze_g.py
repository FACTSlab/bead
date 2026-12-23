#!/usr/bin/env python3
"""Analyze experiment G: sparse vs dense verbs, and a left-out kind of verb.

Every run scored all sentences; the analysis uses test verbs x all frames. Each
run gets pooled, within-frame and within-verb rho (Spearman with
``responsenorm``), and arms are compared by the difference of their run means:

- **G-1:** each sparse arm - dense, and family - random, on all test verbs. The
  dense runs are F-2a's, unless all of them were retrained in G.
- **G-2:** kind_out - random_out, per kind, on the test verbs of that kind and,
  for comparison, on the other test verbs.

CIs resample test verbs and, per arm, its runs (replicate 0 is the data).
p-values permute the arm labels of the runs, for the fixed test verbs.

- **Unrated frames (G-1):** how well a sparse run ranks the frames that a
  training verb was not rated in, next to the dense run of the same draw (for
  which the verb is unseen) and to the frames' mean ratings in the sparse run's
  training cells. Verbs that the dense run trained on are left out.

Writes ``g_runs.csv``, ``g_summary.csv`` and ``g_fill.csv``; comparisons
without two runs in each arm are skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from exp_e.e1.analyze_cv import (
    Grid,
    load_jsonl,
    load_scores,
    rank_corr,
    summarize,
    write_csv,
)
from exp_f.analyze_f1 import frame_e1
from exp_f.analyze_f2 import pooled_e1, row_e1

from bead.cli.display import console, print_header, print_info, print_success

MEASURES = ("pooled", "within_frame", "within_verb")


def run_measures(scores: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """Return runs x ``MEASURES`` for runs x verbs x frames scores."""
    return np.stack(
        [
            pooled_e1(scores, gold),
            np.nanmean(frame_e1(scores, gold), axis=1),
            np.nanmean(row_e1(scores, gold), axis=1),
        ],
        axis=1,
    )


def permutation_p(a: np.ndarray, b: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Two-sided p of each column's mean difference, permuting rows of a and b."""
    values = np.concatenate([a, b])
    observed = np.abs(a.mean(axis=0) - b.mean(axis=0))
    rng = np.random.default_rng(seed)
    hits = np.zeros(values.shape[1])
    for _ in range(n):
        order = rng.permutation(len(values))
        left, right = values[order[: len(a)]], values[order[len(a) :]]
        hits += np.abs(left.mean(axis=0) - right.mean(axis=0)) >= observed - 1e-12
    return (hits + 1) / (n + 1)


def compare(
    a: np.ndarray, b: np.ndarray, gold: np.ndarray, settings: dict[str, int]
) -> list[dict[str, object]]:
    """Both arms' means and their difference, per measure.

    Parameters
    ----------
    a, b
        Runs x verbs x frames scores of the two arms.
    gold
        Verbs x frames.
    settings
        The config's ``analysis`` section.

    Returns
    -------
    list[dict[str, object]]
        One row per measure.
    """
    rng = np.random.default_rng(settings["seed"])
    draws: list[tuple[np.ndarray, np.ndarray]] = [
        (run_measures(a, gold), run_measures(b, gold))
    ]
    for _ in range(settings["n_bootstrap"]):
        v = rng.choice(len(gold), len(gold))
        i, j = rng.choice(len(a), len(a)), rng.choice(len(b), len(b))
        in_a = run_measures(a[:, v], gold[v])[i]
        draws.append((in_a, run_measures(b[:, v], gold[v])[j]))
    p = permutation_p(*draws[0], settings["n_permutations"], settings["seed"])
    means = np.array([[x.mean(axis=0), y.mean(axis=0)] for x, y in draws])
    rows = []
    for m, measure in enumerate(MEASURES):
        diff = summarize(means[:, 0, m] - means[:, 1, m])
        rows.append(
            {
                "measure": measure,
                "mean_a": means[0, 0, m],
                "mean_b": means[0, 1, m],
                "difference": diff["estimate"],
                "ci_low": diff["ci_low"],
                "ci_high": diff["ci_high"],
                "p_permutation": p[m],
            }
        )
    return rows


def unrated_measures(
    scorers: list[np.ndarray], gold: np.ndarray, rated: np.ndarray, verbs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Within-frame and within-verb rho on the verbs' unrated frames.

    Parameters
    ----------
    scorers
        Verbs x frames scores, one array per scorer.
    gold, rated
        Verbs x frames ratings, and whether the cell was in the training data
        (equally many cells for every verb in ``verbs``).
    verbs
        Indices of the verbs to test.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Scorers' within-frame rho, and scorers x all verbs within-verb rho (NaN
        for the verbs not tested).
    """
    unrated = ~rated[verbs]
    truth = gold[verbs]
    by_frame = np.full(len(scorers), np.nan)
    by_verb = np.full((len(scorers), len(gold)), np.nan)
    for k, scores in enumerate(scorers):
        x = scores[verbs]
        rows = (len(verbs), -1)
        by_verb[k, verbs] = rank_corr(
            x[unrated].reshape(rows), truth[unrated].reshape(rows)
        )
        frames = [rank_corr(x[m, j], truth[m, j])[0] for j, m in enumerate(unrated.T)]
        if not np.all(np.isnan(frames)):
            by_frame[k] = np.nanmean(frames)
    return by_frame, by_verb


def fill_rows(
    pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    gold: np.ndarray,
    settings: dict[str, int],
) -> list[dict[str, object]]:
    """Compare a sparse arm with the dense runs and with the frame means.

    Parameters
    ----------
    pairs
        Per draw: the sparse and the dense run's verbs x frames scores, the
        sparse run's training cells and the indices of the verbs to test.
    gold
        Verbs x frames.
    settings
        The config's ``analysis`` section.

    Returns
    -------
    list[dict[str, object]]
        One row per scorer. CIs resample verbs and draws, within-verb rho only.
    """
    names = ("sparse", "dense", "frame_mean")
    by_frame, by_verb = [], []
    for sparse, dense, rated, verbs in pairs:
        means = np.nanmean(np.where(rated, gold, np.nan), axis=0)
        frame_mean = np.broadcast_to(means, gold.shape)
        found = unrated_measures([sparse, dense, frame_mean], gold, rated, verbs)
        by_frame.append(found[0])
        by_verb.append(found[1])
    values = np.stack(by_verb)  # draws x scorers x verbs
    tested = np.flatnonzero(~np.isnan(values[:, 0]).all(axis=0))
    rng = np.random.default_rng(settings["seed"])
    draws = [np.nanmean(values, axis=2).mean(axis=0)]
    for _ in range(settings["n_bootstrap"]):
        d, v = rng.choice(len(values), len(values)), rng.choice(tested, len(tested))
        draws.append(np.nanmean(values[d][:, :, v], axis=2).mean(axis=0))
    replicates = np.array(draws)
    rows: list[dict[str, object]] = []
    for k, name in enumerate(names):
        own = summarize(replicates[:, k])
        diff = summarize(replicates[:, 0] - replicates[:, k])
        rows.append(
            {
                "scorer": name,
                "within_frame": np.mean([x[k] for x in by_frame]),
                "within_verb": own["estimate"],
                "ci_low": own["ci_low"],
                "ci_high": own["ci_high"],
                "sparse_minus_scorer": diff["estimate"],
                "diff_ci_low": diff["ci_low"],
                "diff_ci_high": diff["ci_high"],
            }
        )
    return rows


def main(args: argparse.Namespace) -> None:
    """Score the runs and write the tables.

    Parameters
    ----------
    args
        Parsed command-line arguments.
    """
    base_dir = Path(__file__).parent
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    paths: dict[str, str] = config["paths"]
    design = json.loads((base_dir / paths["design"]).read_text())
    grid = Grid(load_jsonl(base_dir / paths["sentences"]))
    test = np.array(sorted(grid.v[v] for v in design["split"]["test_verbs"]))
    gold = grid.gold[test]
    runs_dir = base_dir / paths["runs_dir"]

    print_header("Loading")
    dense = [r for r in design["runs"] if r["arm"] == "dense"]
    retrained = all((runs_dir / r["id"] / "metrics.json").exists() for r in dense)
    print_info(f"Dense runs: {'retrained in G' if retrained else 'from F-2a'}")
    scores: dict[tuple[str, ...], list[np.ndarray]] = {}
    full: dict[tuple[str, int], tuple[dict[str, object], np.ndarray]] = {}
    run_rows: list[dict[str, object]] = []
    for run in design["runs"]:
        folder = runs_dir / run["id"]
        if run["arm"] == "dense" and not retrained:
            folder = base_dir / paths["dense_runs_dir"] / run["f_run"]
        if not (folder / "metrics.json").exists():
            continue
        metrics = json.loads((folder / "metrics.json").read_text())
        every_verb = load_scores(folder / "scores.jsonl", grid)
        if run["sub"] == "g1":
            full[run["arm"], run["draw"]] = (run, every_verb)
        array = every_verb[test]
        key = (run["kind"], run["arm"]) if "kind" in run else (run["arm"],)
        scores.setdefault(key, []).append(array)
        values = run_measures(array[None], gold)[0]
        run_rows.append(
            {
                "run": run["id"],
                "arm": run["arm"],
                "kind": run.get("kind", ""),
                "device": metrics["device"],
                "n_train_pairs": metrics["n_train_pairs"],
                "epochs_run": metrics["epochs_run"],
                **dict(zip(MEASURES, values.tolist(), strict=True)),
            }
        )
    stacks = {key: np.stack(arrays) for key, arrays in scores.items()}
    print_info(str({" ".join(key): len(stack) for key, stack in stacks.items()}))

    everyone = np.ones(len(test), dtype=bool)
    comparisons = [
        (("sparse_random",), ("dense",), "all", everyone),
        (("sparse_family",), ("dense",), "all", everyone),
        (("sparse_family",), ("sparse_random",), "all", everyone),
    ]
    for kind, members in design["kinds"].items():
        in_kind = np.isin(test, [grid.v[v] for v in members])
        arms = ((kind, "kind_out"), (kind, "random_out"))
        comparisons += [(*arms, kind, in_kind), (*arms, f"not {kind}", ~in_kind)]
    summary: list[dict[str, object]] = []
    for a, b, verbs, mask in comparisons:
        if min(len(stacks.get(a, [])), len(stacks.get(b, []))) < 2:
            continue
        for row in compare(
            stacks[a][:, mask], stacks[b][:, mask], gold[mask], config["analysis"]
        ):
            head = {"arm_a": a[-1], "arm_b": b[-1], "test_verbs": verbs}
            summary.append({**head, "n_test_verbs": int(mask.sum()), **row})
    fill: list[dict[str, object]] = []
    for arm in ("sparse_random", "sparse_family"):
        pairs = []
        for (name, draw), (run, sparse) in full.items():
            if name != arm or ("dense", draw) not in full:
                continue
            dense_run, dense_scores = full["dense", draw]
            rated = np.zeros(grid.gold.shape, dtype=bool)
            for verb, frames in run["frames_of"].items():
                rated[grid.v[verb], frames] = True
            unseen = set(run["frames_of"]) - set(dense_run["train_verbs"])
            verbs = np.array(sorted(grid.v[v] for v in unseen))
            pairs.append((sparse, dense_scores, rated, verbs))
        if len(pairs) >= 2:
            rows = fill_rows(pairs, grid.gold, config["analysis"])
            fill += [{"arm": arm, **row} for row in rows]
    out_dir = base_dir / paths["analysis_dir"]
    write_csv(out_dir / "g_runs.csv", run_rows)
    if summary:
        write_csv(out_dir / "g_summary.csv", summary)
    else:
        print_info("No comparison has two runs in each arm yet.")
    if fill:
        write_csv(out_dir / "g_fill.csv", fill)
    for row in summary + fill:
        console.print(row)
    print_success(f"Wrote {paths['analysis_dir']} ({len(run_rows)} runs)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_g.yaml"
    )
    main(parser.parse_args())
