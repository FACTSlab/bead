#!/usr/bin/env python3
"""Analyze experiment E-1: held-out accuracy and agreement among the fold models.

Every sentence is a (verb, frame) cell; verbs are held out by fold, so the data
are arranged as verbs x frames. For the fold models found in ``results/runs``:

- **Held-out accuracy.** E1 (Spearman with ``responsenorm`` over a fold's
  held-out sentences) and E4 (within-frame Spearman over verbs, averaged over
  frames) per fold, their mean over folds, E1 pooled over all held-out
  sentences (each model's scores standardized over all sentences, so the ten
  models share a scale), per-frame E1, the split-half noise ceiling and two
  baselines: zero-shot and the frame mean (each held-out sentence predicted by
  its frame's mean ``responsenorm`` over the fold's training verbs; E1 only).
  CIs resample verbs within folds (replicate 0 is the data) and are conditional
  on the trained models.
- **Agreement (model comparison).** Pairwise Spearman between fold models on all
  sentences; for each fold, on its verbs, the held-out model's mean pairwise
  agreement with each of the other nine (which trained on those verbs) next to
  the nine's mean pairwise agreement with each other (both single-model pairs);
  the per-sentence spread of the models' standardized scores and what it tracks.
- **Reproducibility.** The replicate fold (``replicates`` in the config) is
  trained three times on the same verbs; on its held-out verbs, each model's
  E1 / E4, their mean pairwise Spearman (all and within frame) and the SD of
  their E1, to set against the fold-to-fold SD.

With ``--pilot`` it instead summarizes the fold-0 pilot runs (``results/pilot``)
on the fold's dev verbs only, so the choice of the pair count never sees test
verbs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import rankdata
from shared.prepare_data import load_jsonl

from bead.cli.display import console, print_header, print_info, print_success

# --- statistics (rank_corr, noise_ceiling, summarize: from the archived
# pipeline's analyze.py) --------------------------------------------------------


def rank_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise Spearman of ``x`` (rows, n) with ``y`` (rows, n) or (n,).

    NaN where a row has fewer than 3 values or no spread.
    """
    x = np.atleast_2d(x)
    if x.shape[1] < 3:
        return np.full(x.shape[0], math.nan)
    rx = rankdata(x, axis=1)
    rx -= rx.mean(axis=1, keepdims=True)
    ry = rankdata(np.atleast_2d(y), axis=1)
    ry -= ry.mean(axis=1, keepdims=True)
    denom = np.sqrt((rx**2).sum(axis=1) * (ry**2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (rx * ry).sum(axis=1) / denom, math.nan)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman of two flattened arrays."""
    return float(rank_corr(np.ravel(x), np.ravel(y))[0])


def e4(scores: np.ndarray, gold: np.ndarray) -> float:
    """Mean over frames (columns) of the Spearman over verbs (rows)."""
    return float(np.nanmean(rank_corr(scores.T, gold.T)))


def noise_ceiling(r_half: float) -> float:
    """Square root of the Spearman-Brown-corrected split-half correlation."""
    full = 2 * r_half / (1 + r_half) if r_half > -1 else math.nan
    return math.sqrt(full) if full > 0 else 0.0


def summarize(values: list[float] | np.ndarray) -> dict[str, float]:
    """Point estimate (replicate 0) and 95% CI over the other replicates."""
    array = np.asarray(values, dtype=float)
    rest = array[1:][~np.isnan(array[1:])]
    if not len(rest):
        return {"estimate": float(array[0]), "ci_low": math.nan, "ci_high": math.nan}
    return {
        "estimate": float(array[0]),
        "ci_low": float(np.percentile(rest, 2.5)),
        "ci_high": float(np.percentile(rest, 97.5)),
    }


def zscore(x: np.ndarray) -> np.ndarray:
    """Standardize over all entries."""
    return (x - x.mean()) / x.std()


# --- data -----------------------------------------------------------------------


class Grid:
    """Sentences arranged as verbs x frames.

    Parameters
    ----------
    rows
        ``items/sentences.jsonl`` rows (every verb has every frame).
    """

    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.verbs = sorted({str(r["verb"]) for r in rows})
        self.frames = sorted({str(r["frame"]) for r in rows})
        self.v = {verb: i for i, verb in enumerate(self.verbs)}
        self.f = {frame: j for j, frame in enumerate(self.frames)}
        self.fold = np.full(len(self.verbs), -1)
        for r in rows:
            self.fold[self.v[str(r["verb"])]] = int(r["fold"])  # type: ignore[arg-type]
        self.gold = self.array(rows, "responsenorm")
        self.var = self.array(rows, "responsevar")

    def array(self, rows: list[dict[str, object]], field: str) -> np.ndarray:
        """Return one field as a verbs x frames array; NaN where a cell is missing."""
        out = np.full((len(self.verbs), len(self.frames)), math.nan)
        for r in rows:
            out[self.v[str(r["verb"])], self.f[str(r["frame"])]] = float(r[field])  # type: ignore[arg-type]
        return out


def split_halves(
    grid: Grid, ratings: list[dict[str, object]], n_splits: int, seed: int
) -> np.ndarray:
    """``(n_splits, 2, verbs, frames)`` half means of each cell's random rater split.

    Half A takes ``n // 2`` of a cell's n ratings, half B the rest (as in the
    archived pipeline's ``split_halves``).
    """
    by_cell: dict[tuple[int, int], list[float]] = defaultdict(list)
    for r in ratings:
        key = (grid.v[str(r["verb"])], grid.f[str(r["frame"])])
        by_cell[key].append(float(r["response"]))  # type: ignore[arg-type]
    rng = np.random.default_rng(seed)
    out = np.full((n_splits, 2, len(grid.verbs), len(grid.frames)), math.nan)
    for (i, j), values in sorted(by_cell.items()):
        array = np.array(values)
        if len(array) < 2:
            continue
        cut = len(array) // 2
        for split in range(n_splits):
            order = rng.permutation(len(array))
            out[split, :, i, j] = array[order[:cut]].mean(), array[order[cut:]].mean()
    return out


def verb_draws(grid: Grid, n_boot: int, seed: int) -> list[np.ndarray]:
    """Verb indices per replicate, resampled within each fold (replicate 0 = all)."""
    rng = np.random.default_rng(seed)
    by_fold = [np.flatnonzero(grid.fold == k) for k in sorted(set(grid.fold))]
    draws = [np.concatenate(by_fold)]
    for _ in range(n_boot):
        draws.append(np.concatenate([rng.choice(v, len(v)) for v in by_fold]))
    return draws


def load_scores(path: Path, grid: Grid, field: str = "score") -> np.ndarray:
    """Read a run's scores as a verbs x frames array."""
    return grid.array(load_jsonl(path), field)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows with the union of their keys as the header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# --- pilot ----------------------------------------------------------------------


def pilot(base_dir: Path, config: dict[str, object], grid: Grid) -> None:
    """Summarize the fold-0 pilot runs on the fold's dev verbs."""
    paths: dict[str, str] = config["paths"]  # type: ignore[assignment]
    folds = json.loads((base_dir / paths["folds"]).read_text())["folds"]
    rows = []
    for run in sorted((base_dir / paths["pilot_dir"]).glob("fold*_p*/metrics.json")):
        metrics = json.loads(run.read_text())
        dev = [grid.v[v] for v in folds[int(metrics["fold"])]["dev_verbs"]]
        scores = load_scores(run.parent / "scores.jsonl", grid)
        rows.append(
            {
                "run": run.parent.name,
                "n_train_pairs": metrics["n_train_pairs"],
                "epochs_run": metrics["epochs_run"],
                "dev_cross_entropy": round(metrics["dev_cross_entropy"], 4),
                "dev_ce_per_epoch": " ".join(
                    f"{x:.4f}" for x in metrics["dev_cross_entropy_per_epoch"]
                ),
                "dev_pair_accuracy": round(metrics["val_accuracy"], 4),
                "dev_e1": round(spearman(scores[dev], grid.gold[dev]), 4),
                "dev_e4": round(e4(scores[dev], grid.gold[dev]), 4),
                "train_minutes": round(metrics["train_seconds"] / 60, 1),
                "score_minutes": round(metrics["score_seconds"] / 60, 1),
                "n_saturated": metrics["n_saturated"],
            }
        )
    rows.sort(key=lambda r: int(r["n_train_pairs"]))  # type: ignore[arg-type]
    write_csv(base_dir / paths["pilot_dir"] / "pilot.csv", rows)
    for row in rows:
        console.print(row)
    print_success(f"{len(rows)} pilot runs -> {paths['pilot_dir']}/pilot.csv")


# --- main -----------------------------------------------------------------------


def main(args: argparse.Namespace) -> None:
    """Score the fold models and write the tables.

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
    grid = Grid(load_jsonl(base_dir / paths["sentences"]))
    if args.pilot:
        pilot(base_dir, config, grid)
        return

    print_header("Loading")
    n_folds = int(config["folds"]["n_folds"])
    runs = {
        k: load_scores(base_dir / paths["runs_dir"] / f"fold{k}" / "scores.jsonl", grid)
        for k in range(n_folds)
        if (base_dir / paths["runs_dir"] / f"fold{k}" / "metrics.json").exists()
    }
    if not runs:
        print_info("No finished fold runs.")
        return
    done = sorted(runs)
    print_info(f"Fold models: {done} ({len(done)} of {n_folds})")
    zero_path = base_dir / paths["zero_shot_dir"] / "bert-base-uncased" / "scores.jsonl"
    zero = load_scores(zero_path, grid, "logprob_sum") if zero_path.exists() else None
    halves = split_halves(
        grid,
        load_jsonl(base_dir / paths["ratings"]),
        settings["n_splits"],
        settings["seed"],
    )
    gold = grid.gold
    # each model's scores standardized over all sentences (the same set for
    # every model), so pooling the held-out folds compares one scale
    z = {k: zscore(runs[k]) for k in done}
    held = np.full_like(gold, math.nan)  # each verb scored by its own fold's model
    for k in done:
        held[grid.fold == k] = z[k][grid.fold == k]
    covered = np.isin(grid.fold, done)
    # frame-mean baseline: fold k's training verbs (not test, not dev)
    with open(base_dir / paths["folds"], encoding="utf-8") as handle:
        fold_record = json.load(handle)["folds"]
    frame_mean = np.full_like(gold, math.nan)
    for record in fold_record:
        k = int(record["fold"])
        train = grid.fold != k
        train[[grid.v[verb] for verb in record["dev_verbs"]]] = False
        frame_mean[grid.fold == k] = gold[train].mean(axis=0)

    print_header("Held-out accuracy")
    draws = verb_draws(grid, settings["n_bootstrap"], settings["seed"])
    fold_rows: list[dict[str, object]] = []
    per_fold: dict[tuple[str, str], list[list[float]]] = defaultdict(list)
    ceil_e1, ceil_e4 = [], []
    for b, draw in enumerate(draws):
        split = halves[b % len(halves)] if b else None
        for k in done:
            v = draw[grid.fold[draw] == k]
            values = {
                "e1": spearman(held[v], gold[v]),
                "e4": e4(held[v], gold[v]),
                "fm_e1": spearman(frame_mean[v], gold[v]),
            }
            if zero is not None:
                values |= {
                    "zs_e1": spearman(zero[v], gold[v]),
                    "zs_e4": e4(zero[v], gold[v]),
                }
            for name, value in values.items():
                per_fold[(str(k), name)].append([value])
        v = draw[covered[draw]]
        values = {
            "pooled_e1": spearman(held[v], gold[v]),
            "pooled_e4": e4(held[v], gold[v]),
        }
        for name, value in values.items():
            per_fold[("all", name)].append([value])
        # noise ceiling: all splits on the data, one split per replicate
        splits = halves if split is None else split[None]
        ceil_e1.append(
            float(np.mean([noise_ceiling(spearman(s[0][v], s[1][v])) for s in splits]))
        )
        ceil_e4.append(
            float(
                np.mean(
                    [
                        np.nanmean(
                            [noise_ceiling(r) for r in rank_corr(s[0][v].T, s[1][v].T)]
                        )
                        for s in splits
                    ]
                )
            )
        )
    for metric in ("e1", "e4"):
        # mean over folds, per replicate
        stacked = np.array([[x[0] for x in per_fold[(str(k), metric)]] for k in done])
        mean_rows = stacked.mean(axis=0)
        fold_rows.append({"fold": "mean", "metric": metric, **summarize(mean_rows)})
        fold_rows.append(
            {
                "fold": "pooled",
                "metric": metric,
                **summarize([x[0] for x in per_fold[("all", f"pooled_{metric}")]]),
            }
        )
        fold_rows.append(
            {
                "fold": "fold_sd",
                "metric": metric,
                "estimate": float(stacked[:, 0].std(ddof=1))
                if len(done) > 1
                else math.nan,
            }
        )
        if metric == "e1":
            fm = np.array([[x[0] for x in per_fold[(str(k), "fm_e1")]] for k in done])
            fold_rows.append(
                {"fold": "mean", "metric": "frame_mean_e1", **summarize(fm.mean(0))}
            )
            fold_rows.append(
                {
                    "fold": "mean",
                    "metric": "trained_minus_frame_mean_e1",
                    **summarize(mean_rows - fm.mean(0)),
                }
            )
        if zero is not None:
            zs = np.array(
                [[x[0] for x in per_fold[(str(k), f"zs_{metric}")]] for k in done]
            )
            fold_rows.append(
                {
                    "fold": "mean",
                    "metric": f"zero_shot_{metric}",
                    **summarize(zs.mean(axis=0)),
                }
            )
            fold_rows.append(
                {
                    "fold": "mean",
                    "metric": f"trained_minus_zero_shot_{metric}",
                    **summarize(mean_rows - zs.mean(axis=0)),
                }
            )
        for k in done:
            fold_rows.append(
                {
                    "fold": k,
                    "metric": metric,
                    **summarize([x[0] for x in per_fold[(str(k), metric)]]),
                }
            )
    fold_rows.append({"fold": "all", "metric": "ceiling_e1", **summarize(ceil_e1)})
    fold_rows.append({"fold": "all", "metric": "ceiling_e4", **summarize(ceil_e4)})

    frame_rows = []
    v = np.flatnonzero(covered)
    for j, frame in enumerate(grid.frames):
        row: dict[str, object] = {
            "frame": frame,
            "heldout_e1": spearman(held[v, j], gold[v, j]),
        }
        if zero is not None:
            row["zero_shot_e1"] = spearman(zero[v, j], gold[v, j])
        row["ceiling"] = float(
            np.mean([noise_ceiling(spearman(s[0][v, j], s[1][v, j])) for s in halves])
        )
        frame_rows.append(row)

    print_header("Agreement among fold models")
    agreement: list[dict[str, object]] = []
    for a, b in combinations(done, 2):
        agreement.append(
            {
                "measure": "pairwise_all",
                "model_a": a,
                "model_b": b,
                "e1_like": spearman(runs[a], runs[b]),
                "within_frame": float(np.nanmean(rank_corr(runs[a].T, runs[b].T))),
            }
        )
    # on fold k's verbs: (held-out k, seen m) pairs vs (seen, seen) pairs, both
    # single models, so neither side gains from averaging; verb resampling.
    # A model did not train on its own dev verbs either (they only stop its
    # training), so it counts as having seen a verb only outside them.
    if len(done) >= 3:
        is_dev: dict[int, np.ndarray] = {}
        for record in fold_record:
            mask = np.zeros(len(grid.fold), dtype=bool)
            mask[[grid.v[verb] for verb in record["dev_verbs"]]] = True
            is_dev[int(record["fold"])] = mask
        held_vs, seen_vs = [], []
        for draw in draws:
            hv, sv = [], []
            for k in done:
                v = draw[grid.fold[draw] == k]
                others = [m for m in done if m != k]
                seen_by = {m: v[~is_dev[m][v]] for m in others}
                hv.append(
                    float(
                        np.mean(
                            [
                                spearman(runs[k][seen_by[m]], runs[m][seen_by[m]])
                                for m in others
                            ]
                        )
                    )
                )
                both = {
                    (a, b): v[~(is_dev[a][v] | is_dev[b][v])]
                    for a, b in combinations(others, 2)
                }
                sv.append(
                    float(
                        np.mean(
                            [
                                spearman(runs[a][vs], runs[b][vs])
                                for (a, b), vs in both.items()
                            ]
                        )
                    )
                )
            held_vs.append(hv)
            seen_vs.append(sv)
        held_arr, seen_arr = np.array(held_vs), np.array(seen_vs)
        for i, k in enumerate(done):
            agreement.append(
                {
                    "measure": "fold",
                    "model_a": k,
                    "heldout_vs_seen": held_arr[0, i],
                    "seen_pairwise_mean": seen_arr[0, i],
                }
            )
        for name, values in (
            ("heldout_vs_seen", held_arr.mean(axis=1)),
            ("seen_pairwise_mean", seen_arr.mean(axis=1)),
            ("heldout_minus_seen", held_arr.mean(axis=1) - seen_arr.mean(axis=1)),
        ):
            agreement.append({"measure": name, **summarize(values)})
    # reproducibility: models retrained on the same fold (rep 0 = the main run)
    replicates = config.get("replicates")
    if replicates and int(replicates["fold"]) in runs:
        rk = int(replicates["fold"])
        rep_runs = {0: runs[rk]}
        for r in replicates["reps"]:
            run_dir = base_dir / paths["runs_dir"] / f"fold{rk}_rep{r}"
            if (run_dir / "metrics.json").exists():
                rep_runs[int(r)] = load_scores(run_dir / "scores.jsonl", grid)
        if len(rep_runs) >= 2:
            reps = sorted(rep_runs)
            print_info(f"Fold {rk} replicates: {reps}")
            series: dict[str, list[float]] = defaultdict(list)
            rep_pairs = [(rep_runs[a], rep_runs[b]) for a, b in combinations(reps, 2)]
            for draw in draws:
                v = draw[grid.fold[draw] == rk]
                for r in reps:
                    series[f"rerun_e1_rep{r}"].append(spearman(rep_runs[r][v], gold[v]))
                    series[f"rerun_e4_rep{r}"].append(e4(rep_runs[r][v], gold[v]))
                series["rerun_pairwise"].append(
                    float(np.mean([spearman(x[v], y[v]) for x, y in rep_pairs]))
                )
                series["rerun_pairwise_within_frame"].append(
                    float(
                        np.mean(
                            [
                                np.nanmean(rank_corr(x[v].T, y[v].T))
                                for x, y in rep_pairs
                            ]
                        )
                    )
                )
            for name, values in series.items():
                agreement.append({"measure": name, **summarize(values)})
            for metric in ("e1", "e4"):
                first = [series[f"rerun_{metric}_rep{r}"][0] for r in reps]
                agreement.append(
                    {
                        "measure": f"rerun_{metric}_sd",
                        "estimate": float(np.std(first, ddof=1)),
                    }
                )
    # per-sentence spread of the standardized scores
    if len(done) >= 2:
        spread = np.std(np.stack([z[k] for k in done]), axis=0, ddof=1)
        v = np.flatnonzero(covered)
        error = np.abs(
            rankdata(held[v].ravel()) / held[v].size
            - rankdata(gold[v].ravel()) / gold[v].size
        )
        agreement += [
            {"measure": "spread_mean", "estimate": float(spread.mean())},
            {
                "measure": "spread_vs_responsevar",
                "estimate": spearman(spread, grid.var),
            },
            {"measure": "spread_vs_gold", "estimate": spearman(spread, gold)},
            {
                "measure": "spread_vs_heldout_rank_error",
                "estimate": spearman(spread[v].ravel(), error),
            },
        ]
        frame_spread = spread.mean(axis=0)
        for row, value in zip(frame_rows, frame_spread, strict=True):
            row["mean_spread"] = float(value)

    out_dir = base_dir / paths["analysis_dir"]
    write_csv(out_dir / "folds.csv", fold_rows)
    write_csv(out_dir / "frames.csv", frame_rows)
    write_csv(out_dir / "agreement.csv", agreement)
    for row in fold_rows:
        if row["fold"] in ("mean", "pooled", "all", "fold_sd"):
            console.print(row)
    for row in agreement:
        if row["measure"] != "pairwise_all" and row["measure"] != "fold":
            console.print(row)
    pairwise = [
        float(r["e1_like"]) for r in agreement if r["measure"] == "pairwise_all"
    ]  # type: ignore[arg-type]
    if pairwise:
        print_info(
            f"pairwise Spearman, all sentences: mean {np.mean(pairwise):.3f}, "
            f"range {min(pairwise):.3f}-{max(pairwise):.3f} ({len(pairwise)} pairs)"
        )
    print_success(
        f"Wrote folds.csv, frames.csv, agreement.csv to {paths['analysis_dir']}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_e1.yaml"
    )
    parser.add_argument("--pilot", action="store_true", help="summarize the pilot runs")
    main(parser.parse_args())
