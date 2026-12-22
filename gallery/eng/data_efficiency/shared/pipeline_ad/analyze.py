#!/usr/bin/env python3
"""Learning curves and the R 1 vs R 5 contrast, with a seed x verb bootstrap.

For each trainer (experiments A: the pair classifier; B: the per-sentence
scorer), each test set (``config.yaml`` → ``analysis.groups``: ``test_simple``
for A-1 and B-1; ``test_pp`` for A-2 and B-2) and each grid model, every
source (the zero-shot score and every trained run) is scored with

- **E1:** Spearman of the score with ``responsenorm`` over the set's sentences;
- **E4:** Spearman within each frame, averaged over frames,

next to the **human noise ceiling** of each: every sentence's raters are split
into two halves, the half means are correlated (Spearman; within frames for
E4), averaged over ``n_splits`` random splits, Spearman-Brown-corrected to full
length, and square-rooted.

**Uncertainty.** Each bootstrap replicate resamples the test verbs and, within
every grid cell, the training seeds, both with replacement. One verb draw is
shared by every source and the ceiling, and one seed draw by every cell, so
differences (R 1 vs R 5, trained vs zero-shot, B vs A) are paired. Replicate 0 is the
original data; intervals are 95% percentiles of the others.

**Outputs** (``analysis.out_dir``):

- ``curves.csv``: per test set, metric, model, depth and budget, the mean over
  seeds with its CI, the seed SD, and the ceiling with its CI;
- ``contrasts.csv``: ``depth`` (R 1 - R 5 at each matched budget, the primary
  contrast; no average over budgets), ``training`` (trained - zero-shot), both
  per family, and ``family`` (B - A in each cell: the same data and seeds,
  another trainer), each with a CI and a two-sided bootstrap p-value. The
  contrasts are reported as estimates with CIs, with no multiple-comparison
  correction.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from conditions import Cell, in_grid, load_group, shared_training
from scipy.stats import rankdata

from bead.cli.display import (
    console,
    create_summary_table,
    print_error,
    print_header,
    print_info,
    print_success,
)

type Scores = dict[Cell, float]
type CellKey = tuple[str, str, int, int | str, str]
METRICS = ("e1", "e4")
# trainer -> experiment family
FAMILIES = {"pair": "A", "bt": "B"}


def load_config(config_path: Path) -> dict[str, object]:
    """Load the YAML configuration file."""
    with open(config_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_sentences(path: Path) -> list[dict[str, object]]:
    """Read ``items/sentences.jsonl``."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def read_scores(path: Path, field: str) -> Scores:
    """Read one score field from a ``scores.jsonl``."""
    scores: Scores = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            scores[(row["verb"], row["frame"])] = float(row[field])
    return scores


def load_conditions(path: Path) -> dict[str, dict[str, object]]:
    """Index ``items/conditions.jsonl`` by condition id."""
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return {str(row["condition_id"]): row for row in rows}


# --- statistics ---------------------------------------------------------------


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


def noise_ceiling(r_half: float) -> float:
    """Square root of the Spearman-Brown-corrected split-half correlation."""
    full = 2 * r_half / (1 + r_half) if r_half > -1 else math.nan
    return math.sqrt(full) if full > 0 else 0.0


def summarize(values: np.ndarray) -> dict[str, float]:
    """Point estimate (replicate 0), 95% CI and two-sided p against 0."""
    rest = values[1:][~np.isnan(values[1:])]
    if not len(rest):
        return {"estimate": float(values[0]), "ci_low": math.nan, "ci_high": math.nan}
    p = 2 * min(float(np.mean(rest <= 0)), float(np.mean(rest >= 0)))
    return {
        "estimate": float(values[0]),
        "ci_low": float(np.percentile(rest, 2.5)),
        "ci_high": float(np.percentile(rest, 97.5)),
        "p": min(p, 1.0),
    }


# --- test sets ----------------------------------------------------------------


@dataclass(frozen=True)
class TestSet:
    """One (experiment, group) test set, arranged for verb resampling.

    Attributes
    ----------
    experiment
        Experiment name.
    group
        ``test_simple`` or ``test_pp``.
    cells
        The set's (verb, frame) sentences, sorted.
    gold
        ``responsenorm`` per cell.
    frame
        Frame index per cell.
    verb_cells
        Cell indices of each verb, in sorted verb order.
    halves
        ``(n_splits, 2, cells)`` mean rating of each half of a cell's raters;
        NaN for cells with fewer than 2 ratings.
    """

    __test__ = False  # not a pytest class

    experiment: str
    group: str
    cells: tuple[Cell, ...]
    gold: np.ndarray
    frame: np.ndarray
    verb_cells: tuple[np.ndarray, ...]
    halves: np.ndarray


def split_halves(ratings: list[list[float]], n_splits: int, seed: int) -> np.ndarray:
    """Half means from random splits of each cell's raters.

    Half A takes ``n // 2`` of a cell's n ratings, half B the rest.

    Parameters
    ----------
    ratings
        The ratings of each cell, in cell order.
    n_splits
        Random splits per cell.
    seed
        Seed of the splits.

    Returns
    -------
    np.ndarray
        ``(n_splits, 2, cells)``; NaN for cells with fewer than 2 ratings.
    """
    rng = np.random.default_rng(seed)
    out = np.full((n_splits, 2, len(ratings)), math.nan)
    for j, values in enumerate(ratings):
        array = np.array(values)
        if len(array) < 2:
            continue
        cut = len(array) // 2
        for split in range(n_splits):
            order = rng.permutation(len(array))
            out[split, :, j] = array[order[:cut]].mean(), array[order[cut:]].mean()
    return out


def build_test_sets(
    groups: dict[str, list[str]],
    sentences_path: Path,
    ratings_path: Path,
    n_splits: int,
    seed: int,
) -> list[TestSet]:
    """Build every configured test set with its split halves."""
    gold = {
        (str(r["verb"]), str(r["frame"])): float(r["responsenorm"])  # type: ignore[arg-type]
        for r in load_sentences(sentences_path)
    }
    sets: list[TestSet] = []
    for experiment, names in groups.items():
        for group in names:
            ratings = load_group(sentences_path, ratings_path, experiment, group)
            cells = tuple(sorted(ratings))
            frames = sorted({c[1] for c in cells})
            verb_cells: dict[str, list[int]] = defaultdict(list)
            for i, cell in enumerate(cells):
                verb_cells[cell[0]].append(i)
            responses = [[r.response for r in ratings[c]] for c in cells]
            sets.append(
                TestSet(
                    experiment=experiment,
                    group=group,
                    cells=cells,
                    gold=np.array([gold[c] for c in cells]),
                    frame=np.array([frames.index(c[1]) for c in cells]),
                    verb_cells=tuple(
                        np.array(verb_cells[v]) for v in sorted(verb_cells)
                    ),
                    halves=split_halves(responses, n_splits, seed),
                )
            )
    return sets


def replicate(
    ts: TestSet, scores: np.ndarray, verb_draw: np.ndarray
) -> dict[str, np.ndarray]:
    """Every source's E1 and E4, and their ceilings, on one resample of verbs.

    Parameters
    ----------
    ts
        The test set.
    scores
        ``(sources, cells)`` model scores.
    verb_draw
        Indices into the set's verbs (with repeats).

    Returns
    -------
    dict[str, np.ndarray]
        ``e1``, ``e4`` (one value per source), ``ceiling_e1``, ``ceiling_e4``
        (one value each).
    """
    idx = np.concatenate([ts.verb_cells[v] for v in verb_draw])
    s, gold, frame = scores[:, idx], ts.gold[idx], ts.frame[idx]
    usable = ~np.isnan(ts.halves[0, 0, idx])
    half_a, half_b = ts.halves[:, 0, idx], ts.halves[:, 1, idx]
    model_frames, human_frames = [], []
    for f in np.unique(frame):
        m, h = frame == f, (frame == f) & usable
        model_frames.append(rank_corr(s[:, m], gold[m]))
        human_frames.append(rank_corr(half_a[:, h], half_b[:, h]))
    with np.errstate(invalid="ignore"):
        r_frames = np.nanmean(np.nanmean(np.stack(human_frames), axis=0))
        return {
            "e1": rank_corr(s, gold),
            "e4": np.nanmean(np.stack(model_frames), axis=0),
            "ceiling_e1": np.array(
                noise_ceiling(
                    float(np.nanmean(rank_corr(half_a[:, usable], half_b[:, usable])))
                )
            ),
            "ceiling_e4": np.array(noise_ceiling(float(r_frames))),
        }


# --- sources ------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """One scored model: a trained run or a zero-shot baseline.

    Attributes
    ----------
    family
        ``A`` (pair classifier) or ``B`` (per-sentence scorer); a zero-shot
        baseline is listed once per family.
    kind
        ``trained`` or ``zero_shot``.
    model
        Short model name.
    depth
        Ratings per sentence (0 for zero-shot).
    budget
        Rating budget, ``"all"``, or 0 for zero-shot.
    seed
        Condition seed (-1 for zero-shot).
    experiment
        The condition's experiment (empty for zero-shot). Its runs score the
        test sets of every experiment with the same training frames.
    """

    family: str
    kind: str
    model: str
    depth: int
    budget: int | str
    seed: int
    experiment: str = ""

    @property
    def cell(self) -> CellKey:
        """(family, model, depth, budget, experiment): seeds of a cell are averaged."""
        return (self.family, self.model, self.depth, self.budget, self.experiment)


def budget_size(budget: int | str) -> float:
    """Numeric budget, with ``all`` sorting last."""
    return math.inf if budget == "all" else float(budget)


def load_sources(
    base_dir: Path, config: dict[str, object]
) -> tuple[list[Source], list[Scores]]:
    """Read the zero-shot (summed log-prob) and trained scores of the grid.

    Only runs of the configured grid count (``grid.trainers``, ``models``,
    ``budgets``, ``depths``, ``seeds`` and ``full_pool_seeds``); any other run
    in a runs directory is ignored. A trainer with no finished run is skipped.
    """
    paths: dict[str, str] = config["paths"]  # type: ignore[assignment]
    settings: dict[str, object] = config["analysis"]  # type: ignore[assignment]
    grid: dict[str, object] = config["grid"]  # type: ignore[assignment]
    ran = {str(m).split("/")[-1] for m in grid["models"]}  # type: ignore[union-attr]
    conditions = {
        cid: c
        for cid, c in load_conditions(base_dir / paths["conditions"]).items()
        if in_grid(c, grid)
    }

    runs_dirs: dict[str, str] = paths["runs_dirs"]  # type: ignore[assignment]
    zero_shot = [
        (path.parent.name, read_scores(path, "logprob_sum"))
        for path in sorted(
            (base_dir / str(settings["zero_shot_dir"])).glob("*/scores.jsonl")
        )
        if path.parent.name in ran
    ]

    sources: list[Source] = []
    maps: list[Scores] = []
    for trainer in grid["trainers"]:  # type: ignore[union-attr]
        family = FAMILIES[str(trainer)]
        trained: list[tuple[Source, Scores]] = []
        for path in sorted((base_dir / runs_dirs[trainer]).glob("*/scores.jsonl")):
            metrics = json.loads((path.parent / "metrics.json").read_text())
            model = str(metrics["model"]).split("/")[-1]
            condition = conditions.get(str(metrics["condition_id"]))
            if model not in ran or condition is None:
                continue
            source = Source(
                family,
                "trained",
                model,
                int(condition["depth"]),  # type: ignore[arg-type]
                condition["budget"],  # type: ignore[arg-type]
                int(condition["seed"]),  # type: ignore[arg-type]
                str(condition["experiment"]),
            )
            trained.append((source, read_scores(path, "score")))
        if not trained:
            continue
        for model, scores in zero_shot:
            sources.append(Source(family, "zero_shot", model, 0, 0, -1))
            maps.append(scores)
        for source, scores in trained:
            sources.append(source)
            maps.append(scores)
    return sources, maps


def unpaired_seeds(sources: list[Source]) -> list[str]:
    """List compared cells that were trained on different seeds.

    The paired bootstrap matches cells seed by seed, so R 1 and R 5 at a budget,
    and family B and family A in a cell, need the same seeds.

    Parameters
    ----------
    sources
        The loaded sources.

    Returns
    -------
    list[str]
        One message per mismatched (model, budget); empty when all pair up.
    """
    seeds: dict[CellKey, set[int]] = defaultdict(set)
    for source in sources:
        if source.kind == "trained":
            seeds[source.cell].add(source.seed)
    problems = []
    for (family, model, depth, budget, exp), mine in sorted(seeds.items(), key=str):
        deep = seeds.get((family, model, 5, budget, exp))
        if depth == 1 and deep is not None and deep != mine:
            problems.append(
                f"{family} {exp} {model} {budget}: R1 seeds {sorted(mine)}, "
                f"R5 seeds {sorted(deep)}"
            )
        other = seeds.get(("A", model, depth, budget, exp))
        if family == "B" and other is not None and other != mine:
            problems.append(
                f"{exp} {model} R{depth} {budget}: B seeds {sorted(mine)}, "
                f"A seeds {sorted(other)}"
            )
    return problems


def drop_untrainable(
    sources: list[Source],
    maps: list[Scores],
    untrainable: list[str],
    conditions: dict[str, dict[str, object]],
) -> tuple[list[Source], list[Scores], int]:
    """Drop the runs paired with an untrainable condition's seed.

    A condition whose pairs all name one option cannot be trained, so its seed
    is missing from its cell. The runs of that experiment, budget and seed at
    every depth and in every family are dropped, so the compared cells keep the
    seeds they share.

    Parameters
    ----------
    sources
        The loaded sources.
    maps
        Their scores, in the same order.
    untrainable
        Condition ids that cannot be trained.
    conditions
        All conditions, by id.

    Returns
    -------
    tuple[list[Source], list[Scores], int]
        The kept sources, their scores, and the number dropped.
    """
    gone = {
        (str(c["experiment"]), c["budget"], int(c["seed"]))  # type: ignore[arg-type]
        for c in (conditions[cid] for cid in untrainable)
    }
    kept = [
        (source, scores)
        for source, scores in zip(sources, maps, strict=True)
        if source.kind != "trained"
        or (source.experiment, source.budget, source.seed) not in gone
    ]
    return [s for s, _ in kept], [m for _, m in kept], len(sources) - len(kept)


class Aggregator:
    """Seed-resampled cell means from a ``(sources, replicates)`` value matrix.

    Parameters
    ----------
    sources
        The sources, in matrix row order.
    n_replicates
        Replicates including replicate 0.
    rng
        Draws the seed resamples (one per seed count, shared by every cell).
    """

    def __init__(
        self, sources: list[Source], n_replicates: int, rng: np.random.Generator
    ) -> None:
        self.rows: dict[CellKey, list[int]] = defaultdict(list)
        for i, source in sorted(enumerate(sources), key=lambda x: x[1].seed):
            self.rows[source.cell].append(i)
        self.draws: dict[int, np.ndarray] = {}
        for k in {len(rows) for rows in self.rows.values()}:
            draw = rng.integers(0, k, size=(n_replicates, k))
            draw[0] = np.arange(k)
            self.draws[k] = draw

    def cell(self, values: np.ndarray, key: CellKey) -> np.ndarray:
        """Seed mean of one cell in every replicate."""
        rows = np.array(self.rows[key])
        picked = rows[self.draws[len(rows)]]
        return values[picked, np.arange(values.shape[1])[:, None]].mean(axis=1)

    def seed_sd(self, values: np.ndarray, key: CellKey) -> float:
        """SD over seeds on the original data."""
        rows = self.rows[key]
        return float(np.std(values[rows, 0], ddof=1)) if len(rows) > 1 else math.nan


# --- main ---------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows with the union of their keys as the header."""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(config_path: Path) -> None:
    """Bootstrap every grid source on every test set and write the tables.

    Parameters
    ----------
    config_path
        Path to the configuration file.
    """
    base_dir = config_path.resolve().parent
    config = load_config(config_path)
    paths: dict[str, str] = config["paths"]  # type: ignore[assignment]
    settings: dict[str, object] = config["analysis"]  # type: ignore[assignment]
    n_boot = int(settings["n_bootstrap"])  # type: ignore[arg-type]
    seed = int(settings["seed"])  # type: ignore[arg-type]
    rng = np.random.default_rng(seed)
    out_dir = base_dir / str(settings["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print_header("Loading scores and test sets")
    sources, maps = load_sources(base_dir, config)
    sets = build_test_sets(
        settings["groups"],  # type: ignore[arg-type]
        base_dir / paths["sentences"],
        base_dir / paths["ratings"],
        int(settings["n_splits"]),  # type: ignore[arg-type]
        seed,
    )
    print_success(f"{len(sources)} sources, {len(sets)} test sets")
    untrainable = [str(c) for c in settings.get("untrainable") or []]  # type: ignore[union-attr]
    if untrainable:
        sources, maps, n_dropped = drop_untrainable(
            sources,
            maps,
            untrainable,
            load_conditions(base_dir / paths["conditions"]),
        )
        print_info(
            f"{len(untrainable)} untrainable condition(s): dropped {n_dropped} "
            "paired run(s) so R 1 and R 5 share seeds"
        )
    problems = unpaired_seeds(sources)
    if problems:
        for problem in problems:
            print_error(f"Unpaired seeds: {problem}")
        sys.exit(1)

    aggregator = Aggregator(sources, n_boot + 1, rng)

    def order(key: CellKey) -> tuple[str, str, int, float, str]:
        return (key[0], key[1], key[2], budget_size(key[3]), key[4])

    experiments: dict[str, dict[str, object]] = config["experiments"]  # type: ignore[assignment]
    all_trained = sorted({s.cell for s in sources if s.kind == "trained"}, key=order)
    zero_keys = {(s.family, s.model): s.cell for s in sources if s.kind == "zero_shot"}

    curves: list[dict[str, object]] = []
    contrasts: list[dict[str, object]] = []
    for ts in sets:
        name = f"{ts.experiment}/{ts.group}"
        # the zero-shot scores and the runs trained on this set's frames
        trainers = shared_training(experiments, ts.experiment)
        used = [
            i
            for i, s in enumerate(sources)
            if s.kind == "zero_shot" or s.experiment in trainers
        ]
        trained_keys = [k for k in all_trained if k[4] in trainers]
        scores = np.array([[maps[i][c] for c in ts.cells] for i in used])
        values = {m: np.full((len(sources), n_boot + 1), np.nan) for m in METRICS} | {
            f"ceiling_{m}": np.empty(n_boot + 1) for m in METRICS
        }
        n_verbs = len(ts.verb_cells)
        with console.status(f"[bold]Bootstrapping {name}...[/bold]"):
            for b in range(n_boot + 1):
                draw = (
                    np.arange(n_verbs) if b == 0 else rng.integers(0, n_verbs, n_verbs)
                )
                for key, row in replicate(ts, scores, draw).items():
                    if key.startswith("ceiling_"):
                        values[key][b] = row
                    else:
                        values[key][used, b] = row
        print_info(f"{name}: {len(ts.cells)} sentences, {n_verbs} verbs")
        meta = {"experiment": ts.experiment, "group": ts.group}

        for metric in METRICS:
            v = values[metric]
            ceiling = summarize(values[f"ceiling_{metric}"])
            cell_values = {k: aggregator.cell(v, k) for k in trained_keys}
            cell_values |= {k: v[aggregator.rows[k][0]] for k in zero_keys.values()}
            for key in sorted(cell_values, key=order):
                family, model, depth, budget, _ = key
                stats = summarize(cell_values[key])
                stats.pop("p", None)
                curves.append(
                    {
                        "family": family,
                        **meta,
                        "metric": metric,
                        "model": model,
                        "kind": "zero_shot" if depth == 0 else "trained",
                        "depth": depth,
                        "budget": budget,
                        **stats,
                        "seed_sd": aggregator.seed_sd(v, key) if depth else math.nan,
                        "n_seeds": len(aggregator.rows[key]),
                        "ceiling": ceiling["estimate"],
                        "ceiling_low": ceiling["ci_low"],
                        "ceiling_high": ceiling["ci_high"],
                    }
                )

            for family, model, exp in sorted(
                {(k[0], k[1], k[4]) for k in trained_keys}
            ):
                base = {"family": family, **meta, "metric": metric, "model": model}
                matched = [
                    b
                    for (f, m, d, b, e) in trained_keys
                    if (f, m, d, e) == (family, model, 1, exp)
                    and (family, model, 5, b, exp) in cell_values
                ]
                # one contrast per budget, no average over budgets
                contrasts.extend(
                    {
                        "contrast": "depth",
                        **base,
                        "depth": "R1-R5",
                        "budget": b,
                        **summarize(
                            cell_values[(family, model, 1, b, exp)]
                            - cell_values[(family, model, 5, b, exp)]
                        ),
                    }
                    for b in matched
                )
                if (family, model) in zero_keys:
                    zero = cell_values[zero_keys[(family, model)]]
                    for f, m, d, b, e in trained_keys:
                        if (f, m, e) == (family, model, exp):
                            contrasts.append(
                                {
                                    "contrast": "training",
                                    **base,
                                    "depth": d,
                                    "budget": b,
                                    **summarize(cell_values[(f, m, d, b, e)] - zero),
                                }
                            )
            # B - A: the same conditions and seeds, another trainer
            contrasts.extend(
                {
                    "contrast": "family",
                    "family": "B-A",
                    **meta,
                    "metric": metric,
                    "model": m,
                    "depth": d,
                    "budget": b,
                    **summarize(
                        cell_values[(f, m, d, b, e)] - cell_values[("A", m, d, b, e)]
                    ),
                }
                for f, m, d, b, e in trained_keys
                if f == "B" and ("A", m, d, b, e) in cell_values
            )

    write_csv(out_dir / "curves.csv", curves)
    write_csv(out_dir / "contrasts.csv", contrasts)
    print_success(
        f"Wrote {len(curves)} curve and {len(contrasts)} contrast rows to {out_dir}"
    )

    def fmt(row: dict[str, object]) -> str:
        low, high = row["ci_low"], row["ci_high"]
        return f"{row['estimate']:+.3f} [{low:+.3f}, {high:+.3f}]  p {row['p']:.3f}"

    print_header("E1: R 1 - R 5 (95% CI, bootstrap p)")
    console.print(
        create_summary_table(
            {
                f"{r['family']} {r['group']} {r['model']} {r['budget']}": fmt(r)
                for r in contrasts
                if r["contrast"] == "depth" and r["metric"] == "e1"
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze the grid")
    parser.add_argument(
        "--config", type=Path, required=True, help="an experiment's config"
    )
    main(parser.parse_args().config)
