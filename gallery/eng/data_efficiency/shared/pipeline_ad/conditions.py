#!/usr/bin/env python3
"""Build the training conditions: rating subsets and their 2AFC pairs.

A condition is (experiment, budget N, depth R, seed). It takes
``V = N // (F * R)`` verbs from the experiment's train pool, all ``F`` training
frames of each verb, and ``R`` ratings per sentence. Wide + shallow is R = 1 with
many verbs; deep + narrow is R = 5 with few. The ``all`` budget is the whole pool
at full depth.

Within a seed, conditions are nested. Verbs are drawn from one seeded order of
the train-pool verbs, and each sentence's raters from one seeded order, so a
condition with fewer verbs or a lower depth is a subset of a larger one.

Likert ratings become 2AFC pairs with ``argument_structure``'s
``build_per_annotator_pairs`` (within-rater, non-tied pairs), built from the
condition's ratings only. Pairs are not stored: ``items/conditions.jsonl`` holds
each condition's rating ids and pair statistics, and ``condition_pairs`` rebuilds
the pairs deterministically for training.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import fmean

import yaml

from bead.cli.display import (
    console,
    print_error,
    print_header,
    print_info,
    print_success,
)
from bead.items.item import Item

# reuse argument_structure's Likert -> 2AFC pairing (read-only; imported, not copied)
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "argument_structure"))
from prepare_megaacceptability import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    PairingScope,
    RatingRow,
    build_per_annotator_pairs,
)

type Cell = tuple[str, str]


@dataclass(frozen=True)
class StoredRating:
    """A rating as written by ``prepare_data.py``.

    Attributes
    ----------
    rating_id
        Stable index into ``items/ratings.jsonl``.
    participant
        Annotator identifier.
    verb
        Verb lemma.
    frame
        Frame label.
    sentence
        Rated sentence.
    response
        Ordinal rating on the 1-7 scale.
    """

    rating_id: int
    participant: str
    verb: str
    frame: str
    sentence: str
    response: float


@dataclass(frozen=True)
class ConditionSpec:
    """One training condition.

    Attributes
    ----------
    experiment
        Experiment name (``exp1`` or ``exp2``).
    budget
        Rating budget N, or None for the whole train pool.
    depth
        Ratings per sentence R.
    seed
        Seed for the verb and rater orders.
    """

    experiment: str
    budget: int | None
    depth: int
    seed: int

    @property
    def condition_id(self) -> str:
        """Return a readable identifier such as ``exp1_n600_r5_s0``."""
        budget = "all" if self.budget is None else str(self.budget)
        return f"{self.experiment}_n{budget}_r{self.depth}_s{self.seed}"


@dataclass(frozen=True)
class Pairing:
    """Likert -> 2AFC pairing options passed to ``build_per_annotator_pairs``.

    Attributes
    ----------
    scope
        ``all``, ``same_verb`` or ``same_frame``.
    drop_ties
        Whether pairs with equal ratings are dropped.
    max_per_annotator
        Optional cap on pairs per annotator.
    """

    scope: PairingScope
    drop_ties: bool
    max_per_annotator: int | None


# --- loading ----------------------------------------------------------------


def load_config(config_path: Path) -> dict[str, object]:
    """Load the YAML configuration file."""
    with open(config_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def shared_training(experiments: dict[str, dict[str, object]], name: str) -> set[str]:
    """Experiments with the same training frames as ``name``, itself included.

    One set of runs serves them all: Experiment 2 scores Experiment 1's models.

    Parameters
    ----------
    experiments
        The ``experiments`` config section.
    name
        An experiment name.

    Returns
    -------
    set[str]
        The experiments whose test sets ``name``'s runs score.
    """
    frames = set(experiments[name]["train_frames"])  # type: ignore[arg-type]
    return {
        other
        for other, section in experiments.items()
        if set(section["train_frames"]) == frames  # type: ignore[arg-type]
    }


def load_group(
    sentences_path: Path, ratings_path: Path, experiment: str, group: str
) -> dict[Cell, list[StoredRating]]:
    """Return the ratings of one experiment group, keyed by (verb, frame).

    Parameters
    ----------
    sentences_path
        ``items/sentences.jsonl`` from ``prepare_data.py``.
    ratings_path
        ``items/ratings.jsonl`` from ``prepare_data.py``.
    experiment
        Experiment name.
    group
        Group name, e.g. ``train_pool`` or ``dev``.

    Returns
    -------
    dict[Cell, list[StoredRating]]
        Ratings per sentence cell, in file order.
    """
    cells: set[Cell] = set()
    with open(sentences_path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["groups"][experiment] == group:
                cells.add((row["verb"], row["frame"]))

    by_cell: dict[Cell, list[StoredRating]] = defaultdict(list)
    with open(ratings_path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if (row["verb"], row["frame"]) in cells:
                by_cell[(row["verb"], row["frame"])].append(
                    StoredRating(
                        rating_id=row["rating_id"],
                        participant=row["participant"],
                        verb=row["verb"],
                        frame=row["frame"],
                        sentence=row["sentence"],
                        response=row["response"],
                    )
                )
    return dict(by_cell)


# --- sampling ---------------------------------------------------------------


def plan_conditions(
    experiment: str,
    budgets: list[int | str],
    depths: list[int],
    seeds: list[int],
    *,
    n_verbs: int,
    n_frames: int,
) -> list[ConditionSpec]:
    """List the feasible conditions of one experiment.

    A numeric budget is feasible at depth R when ``1 <= N // (F * R) <= n_verbs``.
    ``all`` is run once per seed, at the largest depth.

    Parameters
    ----------
    experiment
        Experiment name.
    budgets
        Rating budgets; ``"all"`` for the whole train pool.
    depths
        Ratings per sentence.
    seeds
        Seeds.
    n_verbs
        Verbs in the train pool.
    n_frames
        Training frames F.

    Returns
    -------
    list[ConditionSpec]
        Conditions ordered by seed, budget, depth.
    """
    specs: list[ConditionSpec] = []
    for seed in seeds:
        for budget in budgets:
            if budget == "all":
                specs.append(ConditionSpec(experiment, None, max(depths), seed))
                continue
            for depth in depths:
                n_selected = int(budget) // (n_frames * depth)
                if 1 <= n_selected <= n_verbs:
                    specs.append(ConditionSpec(experiment, int(budget), depth, seed))
    return specs


def in_grid(condition: dict[str, object], grid: dict[str, object]) -> bool:
    """Whether a condition is a run of the ``grid`` config section.

    The full pool (budget ``all``) uses ``full_pool_seeds`` when given, the
    other budgets ``seeds``.
    """
    budgets: dict[str, list[int | str]] = grid["budgets"]  # type: ignore[assignment]
    seeds = grid["seeds"]
    if condition["budget"] == "all":
        seeds = grid.get("full_pool_seeds", seeds)
    return (
        condition["budget"] in budgets.get(str(condition["experiment"]), [])
        and condition["depth"] in grid["depths"]  # type: ignore[operator]
        and condition["seed"] in seeds  # type: ignore[operator]
    )


def verb_order(verbs: list[str], seed: int) -> list[str]:
    """Return the seeded order in which a seed's conditions take verbs."""
    order = sorted(verbs)
    Random(seed).shuffle(order)
    return order


def rater_order(ratings: list[StoredRating], seed: int) -> list[StoredRating]:
    """Return a sentence's ratings in the seed's order.

    The order depends only on the seed and the sentence, so depth R takes the
    first R ratings and every depth below R is a subset.
    """
    order = sorted(ratings, key=lambda rating: rating.participant)
    if order:
        Random(f"{seed}|{order[0].verb}|{order[0].frame}").shuffle(order)
    return order


def sample_condition(
    spec: ConditionSpec,
    pool: dict[Cell, list[StoredRating]],
    frames: list[str],
) -> tuple[list[str], list[StoredRating]]:
    """Select a condition's verbs and ratings from the train pool.

    Parameters
    ----------
    spec
        The condition.
    pool
        Train-pool ratings per cell.
    frames
        The experiment's training frames.

    Returns
    -------
    tuple[list[str], list[StoredRating]]
        The selected verbs (in draw order) and their ratings.
    """
    verbs = sorted({verb for verb, _ in pool})
    if spec.budget is None:
        n_selected = len(verbs)
    else:
        n_selected = spec.budget // (len(frames) * spec.depth)
    selected = verb_order(verbs, spec.seed)[:n_selected]
    ratings: list[StoredRating] = []
    for verb in selected:
        for frame in frames:
            cell = pool.get((verb, frame), [])
            ratings.extend(rater_order(cell, spec.seed)[: spec.depth])
    return selected, ratings


# --- pairing ----------------------------------------------------------------


def build_pairs(ratings: list[StoredRating], pairing: Pairing, seed: int) -> list[Item]:
    """Convert ratings into within-rater 2AFC items.

    Parameters
    ----------
    ratings
        The ratings to pair.
    pairing
        Pairing options.
    seed
        Seed for option order and the per-annotator cap.

    Returns
    -------
    list[Item]
        Items from ``build_per_annotator_pairs``, with ``label`` and
        ``participant_id`` in metadata.
    """
    rows = [
        RatingRow(
            participant_id=rating.participant,
            verb=rating.verb,
            frame=rating.frame,
            sentence=rating.sentence,
            rating=rating.response,
        )
        for rating in ratings
    ]
    return build_per_annotator_pairs(
        rows,
        scope=pairing.scope,
        drop_ties=pairing.drop_ties,
        max_per_annotator=pairing.max_per_annotator,
        seed=seed,
    )


def pair_stats(items: list[Item]) -> dict[str, int]:
    """Summarize a pair set.

    Parameters
    ----------
    items
        2AFC items from ``build_pairs``.

    Returns
    -------
    dict[str, int]
        Pair counts by type, distinct sentence pairs, and distinct sentence pairs
        that different raters decided in opposite directions.
    """
    counts: dict[str, int] = {"same_verb": 0, "same_frame": 0, "cross": 0}
    winners: dict[frozenset[str], set[str]] = defaultdict(set)
    participants: set[str] = set()
    for item in items:
        metadata = item.item_metadata
        counts[str(metadata["pair_type"])] += 1
        participants.add(str(metadata["participant_id"]))
        option_a = item.rendered_elements["option_a"]
        option_b = item.rendered_elements["option_b"]
        winner = option_a if metadata["label"] == "option_a" else option_b
        winners[frozenset((option_a, option_b))].add(winner)
    return {
        "n_pairs": len(items),
        **counts,
        "n_participants": len(participants),
        "sentence_pairs": len(winners),
        "conflicting_sentence_pairs": sum(len(w) > 1 for w in winners.values()),
    }


def condition_pairs(
    condition: dict[str, object],
    ratings_by_id: dict[int, StoredRating],
    pairing: Pairing,
) -> list[Item]:
    """Rebuild a stored condition's 2AFC items (for training).

    Parameters
    ----------
    condition
        One row of ``items/conditions.jsonl``.
    ratings_by_id
        Train-pool ratings keyed by ``rating_id``.
    pairing
        Pairing options (from ``config.yaml``).

    Returns
    -------
    list[Item]
        The same pairs the statistics were computed from.
    """
    ids: list[int] = condition["rating_ids"]  # type: ignore[assignment]
    seed = int(condition["seed"])  # type: ignore[arg-type]
    return build_pairs([ratings_by_id[i] for i in ids], pairing, seed)


def pairing_from_config(section: dict[str, object]) -> Pairing:
    """Read the ``conditions.pairing`` config section."""
    cap = section.get("max_per_annotator")
    return Pairing(
        scope=section["scope"],  # type: ignore[arg-type]
        drop_ties=bool(section["drop_ties"]),
        max_per_annotator=None if cap is None else int(cap),  # type: ignore[arg-type]
    )


# --- main -------------------------------------------------------------------


def main(config_path: Path, only: list[str] | None) -> None:
    """Sample every condition, pair it, and write rating ids with pair statistics.

    Parameters
    ----------
    config_path
        Path to the configuration file.
    only
        Experiments to build; all when None.
    """
    base_dir = config_path.resolve().parent
    config = load_config(config_path)
    paths: dict[str, str] = config["paths"]  # type: ignore[assignment]
    section: dict[str, object] = config["conditions"]  # type: ignore[assignment]
    experiments: dict[str, dict[str, object]] = config["experiments"]  # type: ignore[assignment]
    pairing = pairing_from_config(section["pairing"])  # type: ignore[arg-type]
    budgets: dict[str, list[int | str]] = section["budgets"]  # type: ignore[assignment]
    depths: list[int] = section["depths"]  # type: ignore[assignment]
    seeds: list[int] = section["seeds"]  # type: ignore[assignment]

    sentences_path = base_dir / paths["sentences"]
    ratings_path = base_dir / paths["ratings"]
    if not sentences_path.exists():
        print_error("items/sentences.jsonl not found. Run prepare_data.py first.")
        sys.exit(1)

    # only experiments with budgets train; Experiment 2 reuses Experiment 1's runs
    names = only or list(budgets)
    rows: list[dict[str, object]] = []
    for name in names:
        frames: list[str] = list(experiments[name]["train_frames"])  # type: ignore[arg-type]
        print_header(f"{name}: {len(frames)} training frames")
        pool = load_group(sentences_path, ratings_path, name, "train_pool")
        dev = load_group(sentences_path, ratings_path, name, "dev")
        n_verbs = len({verb for verb, _ in pool})
        n_pool = sum(len(cell) for cell in pool.values())
        print_info(
            f"train pool: {n_verbs} verbs, {len(pool):,} sentences, {n_pool:,} ratings"
        )

        dev_ratings = [rating for cell in dev.values() for rating in cell]
        dev_stats = pair_stats(build_pairs(dev_ratings, pairing, seed=0))
        print_info(
            f"dev: {len(dev_ratings):,} ratings -> {dev_stats['n_pairs']:,} pairs"
        )

        specs = plan_conditions(
            name, budgets[name], depths, seeds, n_verbs=n_verbs, n_frames=len(frames)
        )
        stats_cache: dict[tuple[int, ...], dict[str, int]] = {}
        with console.status(f"[bold]Pairing {len(specs)} conditions...[/bold]"):
            for spec in specs:
                verbs, ratings = sample_condition(spec, pool, frames)
                ids = tuple(sorted(rating.rating_id for rating in ratings))
                if ids not in stats_cache:
                    # orientation depends on the seed, but no statistic does
                    stats_cache[ids] = pair_stats(
                        build_pairs(ratings, pairing, spec.seed)
                    )
                rows.append(
                    {
                        "condition_id": spec.condition_id,
                        "experiment": spec.experiment,
                        "budget": "all" if spec.budget is None else spec.budget,
                        "depth": spec.depth,
                        "seed": spec.seed,
                        "n_verbs": len(verbs),
                        "n_sentences": len({(r.verb, r.frame) for r in ratings}),
                        "n_ratings": len(ratings),
                        "pairs": stats_cache[ids],
                        "verbs": verbs,
                        "rating_ids": list(ids),
                    }
                )
        print_success(f"{len(specs)} conditions")

        # mean pairs per budget x depth across seeds
        table: dict[tuple[str, int], list[int]] = defaultdict(list)
        for row in rows:
            if row["experiment"] == name:
                key = (str(row["budget"]), int(row["depth"]))  # type: ignore[arg-type]
                table[key].append(row["pairs"]["n_pairs"])  # type: ignore[index]
        for (budget, depth), values in table.items():
            console.print(f"  N {budget:>5}  R {depth}  pairs {fmean(values):>11,.0f}")

    output = base_dir / paths["conditions"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print_success(f"Wrote {len(rows)} conditions to {paths['conditions']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sample training conditions and their 2AFC pair statistics"
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to configuration file",
    )
    parser.add_argument(
        "--experiment",
        action="append",
        default=None,
        help="Experiment to build (repeatable; default: all)",
    )
    args = parser.parse_args()
    main(args.config, args.experiment)
