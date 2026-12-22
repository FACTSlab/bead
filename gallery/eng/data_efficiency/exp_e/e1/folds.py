#!/usr/bin/env python3
"""Prepare experiment E-1's data: sentences, ratings and random verb folds.

Reads MegaAcceptability with ``shared/prepare_data.py``'s loaders, deals the verbs into
``folds.n_folds`` random folds and, for each fold, draws ``folds.dev_verbs``
early-stopping verbs from the other folds. Writes ``items/sentences.jsonl``
(one row per verb x frame, with its fold), ``items/ratings.jsonl`` and
``items/folds.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import fmean

from shared.prepare_data import (
    FRAME_INFO,
    Rating,
    ensure_dataset,
    load_config,
    load_normalized,
    load_ratings,
    write_jsonl,
)

from bead.cli.display import print_error, print_header, print_info, print_success


def make_folds(verbs: list[str], n_folds: int, seed: int) -> dict[str, int]:
    """Deal shuffled verbs into folds of near-equal size.

    Parameters
    ----------
    verbs
        Verb lemmas.
    n_folds
        Number of folds.
    seed
        Shuffle seed.

    Returns
    -------
    dict[str, int]
        The fold of each verb.
    """
    order = sorted(verbs)
    Random(seed).shuffle(order)
    return {verb: i % n_folds for i, verb in enumerate(order)}


def dev_verbs(fold_of: dict[str, int], fold: int, n_dev: int, seed: int) -> list[str]:
    """Draw a fold's early-stopping verbs from the other folds.

    Parameters
    ----------
    fold_of
        The fold of each verb.
    fold
        The fold being trained (its verbs are test verbs).
    n_dev
        Number of dev verbs.
    seed
        Base seed; fold ``k`` uses ``seed + k``.

    Returns
    -------
    list[str]
        Sorted dev verbs, none from ``fold``.
    """
    others = sorted(verb for verb, k in fold_of.items() if k != fold)
    return sorted(Random(seed + fold).sample(others, n_dev))


def build_sentences(
    ratings: list[Rating],
    normalized: dict[tuple[str, str], object],
    fold_of: dict[str, int],
) -> list[dict[str, object]]:
    """One row per verb x frame sentence, with its fold and human scores.

    Parameters
    ----------
    ratings
        Filtered ratings.
    normalized
        Normalized ratings per (verb, frame) (``shared.prepare_data.Normalized``).
    fold_of
        The fold of each verb.

    Returns
    -------
    list[dict[str, object]]
        Rows sorted by verb, then frame.

    Raises
    ------
    ValueError
        If a cell has more than one sentence or lacks a normalized rating.
    """
    by_cell: dict[tuple[str, str], list[Rating]] = defaultdict(list)
    for rating in ratings:
        by_cell[(rating.verb, rating.frame)].append(rating)
    rows: list[dict[str, object]] = []
    for (verb, frame), cell in sorted(by_cell.items()):
        sentences = {rating.sentence for rating in cell}
        if len(sentences) != 1:
            raise ValueError(f"{verb} / {frame}: {len(sentences)} distinct sentences")
        if (verb, frame) not in normalized:
            raise ValueError(f"{verb} / {frame}: no normalized rating")
        norm = normalized[(verb, frame)]
        rows.append(
            {
                "verb": verb,
                "verbform": norm.verbform,  # type: ignore[attr-defined]
                "frame": frame,
                "sentence": sentences.pop(),
                **asdict(FRAME_INFO[frame]),
                "fold": fold_of[verb],
                "evaluated": True,  # zero_shot.py scores evaluated rows
                "n_ratings": len(cell),
                "mean_response": fmean(rating.response for rating in cell),
                "responsenorm": norm.responsenorm,  # type: ignore[attr-defined]
                "responsevar": norm.responsevar,  # type: ignore[attr-defined]
            }
        )
    return rows


def main(config_path: Path) -> None:
    """Write sentences, ratings and folds.

    Parameters
    ----------
    config_path
        Path to the configuration file.
    """
    base_dir = Path(__file__).parent
    config = load_config(config_path)
    paths: dict[str, str] = config["paths"]  # type: ignore[assignment]
    data: dict[str, object] = config["data"]  # type: ignore[assignment]
    section: dict[str, int] = config["folds"]  # type: ignore[assignment]

    print_header("Loading MegaAcceptability")
    dataset_dir = ensure_dataset(base_dir / paths["cache_dir"], data)
    ratings = load_ratings(
        dataset_dir / str(data["raw_file"]), native_only=bool(data["native_only"])
    )
    normalized = load_normalized(dataset_dir / str(data["normalized_file"]))
    verbs = sorted({rating.verb for rating in ratings})
    frames = {rating.frame for rating in ratings}
    if frames != set(FRAME_INFO):
        print_error(f"Frame mismatch: {sorted(frames ^ set(FRAME_INFO))}")
        sys.exit(1)
    print_success(
        f"{len(ratings):,} ratings, {len(verbs):,} verbs, {len(frames)} frames"
    )

    print_header("Folds")
    fold_of = make_folds(verbs, section["n_folds"], section["seed"])
    folds = [
        {
            "fold": k,
            "test_verbs": sorted(v for v, f in fold_of.items() if f == k),
            "dev_verbs": dev_verbs(fold_of, k, section["dev_verbs"], section["seed"]),
        }
        for k in range(section["n_folds"])
    ]
    sizes = [len(f["test_verbs"]) for f in folds]
    print_info(f"{section['n_folds']} folds of {min(sizes)}-{max(sizes)} test verbs")

    sentences = build_sentences(ratings, normalized, fold_of)
    write_jsonl(base_dir / paths["sentences"], sentences)
    write_jsonl(
        base_dir / paths["ratings"],
        [{"rating_id": i, **asdict(r)} for i, r in enumerate(ratings)],
    )
    record = {**section, "folds": folds}
    (base_dir / paths["folds"]).write_text(json.dumps(record, indent=2) + "\n")
    print_success(
        f"Wrote {len(sentences):,} sentences, {len(ratings):,} ratings, "
        f"{paths['folds']}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_e1.yaml"
    )
    main(parser.parse_args().config)
