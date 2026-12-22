#!/usr/bin/env python3
"""Train one 2AFC acceptability model on one condition and score the test sets.

Two trainers share the conditions, their pairs and the output format
(``--trainer``):

- ``bt`` (experiments B-1/B-2): ``bt_scorer.py``'s per-sentence Bradley-Terry
  scorer, which gives every test sentence its own score directly.
- ``pair`` (experiments A-1/A-2, the default): bead's ``ForcedChoiceModel``,
  described below.

The pair classifier is bead's ``ForcedChoiceModel``, trained as
``argument_structure/train_acceptability_model.py`` trains it: a single encoder
reads both options joined into one input, a new head maps the pooled state to
two logits (option A or B), and bead's Hugging Face trainer runs ``epochs``
epochs with early stopping on dev cross-entropy after each epoch, restoring the
best weights. ``mixed_effects_mode`` is ``fixed``: bead's trainer does not fit
random intercepts (it never optimizes them), and pairs built from Likert
ratings carry no rater preference for position A or B. Nothing starts from
the model's zero-shot score, so a run with too little data can end below the
zero-shot baseline. ``forced_choice.py`` adds last-token pooling so that
autoregressive models fit the same model.

A pair classifier gives no score per sentence, so each test set is scored
round-robin: every ordered pair of its sentences is classified, and a
sentence's score is its mean probability of winning over all its pairs in both
orders.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Collection
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import yaml
from bt_scorer import BTScorer, dev_sample, to_pairs
from conditions import (
    StoredRating,
    build_pairs,
    condition_pairs,
    load_group,
    pairing_from_config,
    shared_training,
)
from forced_choice import PilotForcedChoiceModel, Pooling

from bead.active_learning.config import MixedEffectsConfig
from bead.cli.display import (
    console,
    create_summary_table,
    print_error,
    print_header,
    print_info,
    print_success,
)
from bead.config.active_learning import ForcedChoiceModelConfig
from bead.items.item import Item


def labels_and_raters(items: list[Item]) -> tuple[list[str], list[str]]:
    """Read each pair's gold option and rater from its metadata."""
    labels = [str(item.item_metadata["label"]) for item in items]
    raters = [str(item.item_metadata["participant_id"]) for item in items]
    return labels, raters


def resolve_device(requested: str) -> str:
    """Map ``auto`` to mps, cuda or cpu."""
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_model_config(
    model_name: str, training: dict[str, object], device: str
) -> ForcedChoiceModelConfig:
    """Bead's forced-choice config with the ``training`` section's values."""
    return ForcedChoiceModelConfig(
        model_name=model_name,
        max_length=int(training["max_length"]),  # type: ignore[arg-type]
        encoder_mode="single_encoder",
        learning_rate=float(training["learning_rate"]),  # type: ignore[arg-type]
        batch_size=int(training["batch_size"]),  # type: ignore[arg-type]
        num_epochs=int(training["epochs"]),  # type: ignore[arg-type]
        device=device,  # type: ignore[arg-type]
        early_stopping_patience=int(training["early_stopping_patience"]),  # type: ignore[arg-type]
        mixed_effects=MixedEffectsConfig(mode=training["mixed_effects_mode"]),  # type: ignore[arg-type]
    )


# --- round-robin scoring ----------------------------------------------------


def round_robin_pairs(n: int) -> list[tuple[int, int]]:
    """Every ordered pair ``(i, j)``, ``i != j``, of ``n`` sentences."""
    return [(i, j) for i in range(n) for j in range(n) if i != j]


def win_rates(n: int, pairs: list[tuple[int, int]], p_first: np.ndarray) -> np.ndarray:
    """Mean probability of winning per sentence over its round-robin pairs.

    Parameters
    ----------
    n
        Number of sentences.
    pairs
        Ordered pairs ``(i, j)``: sentence ``i`` is option A.
    p_first
        P(option A preferred) per pair.

    Returns
    -------
    np.ndarray
        Shape ``(n,)``.
    """
    first = np.array([i for i, _ in pairs])
    second = np.array([j for _, j in pairs])
    wins = np.bincount(first, p_first, n) + np.bincount(second, 1 - p_first, n)
    games = np.bincount(first, minlength=n) + np.bincount(second, minlength=n)
    return wins / games


def round_robin_scores(
    model: PilotForcedChoiceModel, sentences: list[str], chunk_size: int
) -> np.ndarray:
    """Score sentences by their mean win probability against each other."""
    pairs = round_robin_pairs(len(sentences))
    template = uuid4()
    p_first = np.empty(len(pairs))
    first = model.option_names.index("option_a")  # type: ignore[union-attr]
    for start in range(0, len(pairs), chunk_size):
        batch = pairs[start : start + chunk_size]
        items = [
            Item(
                item_template_id=template,
                rendered_elements={"option_a": sentences[i], "option_b": sentences[j]},
            )
            for i, j in batch
        ]
        proba = model.predict_proba(items)
        p_first[start : start + len(batch)] = proba[:, first]
    return win_rates(len(sentences), pairs, p_first)


# --- main -------------------------------------------------------------------


def load_config(config_path: Path) -> dict[str, object]:
    """Load the YAML configuration file."""
    with open(config_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def find_condition(path: Path, condition_id: str) -> dict[str, object]:
    """Return one row of ``items/conditions.jsonl``."""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["condition_id"] == condition_id:
                return row
    raise KeyError(condition_id)


def dev_pairs(
    dev: dict[tuple[str, str], list[StoredRating]], pairing_section: dict[str, object]
) -> list[Item]:
    """Build the experiment's dev pairs (fixed: seed 0)."""
    ratings = [rating for cell in dev.values() for rating in cell]
    return build_pairs(ratings, pairing_from_config(pairing_section), 0)


def evaluation_set(
    row: dict[str, object], experiments: Collection[str] | None = None
) -> str | None:
    """Return the test set of a sentence (e.g. ``test_simple``), or None.

    Only the groups of ``experiments`` count (all when None).
    """
    groups: dict[str, str] = row["groups"]  # type: ignore[assignment]
    found = sorted(
        {
            g
            for name, g in groups.items()
            if g.startswith("test_") and (experiments is None or name in experiments)
        }
    )
    return found[0] if found else None


def run_name(condition_id: str, model_name: str) -> str:
    """Directory name for a run, e.g. ``exp1_n600_r5_s0__gpt2``."""
    return f"{condition_id}__{model_name.split('/')[-1]}"


def main(args: argparse.Namespace) -> None:
    """Train one (condition, model) run and write scores and metrics.

    Parameters
    ----------
    args
        Parsed command-line arguments.
    """
    base_dir = args.config.resolve().parent
    config = load_config(args.config)
    paths: dict[str, str] = config["paths"]  # type: ignore[assignment]
    training: dict[str, object] = dict(config["training"][args.trainer])  # type: ignore[index]
    models: dict[str, dict[str, object]] = config["models"]  # type: ignore[assignment]
    pairing_section: dict[str, object] = config["conditions"]["pairing"]  # type: ignore[index]

    if args.model not in models:
        print_error(f"Unknown model {args.model}; add it to config.yaml models:")
        sys.exit(1)
    pooling: Pooling = models[args.model]["pooling"]  # type: ignore[assignment]

    runs_dir = base_dir / paths["runs_dirs"][args.trainer]  # type: ignore[index]
    out_dir = runs_dir / run_name(args.condition, args.model)
    if (out_dir / "metrics.json").exists() and not args.force:
        print_info(f"Done already: {out_dir} (use --force to rerun)")
        return

    condition = find_condition(base_dir / paths["conditions"], args.condition)
    experiment = str(condition["experiment"])
    sentences_path = base_dir / paths["sentences"]
    ratings_path = base_dir / paths["ratings"]

    print_header(f"{args.condition} | {args.model} | {args.trainer}")
    pool = load_group(sentences_path, ratings_path, experiment, "train_pool")
    ratings_by_id = {r.rating_id: r for cell in pool.values() for r in cell}
    pairing = pairing_from_config(pairing_section)
    train_items = condition_pairs(condition, ratings_by_id, pairing)
    dev = load_group(sentences_path, ratings_path, experiment, "dev")
    dev_items = dev_pairs(dev, pairing_section)
    labels, raters = labels_and_raters(train_items)
    dev_labels, _ = labels_and_raters(dev_items)
    print_info(
        f"{len(train_items):,} train pairs from {len(set(raters)):,} raters, "
        f"{len(dev_items):,} dev pairs, {pooling} pooling"
    )
    if len(set(labels)) < 2:
        print_error("The condition's pairs all name one option; cannot train.")
        sys.exit(1)

    device = resolve_device(str(training["device"]))
    seed = int(condition["seed"])  # type: ignore[arg-type]
    # the test sentences of every experiment trained on this condition's frames
    # (Experiment 2 scores Experiment 1's models; prepare_data.py tags them)
    scored = shared_training(config["experiments"], experiment)  # type: ignore[arg-type]
    with open(sentences_path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    rows = [row for row in rows if evaluation_set(row, scored) is not None]
    scores: dict[int, float] = {}

    if args.trainer == "bt":
        model_config = None
        scorer = BTScorer(args.model, pooling, training, device, seed)
        start = time.perf_counter()
        train_metrics = scorer.train(
            to_pairs(train_items),
            dev_sample(to_pairs(dev_items), int(training["dev_max_pairs"])),  # type: ignore[arg-type]
        )
        train_seconds = round(time.perf_counter() - start, 1)
        start = time.perf_counter()
        values = scorer.score([str(r["sentence"]) for r in rows])
        scores = dict(enumerate(values))
        score_seconds = round(time.perf_counter() - start, 1)
    else:
        model_config = build_model_config(args.model, training, device)
        torch.manual_seed(seed)
        model = PilotForcedChoiceModel(
            model_config,
            pooling,
            int(training["score_chunk_size"]),  # type: ignore[arg-type]
        )
        start = time.perf_counter()
        bead_metrics = model.train(
            train_items,
            labels,
            participant_ids=raters,
            validation_items=dev_items,
            validation_labels=dev_labels,
        )
        train_metrics = {k: float(v) for k, v in bead_metrics.items()}
        train_seconds = round(time.perf_counter() - start, 1)

        # each test set scored round-robin on its own
        start = time.perf_counter()
        chunk = int(training["score_chunk_size"])  # type: ignore[arg-type]
        sets = [evaluation_set(r, scored) for r in rows]
        for test_set in sorted(set(sets)):  # type: ignore[type-var]
            index = [k for k, s in enumerate(sets) if s == test_set]
            values = round_robin_scores(
                model, [rows[k]["sentence"] for k in index], chunk
            )
            scores |= dict(zip(index, values.tolist(), strict=True))
        score_seconds = round(time.perf_counter() - start, 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "scores.jsonl", "w", encoding="utf-8") as handle:
        for k in sorted(scores):
            record = {"verb": rows[k]["verb"], "frame": rows[k]["frame"]}
            handle.write(json.dumps(record | {"score": scores[k]}) + "\n")
    metrics = {
        "condition_id": args.condition,
        "model": args.model,
        "trainer": args.trainer,
        "pooling": pooling,
        "device": device,
        "n_train_pairs": len(train_items),
        "n_dev_pairs": len(dev_items),
        **train_metrics,
        "train_seconds": train_seconds,
        "n_scored": len(scores),
        "score_seconds": score_seconds,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "model_config": (
                    None
                    if model_config is None
                    else json.loads(model_config.model_dump_json())
                ),
                "trainer": args.trainer,
                "pooling": pooling,
                "training": training,
                "condition": {
                    k: v
                    for k, v in condition.items()
                    if k not in ("rating_ids", "verbs")
                },
            },
            indent=2,
        )
        + "\n"
    )

    print_success(f"Wrote {out_dir}")
    dev_accuracy = metrics.get("best_dev_accuracy", float("nan"))
    console.print(
        create_summary_table(
            {
                "train / dev accuracy": (
                    f"{metrics.get('train_accuracy', float('nan')):.4f} / "
                    f"{metrics.get('val_accuracy', dev_accuracy):.4f}"
                ),
                "train / score time": f"{train_seconds} s / {score_seconds} s",
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a 2AFC acceptability classifier on one condition"
    )
    parser.add_argument("--condition", required=True, help="e.g. exp1_n600_r5_s0")
    parser.add_argument("--model", required=True, help="a key of config.yaml models:")
    parser.add_argument(
        "--config", type=Path, required=True, help="an experiment's config"
    )
    parser.add_argument(
        "--trainer",
        choices=["pair", "bt"],
        default="pair",
        help="pair = experiments A (ForcedChoiceModel), bt = B (per-sentence scorer)",
    )
    parser.add_argument("--force", action="store_true", help="rerun if done")
    main(parser.parse_args())
