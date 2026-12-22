#!/usr/bin/env python3
"""Train one fold of experiment E-1 and score every sentence.

Fold ``k`` trains bead's ``ForcedChoiceModel`` (independent per-sentence scoring)
on within-rater pairs sampled from the ratings of every verb outside fold ``k``
and its dev verbs, stops early on dev-pair cross-entropy, and then scores all
sentences (held-out and seen) against one fixed reference sentence. Writes
``scores.jsonl``, ``metrics.json`` and ``run_config.json`` to
``results/runs/fold{k}/`` (or, with ``--pairs``, a pilot run in
``results/pilot/fold{k}_p{N}/``). ``--rep r`` (r > 0) retrains the same fold
with other pair and initialization seeds into ``fold{k}_rep{r}/``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from shared.pairs import TEMPLATE_ID, pairs_per_rating, sample_pairs, to_items
from shared.prepare_data import load_jsonl
from shared.zero_shot import resolve_device

from bead.active_learning.models.forced_choice import ForcedChoiceModel
from bead.cli.display import print_error, print_header, print_info, print_success
from bead.config.active_learning import ForcedChoiceModelConfig, MixedEffectsConfig
from bead.items.item import Item

VALIDATION = "_validation_"  # participant id bead gives dev items while training


# --- model ------------------------------------------------------------------


class LoggedForcedChoiceModel(ForcedChoiceModel):
    """``ForcedChoiceModel`` that records dev cross-entropy at each evaluation.

    bead's training loop scores the dev items with participant id
    ``_validation_`` after every epoch and once more after restoring the best
    state, so ``dev_log`` holds one entry per epoch plus a final one.
    """

    dev_labels: list[str] | None = None
    dev_log: list[float]

    def _do_predict_proba(
        self, items: list[Item], participant_ids: list[str]
    ) -> np.ndarray:
        proba = super()._do_predict_proba(items, participant_ids)
        labels = self.dev_labels
        if (
            labels is not None
            and len(items) == len(labels)
            and participant_ids
            and participant_ids[0] == VALIDATION
        ):
            assert self.option_names is not None
            index = [self.option_names.index(label) for label in labels]
            chosen = np.clip(proba[np.arange(len(index)), index], 1e-9, 1.0)
            self.dev_log.append(float(-np.mean(np.log(chosen))))
            print_info(f"dev cross-entropy {self.dev_log[-1]:.4f}")
        return proba


def build_config(training: dict[str, object], device: str) -> ForcedChoiceModelConfig:
    """Bead's forced-choice config from the ``training`` section."""
    return ForcedChoiceModelConfig(
        model_name=str(training["model"]),
        max_length=int(training["max_length"]),  # type: ignore[arg-type]
        encoder_mode=training["encoder_mode"],  # type: ignore[arg-type]
        scoring_mode=training["scoring_mode"],  # type: ignore[arg-type]
        learning_rate=float(training["learning_rate"]),  # type: ignore[arg-type]
        batch_size=int(training["batch_size"]),  # type: ignore[arg-type]
        num_epochs=int(training["epochs"]),  # type: ignore[arg-type]
        early_stopping_patience=int(training["early_stopping_patience"]),  # type: ignore[arg-type]
        device=device,  # type: ignore[arg-type]
        mixed_effects=MixedEffectsConfig(mode=training["mixed_effects_mode"]),  # type: ignore[arg-type]
    )


def score_sentences(
    model: ForcedChoiceModel, sentences: list[str], reference: str
) -> tuple[list[float], int]:
    """Score sentences as log P(s) - log P(reference): a(s) - a(reference).

    Parameters
    ----------
    model
        A trained independent-scoring model.
    sentences
        Sentences to score.
    reference
        The fixed comparison sentence.

    Returns
    -------
    tuple[list[float], int]
        Scores, and how many had a probability of exactly 0 or 1 (saturated).
    """
    items = [
        Item(
            item_template_id=TEMPLATE_ID,
            rendered_elements={"option_a": s, "option_b": reference},
        )
        for s in sentences
    ]
    proba = model.predict_proba(items).astype(np.float64)
    assert model.option_names is not None
    a, b = model.option_names.index("option_a"), model.option_names.index("option_b")
    saturated = int(np.sum((proba[:, a] == 0) | (proba[:, b] == 0)))
    clipped = np.clip(proba, 1e-45, 1.0)
    return (np.log(clipped[:, a]) - np.log(clipped[:, b])).tolist(), saturated


# --- main -------------------------------------------------------------------


def main(args: argparse.Namespace) -> None:
    """Train one fold and write its scores and metrics.

    Parameters
    ----------
    args
        Parsed command-line arguments.
    """
    base_dir = Path(__file__).parent
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    paths: dict[str, str] = config["paths"]
    pair_section: dict[str, object] = config["pairs"]
    training: dict[str, object] = config["training"]
    pilot = args.pairs is not None
    per_rating = not pilot and pair_section["n_train_pairs"] == "per_rating"
    n_train = (
        0 if per_rating else int(args.pairs if pilot else pair_section["n_train_pairs"])
    )  # type: ignore[arg-type]
    suffix = f"_rep{args.rep}" if args.rep else ""
    if pilot:
        out_dir = base_dir / paths["pilot_dir"] / f"fold{args.fold}_p{n_train}{suffix}"
    else:
        out_dir = base_dir / paths["runs_dir"] / f"fold{args.fold}{suffix}"
    if (out_dir / "metrics.json").exists() and not args.force:
        print_info(f"Done already: {out_dir} (use --force to rerun)")
        return

    folds = json.loads((base_dir / paths["folds"]).read_text())
    fold = folds["folds"][args.fold]
    test, dev = set(fold["test_verbs"]), set(fold["dev_verbs"])
    rows = load_jsonl(base_dir / paths["sentences"])
    index = {(r["verb"], r["frame"]): i for i, r in enumerate(rows)}
    texts = [str(r["sentence"]) for r in rows]
    train_ratings, dev_ratings = [], []
    for r in load_jsonl(base_dir / paths["ratings"]):
        r["sentence_index"] = index[(r["verb"], r["frame"])]
        if r["verb"] in dev:
            dev_ratings.append(r)
        elif r["verb"] not in test:
            train_ratings.append(r)

    label = "one per rating" if per_rating else f"{n_train:,}"
    print_header(f"Fold {args.fold}{suffix}: {label} training pairs")
    base_seed = int(pair_section["seed"]) + args.fold  # type: ignore[arg-type]
    seed = base_seed + 100 * args.rep  # replicates resample the training pairs
    weighting = str(pair_section["weighting"])
    start = time.perf_counter()
    if per_rating:
        train_pairs = pairs_per_rating(train_ratings, seed)
    else:
        train_pairs = sample_pairs(train_ratings, n_train, weighting, seed)
    # dev pairs do not depend on the replicate: same early-stopping set
    dev_pairs = sample_pairs(
        dev_ratings,
        int(pair_section["n_dev_pairs"]),  # type: ignore[arg-type]
        weighting,
        base_seed + 1000,
    )
    items, labels, raters = to_items(train_pairs, texts, seed)
    dev_items, dev_labels, _ = to_items(dev_pairs, texts, base_seed + 1000)
    n_verbs = len({str(r["verb"]) for r in train_ratings})
    print_info(
        f"{len(train_ratings):,} training ratings ({n_verbs} verbs) -> "
        f"{len(items):,} pairs from {len(set(raters))} raters; "
        f"{len(dev_items):,} dev pairs ({len(dev)} verbs); "
        f"{time.perf_counter() - start:.0f} s"
    )
    if len(set(labels)) < 2:
        print_error("All training pairs name one option; cannot train.")
        sys.exit(1)

    device = resolve_device(str(training["device"]))
    model_config = build_config(training, device)
    torch.manual_seed(int(training["seed"]) + args.rep)  # type: ignore[arg-type]
    model = LoggedForcedChoiceModel(model_config)
    model.dev_log = []
    model.dev_labels = dev_labels
    start = time.perf_counter()
    bead_metrics = model.train(
        items, labels, validation_items=dev_items, validation_labels=dev_labels
    )
    train_seconds = round(time.perf_counter() - start, 1)

    print_info(f"Scoring {len(texts):,} sentences")
    start = time.perf_counter()
    reference = str(config["scoring"]["reference_sentence"])
    scores, saturated = score_sentences(model, texts, reference)
    score_seconds = round(time.perf_counter() - start, 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "scores.jsonl", "w", encoding="utf-8") as handle:
        for row, score in zip(rows, scores, strict=True):
            record = {"verb": row["verb"], "frame": row["frame"], "fold": row["fold"]}
            handle.write(json.dumps(record | {"score": score}) + "\n")
    epochs_run = max(len(model.dev_log) - 1, 0)
    metrics = {
        "fold": args.fold,
        "rep": args.rep,
        "device": device,
        "n_train_pairs": len(items),
        "n_dev_pairs": len(dev_items),
        "weighting": "per_rating" if per_rating else weighting,
        "n_train_ratings": len(train_ratings),
        "n_ratings_used": len({(r, i) for w, lo, r in train_pairs for i in (w, lo)}),
        "epochs_run": epochs_run,
        "dev_cross_entropy_per_epoch": model.dev_log[:epochs_run],
        "dev_cross_entropy": min(model.dev_log) if model.dev_log else math.nan,
        **{k: float(v) for k, v in bead_metrics.items()},
        "train_seconds": train_seconds,
        "score_seconds": score_seconds,
        "n_scored": len(scores),
        "n_saturated": saturated,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "model_config": model_config.model_dump(),
                "pairs": {**pair_section, "n_train_pairs": n_train or "per_rating"},
                "rep": args.rep,
                "pair_seed": seed,
                "torch_seed": int(training["seed"]) + args.rep,  # type: ignore[arg-type]
                "training": training,
                "reference_sentence": reference,
                "folds": {k: v for k, v in folds.items() if k != "folds"},
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    print_success(
        f"{out_dir.name}: {epochs_run} epochs, "
        f"dev CE {metrics['dev_cross_entropy']:.4f}, "
        f"train {train_seconds:.0f} s, score {score_seconds:.0f} s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument(
        "--pairs", type=int, default=None, help="pilot: training pairs (else config)"
    )
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_e1.yaml"
    )
    parser.add_argument(
        "--rep", type=int, default=0, help="replicate: other pair and init seeds"
    )
    parser.add_argument("--force", action="store_true")
    main(parser.parse_args())
