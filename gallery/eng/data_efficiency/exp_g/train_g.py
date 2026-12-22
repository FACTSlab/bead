#!/usr/bin/env python3
"""Train one run of experiment G and score every sentence.

``--run t`` trains run t of ``items/design_g.json`` on the ratings of its
verb x frame cells, capped as in experiment F-2 (the surplus dropped equally
over frames) and paired as in experiment E-1 (one pair per kept rating), with
E-1's trainer and early-stopping rule. The dev pairs come from the dev verbs
(G-2: without the run's kind) x all frames. Writes ``scores.jsonl`` and
``metrics.json`` to ``results/runs/<run id>/``. A finished run is skipped if it
was trained on the same design. Adapted from ``exp_f/train_f.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from exp_e.e1.train_cv import LoggedForcedChoiceModel, build_config, score_sentences
from shared.pairs import all_pairs, cap_ratings, pairs_per_rating, to_items
from shared.prepare_data import load_jsonl
from shared.zero_shot import resolve_device

from bead.cli.display import print_error, print_header, print_info, print_success
from exp_g.design_g import training_cells


def main(args: argparse.Namespace) -> None:
    """Train one design run and write its scores and metrics.

    Parameters
    ----------
    args
        Parsed command-line arguments.
    """
    base_dir = Path(__file__).parent
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    paths: dict[str, str] = config["paths"]
    training: dict[str, object] = config["training"]
    design = json.loads((base_dir / paths["design"]).read_text())
    if not 0 <= args.run < len(design["runs"]):
        print_error(f"--run must be in 0-{len(design['runs']) - 1}")
        sys.exit(1)
    run: dict[str, object] = design["runs"][args.run]
    out_dir = base_dir / paths["runs_dir"] / str(run["id"])
    done = out_dir / "metrics.json"
    if done.exists() and not args.force:
        if json.loads(done.read_text())["design_run"] != run:
            print_error(f"{out_dir} was trained on another design; rerun with --force")
            sys.exit(1)
        print_info(f"Done already: {out_dir} (use --force to rerun)")
        return

    cells = training_cells(run, design["frames"])
    held_out = set(design["split"]["test_verbs"]) | set(design["split"]["dev_verbs"])
    if held_out & {verb for verb, _ in cells}:
        raise ValueError("the run trains on test or dev verbs")
    dev_verbs = set(design["split"]["dev_verbs"])
    if "kind" in run:
        dev_verbs -= set(design["kinds"][run["kind"]])
    rows = load_jsonl(base_dir / paths["sentences"])
    index = {(r["verb"], r["frame"]): i for i, r in enumerate(rows)}
    texts = [str(r["sentence"]) for r in rows]
    available, dev_ratings = [], []
    for r in load_jsonl(base_dir / paths["ratings"]):
        cell = (r["verb"], r["frame"])
        r["sentence_index"] = index[cell]
        if cell in cells:
            available.append(r)
        elif r["verb"] in dev_verbs:
            dev_ratings.append(r)
    if len(available) != run["n_available"]:
        raise ValueError(f"{len(available)} ratings, design says {run['n_available']}")

    print_header(f"{run['id']}: {len(cells):,} training sentences")
    seed = int(run["seed"])  # type: ignore[call-overload]
    train_ratings = cap_ratings(available, int(design["cap"]), seed)
    train_pairs = pairs_per_rating(train_ratings, seed)
    dev_seed = int(config["dev_seed"])
    dev_pairs = all_pairs(dev_ratings, dev_seed)[: int(config["max_dev_pairs"])]
    items, labels, raters = to_items(train_pairs, texts, seed)
    dev_items, dev_labels, _ = to_items(dev_pairs, texts, dev_seed)
    print_info(
        f"{len(available):,} available -> {len(train_ratings):,} training ratings "
        f"-> {len(items):,} pairs from {len(set(raters))} raters; "
        f"{len(dev_items):,} dev pairs from {len(dev_verbs)} verbs"
    )

    device = resolve_device(str(training["device"]))
    torch.manual_seed(seed)
    model = LoggedForcedChoiceModel(build_config(training, device))
    model.dev_log = []
    model.dev_labels = dev_labels
    start = time.perf_counter()
    bead_metrics = model.train(
        items, labels, validation_items=dev_items, validation_labels=dev_labels
    )
    train_seconds = round(time.perf_counter() - start, 1)
    print_info(f"Scoring {len(texts):,} sentences")
    start = time.perf_counter()
    scores, saturated = score_sentences(
        model, texts, str(config["scoring"]["reference_sentence"])
    )
    score_seconds = round(time.perf_counter() - start, 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "scores.jsonl", "w", encoding="utf-8") as handle:
        for row, score in zip(rows, scores, strict=True):
            record = {"verb": row["verb"], "frame": row["frame"], "score": score}
            handle.write(json.dumps(record) + "\n")
    epochs_run = len(model.dev_log) - 1  # the last entry is the restored model
    metrics = {
        "design_run": run,
        "device": device,
        "training": training,
        "n_train_ratings": len(train_ratings),
        "n_train_pairs": len(items),
        "n_dev_pairs": len(dev_items),
        "epochs_run": epochs_run,
        "dev_cross_entropy_per_epoch": model.dev_log[:epochs_run],
        **{k: float(v) for k, v in bead_metrics.items()},
        "train_seconds": train_seconds,
        "score_seconds": score_seconds,
        "n_saturated": saturated,
    }
    done.write_text(json.dumps(metrics, indent=1) + "\n")
    print_success(
        f"{run['id']}: {epochs_run} epochs, dev CE {min(model.dev_log):.4f}, "
        f"train {train_seconds:.0f} s, score {score_seconds:.0f} s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=int, required=True, help="design run index")
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_g.yaml"
    )
    parser.add_argument("--force", action="store_true")
    main(parser.parse_args())
