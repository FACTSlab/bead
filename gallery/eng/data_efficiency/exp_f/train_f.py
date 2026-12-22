#!/usr/bin/env python3
"""Train one run of experiment F and score every sentence.

``--run t`` trains run t of a design (``--sub f1``: ``items/design_f1.json``,
F-1a and F-1b; ``--sub f2``: ``items/design_f2.json``, F-2a and F-2b): its
training frames (F-1; F-2: all) x its training verbs (F-2; F-1: all training
verbs of experiment E-2's split), capped at the run's cap (the design's, or
the run's own for F-1; the surplus dropped equally over its frames),
paired as in experiment E-1 (one pair per kept rating), trained with experiment
E-1's trainer and early-stopping rule on the distinct within-rater non-tied
pairs of the dev verbs x the run's training frames (at most
``pairs.max_dev_pairs``, a random subset that is the same for every run of a
design); then every sentence is scored against
the reference sentence. Run t uses pair seed ``pairs.seed + offset + t`` and
init seed ``training.seed + offset + t`` (offset: 0 for F-1, the design's
``seed_offset`` for F-2), so no two runs share a seed. A finished run is
skipped only if its recorded frames, verbs and cap match the design. Writes
``scores.jsonl``, ``metrics.json`` and ``run_config.json`` to
``results/runs/<run id>/`` (``--pairs N``: N sampled pairs, a quick check, into
``results/smoke/``). Adapted from ``exp_e/e2/train_e2.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import yaml
from exp_e.e1.train_cv import LoggedForcedChoiceModel, build_config, score_sentences
from shared.pairs import (
    all_pairs,
    cap_ratings,
    pairs_per_rating,
    sample_pairs,
    to_items,
)
from shared.prepare_data import load_jsonl
from shared.zero_shot import resolve_device

from bead.cli.display import print_error, print_header, print_info, print_success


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
    pair_section: dict[str, object] = config["pairs"]
    training: dict[str, object] = config["training"]
    design_key = {"f1": "design_f1", "f2": "design_f2"}[args.sub]
    design = json.loads((base_dir / paths[design_key]).read_text())
    offset = int(design.get("seed_offset", 0))
    runs: list[dict[str, object]] = design["runs"]
    if not 0 <= args.run < len(runs):
        print_error(f"--run must be in 0-{len(runs) - 1}")
        sys.exit(1)
    run = runs[args.run]
    cap = int(run.get("cap", design.get("cap")))  # type: ignore[arg-type]
    name = str(run["id"])
    smoke = args.pairs is not None
    if smoke:
        name += f"_p{args.pairs}"
    out_dir = base_dir / paths["smoke_dir" if smoke else "runs_dir"] / name
    done = out_dir / "metrics.json"
    if done.exists() and not args.force:
        old = json.loads(done.read_text())
        if (
            old.get("train_frames") != run.get("train_frames")
            or old.get("train_verbs") != run.get("train_verbs")
            or old.get("cap") != cap
        ):
            print_error(f"{out_dir} was trained on another design; rerun with --force")
            sys.exit(1)
        print_info(f"Done already: {out_dir} (use --force to rerun)")
        return

    split = json.loads((base_dir / paths["split"]).read_text())
    for key in ("frames", "train_verbs", "dev_verbs"):
        if split[key] != design["split"][key]:
            raise ValueError(f"the split's {key} differ from the design's")
    train_verbs = set(run.get("train_verbs") or split["train_verbs"])  # type: ignore[arg-type]
    if not train_verbs <= set(split["train_verbs"]):
        raise ValueError("the run trains on verbs outside the split's training verbs")
    dev_verbs = set(split["dev_verbs"])
    train_frames = set(run.get("train_frames") or split["frames"])  # type: ignore[arg-type]
    rows = load_jsonl(base_dir / paths["sentences"])
    index = {(r["verb"], r["frame"]): i for i, r in enumerate(rows)}
    texts = [str(r["sentence"]) for r in rows]
    available, dev_ratings = [], []
    for r in load_jsonl(base_dir / paths["ratings"]):
        if r["frame"] not in train_frames:
            continue
        r["sentence_index"] = index[(r["verb"], r["frame"])]
        if r["verb"] in train_verbs:
            available.append(r)
        elif r["verb"] in dev_verbs:
            dev_ratings.append(r)
    if len(available) != run["n_available"]:
        raise ValueError(
            f"{len(available)} training ratings, design says {run['n_available']}"
        )

    print_header(
        f"{name}: {len(train_verbs)} verbs x {len(train_frames)} frames "
        f"({run['arm']} arm)"
    )
    seed = int(pair_section["seed"]) + offset + args.run  # type: ignore[arg-type]
    weighting = str(pair_section["weighting"])
    start = time.perf_counter()
    train_ratings = cap_ratings(available, cap, seed)
    if smoke:
        train_pairs = sample_pairs(train_ratings, args.pairs, weighting, seed)
    else:
        train_pairs = pairs_per_rating(train_ratings, seed)
    # the dev draw does not depend on the run: runs with the same dev pool
    # (F-2: every run) stop on the same pairs
    dev_seed = int(pair_section["seed"]) + offset + 1000  # type: ignore[arg-type]
    max_dev = int(pair_section["max_dev_pairs"])  # type: ignore[arg-type]
    dev_pairs = all_pairs(dev_ratings, dev_seed)[:max_dev]
    items, labels, raters = to_items(train_pairs, texts, seed)
    dev_items, dev_labels, _ = to_items(dev_pairs, texts, dev_seed)
    print_info(
        f"{len(available):,} available -> {len(train_ratings):,} training ratings "
        f"-> {len(items):,} pairs from {len(set(raters))} raters; "
        f"{len(dev_items):,} dev pairs; {time.perf_counter() - start:.0f} s"
    )
    if len(set(labels)) < 2:
        print_error("All training pairs name one option; cannot train.")
        sys.exit(1)

    device = resolve_device(str(training["device"]))
    model_config = build_config(training, device)
    torch_seed = int(training["seed"]) + offset + args.run  # type: ignore[arg-type]
    torch.manual_seed(torch_seed)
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
            record = {"verb": row["verb"], "frame": row["frame"], "score": score}
            handle.write(json.dumps(record) + "\n")
    epochs_run = max(len(model.dev_log) - 1, 0)
    metrics = {
        "run": name,
        "run_index": args.run,
        "arm": run["arm"],
        "draw": run["draw"],
        "sub": run.get("sub", "f1a"),
        "train_frames": run.get("train_frames"),
        "train_verbs": run.get("train_verbs"),
        "device": device,
        "cap": cap,
        "n_available_ratings": len(available),
        "n_train_ratings": len(train_ratings),
        "n_train_pairs": len(items),
        "n_ratings_used": len({(r, i) for w, lo, r in train_pairs for i in (w, lo)}),
        "n_dev_pairs": len(dev_items),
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
                "pairs": pair_section | {"n_train_pairs": args.pairs or "per_rating"},
                "pair_seed": seed,
                "torch_seed": torch_seed,
                "training": training,
                "reference_sentence": reference,
                "cap": cap,
                "split": {k: split[k] for k in ("n_test", "n_dev", "seed")},
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    print_success(
        f"{name}: {epochs_run} epochs, dev CE {metrics['dev_cross_entropy']:.4f}, "
        f"train {train_seconds:.0f} s, score {score_seconds:.0f} s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=int, required=True, help="design run index")
    parser.add_argument(
        "--sub", choices=("f1", "f2"), default="f1", help="which design"
    )
    parser.add_argument(
        "--pairs", type=int, default=None, help="quick check: sampled training pairs"
    )
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_f.yaml"
    )
    parser.add_argument("--force", action="store_true")
    main(parser.parse_args())
