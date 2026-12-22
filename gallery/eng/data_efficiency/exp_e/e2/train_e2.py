#!/usr/bin/env python3
"""Train one run of experiment E-2 and score every sentence.

``--frame i`` trains frame model i: the training verbs x every frame except
``frames[i]`` of ``items/split.json``; ``--control`` trains on the training
verbs x all frames. The run's ratings are capped at the split's cap (the
surplus dropped equally over its frames), paired as in experiment E-1 (one pair
per kept rating), trained with experiment E-1's trainer and early-stopping rule
on dev pairs from the dev verbs x the run's training frames, and then every
sentence is scored against the reference sentence. ``--rep r`` sets the seeds
(pair seed + 100 r, init seed + r). Writes ``scores.jsonl``, ``metrics.json``
and ``run_config.json`` to ``results/runs/frame{ii}_rep{r}/`` or
``control_rep{r}/`` (``--pairs N``: N sampled pairs, a quick check, into
``results/smoke/``).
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
from shared.pairs import cap_ratings, pairs_per_rating, sample_pairs, to_items
from shared.prepare_data import load_jsonl
from shared.zero_shot import resolve_device

from bead.cli.display import print_error, print_header, print_info, print_success
from exp_e.e1.train_cv import LoggedForcedChoiceModel, build_config, score_sentences

CONTROL_INDEX = 50  # seed offset of the control (frame models use 0-49)


def main(args: argparse.Namespace) -> None:
    """Train one frame model or control run and write its scores and metrics.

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
    split = json.loads((base_dir / paths["split"]).read_text())
    frames: list[str] = split["frames"]
    if args.control:
        held_out, offset, name = None, CONTROL_INDEX, f"control_rep{args.rep}"
    else:
        if not 0 <= args.frame < len(frames):
            print_error(f"--frame must be in 0-{len(frames) - 1}")
            sys.exit(1)
        held_out, offset = frames[args.frame], args.frame
        name = f"frame{args.frame:02d}_rep{args.rep}"
    smoke = args.pairs is not None
    if smoke:
        name += f"_p{args.pairs}"
    out_dir = base_dir / paths["smoke_dir" if smoke else "runs_dir"] / name
    if (out_dir / "metrics.json").exists() and not args.force:
        print_info(f"Done already: {out_dir} (use --force to rerun)")
        return

    train_verbs, dev_verbs = set(split["train_verbs"]), set(split["dev_verbs"])
    rows = load_jsonl(base_dir / paths["sentences"])
    index = {(r["verb"], r["frame"]): i for i, r in enumerate(rows)}
    texts = [str(r["sentence"]) for r in rows]
    available, dev_ratings = [], []
    for r in load_jsonl(base_dir / paths["ratings"]):
        if r["frame"] == held_out:
            continue
        r["sentence_index"] = index[(r["verb"], r["frame"])]
        if r["verb"] in train_verbs:
            available.append(r)
        elif r["verb"] in dev_verbs:
            dev_ratings.append(r)

    print_header(f"{name}: held out {held_out or 'nothing (control)'}")
    base_seed = int(pair_section["seed"]) + offset  # type: ignore[arg-type]
    seed = base_seed + 100 * args.rep
    weighting = str(pair_section["weighting"])
    start = time.perf_counter()
    train_ratings = cap_ratings(available, int(split["cap"]), seed)
    if smoke:
        train_pairs = sample_pairs(train_ratings, args.pairs, weighting, seed)
    else:
        train_pairs = pairs_per_rating(train_ratings, seed)
    # dev pairs do not depend on the seed: the same stopping set for every rep
    dev_pairs = sample_pairs(
        dev_ratings,
        int(pair_section["n_dev_pairs"]),  # type: ignore[arg-type]
        weighting,
        base_seed + 1000,
    )
    items, labels, raters = to_items(train_pairs, texts, seed)
    dev_items, dev_labels, _ = to_items(dev_pairs, texts, base_seed + 1000)
    n_frames = len({str(r["frame"]) for r in train_ratings})
    print_info(
        f"{len(available):,} available -> {len(train_ratings):,} training ratings "
        f"({n_frames} frames) -> {len(items):,} pairs from {len(set(raters))} "
        f"raters; {len(dev_items):,} dev pairs; "
        f"{time.perf_counter() - start:.0f} s"
    )
    if len(set(labels)) < 2:
        print_error("All training pairs name one option; cannot train.")
        sys.exit(1)

    device = resolve_device(str(training["device"]))
    model_config = build_config(training, device)
    torch_seed = int(training["seed"]) + args.rep  # type: ignore[arg-type]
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
        "held_out_frame": held_out,
        "frame_index": None if args.control else args.frame,
        "rep": args.rep,
        "device": device,
        "n_available_ratings": len(available),
        "n_train_ratings": len(train_ratings),
        "n_train_frames": n_frames,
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
                "split": {k: split[k] for k in ("n_test", "n_dev", "seed", "cap")},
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
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--frame", type=int, help="index of the held-out frame")
    which.add_argument("--control", action="store_true", help="no frame held out")
    parser.add_argument("--rep", type=int, default=0, help="seed replicate")
    parser.add_argument(
        "--pairs", type=int, default=None, help="quick check: sampled training pairs"
    )
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_e2.yaml"
    )
    parser.add_argument("--force", action="store_true")
    main(parser.parse_args())
