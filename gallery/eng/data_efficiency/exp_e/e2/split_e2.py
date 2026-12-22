#!/usr/bin/env python3
"""Draw experiment E-2's verb split and the training-rating cap.

Reads the sentences and ratings that experiment E-1's ``folds.py`` writes,
shuffles the verbs with ``split.seed`` into test, dev and training verbs,
counts each
configuration's training ratings (training verbs x every frame but the held-out
one; the control keeps all frames) and sets the cap to the smallest count.
Writes ``items/split.json``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import yaml

from bead.cli.display import print_header, print_info, print_success

CONTROL = "control"


def split_verbs(
    verbs: list[str], n_test: int, n_dev: int, seed: int
) -> dict[str, list[str]]:
    """Shuffle verbs into test, dev and training verbs.

    Parameters
    ----------
    verbs
        Verb lemmas.
    n_test
        Number of test verbs.
    n_dev
        Number of dev verbs.
    seed
        Shuffle seed.

    Returns
    -------
    dict[str, list[str]]
        Sorted ``test``, ``dev`` and ``train`` verbs.
    """
    order = sorted(verbs)
    Random(seed).shuffle(order)
    return {
        "test": sorted(order[:n_test]),
        "dev": sorted(order[n_test : n_test + n_dev]),
        "train": sorted(order[n_test + n_dev :]),
    }


def training_counts(
    ratings: list[dict[str, object]], train_verbs: set[str], frames: list[str]
) -> dict[str, int]:
    """Training ratings of each configuration.

    Parameters
    ----------
    ratings
        Rating rows with ``verb`` and ``frame``.
    train_verbs
        Training verbs.
    frames
        All frames.

    Returns
    -------
    dict[str, int]
        Count per held-out frame, and ``control`` (no frame held out).
    """
    per_frame = Counter(str(r["frame"]) for r in ratings if r["verb"] in train_verbs)
    total = sum(per_frame.values())
    return {frame: total - per_frame[frame] for frame in frames} | {CONTROL: total}


def main(config_path: Path) -> None:
    """Write the split, the frame order and the cap.

    Parameters
    ----------
    config_path
        Path to the configuration file.
    """
    base_dir = Path(__file__).parent
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    paths: dict[str, str] = config["paths"]
    section: dict[str, int] = config["split"]

    print_header("Experiment E-2 split")
    with open(base_dir / paths["ratings"], encoding="utf-8") as handle:
        ratings = [json.loads(line) for line in handle]
    verbs = sorted({str(r["verb"]) for r in ratings})
    frames = sorted({str(r["frame"]) for r in ratings})
    split = split_verbs(verbs, section["n_test"], section["n_dev"], section["seed"])
    counts = training_counts(ratings, set(split["train"]), frames)
    cap = min(counts.values())
    held = [counts[f] for f in frames]
    print_info(
        f"{len(split['test'])} test / {len(split['dev'])} dev / "
        f"{len(split['train'])} training verbs; {len(frames)} frames"
    )
    print_info(
        f"training ratings: frame models {min(held):,}-{max(held):,}, "
        f"control {counts[CONTROL]:,}; cap {cap:,}"
    )
    record = {
        **section,
        "frames": frames,  # frame model i holds out frames[i]
        "cap": cap,
        "counts": counts,
        "test_verbs": split["test"],
        "dev_verbs": split["dev"],
        "train_verbs": split["train"],
    }
    out = base_dir / paths["split"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print_success(f"Wrote {paths['split']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_e2.yaml"
    )
    main(parser.parse_args().config)
