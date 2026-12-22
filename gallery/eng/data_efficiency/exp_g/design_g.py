#!/usr/bin/env python3
"""Draw the training data of every experiment G run.

Writes ``items/design_g.json``: G-1's sparse runs (tasks 0-19), G-2's runs
(20-59) and F-2a's random arm as G-1's dense arm (60-69). The dense runs were
trained in experiment F; they are listed so that they can be retrained on the
machine that trains the sparse runs.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import yaml
from shared.prepare_data import load_jsonl

from bead.cli.display import print_header, print_info, print_success


def sparse_frames(
    verbs: list[str], groups: list[list[int]], n_per_group: int, rng: Random
) -> dict[str, list[int]]:
    """Give every verb ``n_per_group`` frames from each group of frames.

    Verbs are visited in random order and take the frames used least so far,
    ties broken at random, so the frames of a group end up with equally many
    verbs (within one).

    Parameters
    ----------
    verbs
        Training verbs.
    groups
        Frame indices of each group (one group of all frames, or one per family).
    n_per_group
        Frames per verb and group.
    rng
        Random generator.

    Returns
    -------
    dict[str, list[int]]
        Sorted frame indices of every verb.
    """
    used: Counter[int] = Counter()
    chosen: dict[str, list[int]] = {}
    for verb in rng.sample(verbs, len(verbs)):
        picks: list[int] = []
        for group in groups:
            order = sorted(rng.sample(group, len(group)), key=lambda f: used[f])
            picks += order[:n_per_group]
        used.update(picks)
        chosen[verb] = sorted(picks)
    return {verb: chosen[verb] for verb in sorted(chosen)}


def draw_g1(
    verbs: list[str], families: list[int], n_frames: int, n_draws: int, seed: int
) -> list[dict[str, object]]:
    """G-1's sparse runs, random and family arm alternating.

    Parameters
    ----------
    verbs
        Training verbs.
    families
        PCA family of every frame.
    n_frames
        Frames per verb in the random arm.
    n_draws
        Runs per arm.
    seed
        Seed of one generator used for all draws in order.

    Returns
    -------
    list[dict[str, object]]
        Runs with ``frames_of``, the frame indices of every training verb.
    """
    everything = [list(range(len(families)))]
    by_family = [
        [j for j, k in enumerate(families) if k == family]
        for family in sorted(set(families))
    ]
    rng = Random(seed)
    return [
        {
            "id": f"g1_{arm}_d{draw:02d}",
            "sub": "g1",
            "arm": arm,
            "draw": draw,
            "frames_of": sparse_frames(verbs, groups, n, rng),
        }
        for draw in range(n_draws)
        for arm, groups, n in (
            ("sparse_random", everything, n_frames),
            ("sparse_family", by_family, 1),
        )
    ]


def draw_g2(
    verbs: list[str], kinds: dict[str, set[str]], n_draws: int, seed: int
) -> list[dict[str, object]]:
    """G-2's runs: one kind of verb left out, or equally many random verbs.

    Parameters
    ----------
    verbs
        Training verbs.
    kinds
        Verbs of each kind, by the kind's name.
    n_draws
        Runs per kind and arm.
    seed
        Seed of one generator used for all draws in order.

    Returns
    -------
    list[dict[str, object]]
        Runs with ``train_verbs`` (x all frames) and ``kind``.
    """
    rng = Random(seed)
    runs: list[dict[str, object]] = []
    for kind, members in kinds.items():
        kept = sorted(set(verbs) - members)
        for draw in range(n_draws):
            random_kept = sorted(rng.sample(sorted(verbs), len(kept)))
            for arm, chosen in (("kind_out", kept), ("random_out", random_kept)):
                runs.append(
                    {
                        "id": f"g2_{kind}_{arm}_d{draw:02d}",
                        "sub": "g2",
                        "arm": arm,
                        "draw": draw,
                        "kind": kind,
                        "train_verbs": chosen,
                    }
                )
    return runs


def main(args: argparse.Namespace) -> None:
    """Write the design.

    Parameters
    ----------
    args
        Parsed command-line arguments.
    """
    base_dir = Path(__file__).parent
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    paths: dict[str, str] = config["paths"]
    out = base_dir / paths["design"]
    if out.exists() and not args.force:
        print_info(f"Kept the existing {paths['design']} (use --force to rebuild)")
        return

    print_header("Experiment G design")
    split = json.loads((base_dir / paths["split"]).read_text())
    f1 = json.loads((base_dir / paths["design_f1"]).read_text())
    f2 = json.loads((base_dir / paths["design_f2"]).read_text())
    for name, design in (("F-1", f1), ("F-2", f2)):
        for key in ("frames", "train_verbs", "dev_verbs"):
            if split[key] != design["split"][key]:
                raise ValueError(f"the split's {key} differ from {name}'s design")
    frames: list[str] = split["frames"]
    train_verbs: list[str] = split["train_verbs"]
    kinds = {
        name: {v for v, groups in f2["verbnet_groups"].items() if str(group) in groups}
        for name, group in config["g2"]["kinds"].items()
    }

    g1, g2 = config["g1"], config["g2"]
    families = [f1["families"]["f1a"][f] for f in frames]
    runs = draw_g1(train_verbs, families, g1["n_frames"], g1["n_draws"], g1["seed"])
    runs += draw_g2(train_verbs, kinds, g2["n_draws"], g2["seed"])
    for t, run in enumerate(runs):
        run["seed"] = config["seed"] + t
    for t, run in enumerate(f2["runs"]):
        if (run["sub"], run["arm"]) == ("f2a", "random"):
            runs.append(
                {
                    "id": f"g1_dense_d{run['draw']:02d}",
                    "sub": "g1",
                    "arm": "dense",
                    "draw": run["draw"],
                    "train_verbs": run["train_verbs"],
                    "seed": f2["seed_offset"] + t,
                    "f_run": run["id"],
                }
            )

    per_cell = Counter(
        (str(r["verb"]), str(r["frame"]))
        for r in load_jsonl(base_dir / paths["ratings"])
    )
    cap = int(f2["cap"])
    for run in runs:
        cells = training_cells(run, frames)
        run["n_available"] = sum(per_cell[cell] for cell in cells)
        if run["n_available"] < cap:
            raise ValueError(f"{run['id']} has fewer ratings than the cap {cap}")
    record = {
        "frames": frames,
        "split": {
            k: split[k] for k in ("frames", "train_verbs", "dev_verbs", "test_verbs")
        },
        "kinds": {name: sorted(members) for name, members in kinds.items()},
        "cap": cap,
        "runs": runs,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n")
    for name, members in kinds.items():
        n_train = len(members & set(train_verbs))
        n_test = len(members & set(split["test_verbs"]))
        print_info(f"{name}: {n_train} training and {n_test} test verbs")
    print_success(f"Wrote {paths['design']}: {len(runs)} runs, cap {cap:,} ratings")


def training_cells(run: dict[str, object], frames: list[str]) -> set[tuple[str, str]]:
    """(verb, frame) cells a run trains on."""
    if "frames_of" in run:
        frames_of: dict[str, list[int]] = run["frames_of"]  # type: ignore[assignment]
        return {(v, frames[j]) for v, chosen in frames_of.items() for j in chosen}
    return {(v, f) for v in run["train_verbs"] for f in frames}  # type: ignore[union-attr]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_g.yaml"
    )
    parser.add_argument("--force", action="store_true", help="rebuild the design")
    main(parser.parse_args())
