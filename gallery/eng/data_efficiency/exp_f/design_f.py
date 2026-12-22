#!/usr/bin/env python3
"""Build experiment F-1's frame families and its runs (F-1a and F-1b).

Reads experiment E-1's sentences and ratings and experiment E-2's verb split;
every run trains on its frames x the training verbs.

- **F-1a (PCA).** The training verbs' ``responsenorm`` as a verbs x frames
  matrix, frames centered, PCA by SVD, and k-means on each frame's loadings on
  the first components.
- **F-1b (frame tree).** The hand-written families of ``f1b_families.yaml``
  (the first layer of the tree the frames were built from), numbered in the
  file's order.

For each, every draw gives two runs: the family arm (one random frame from each
family) and the random arm (as many frames drawn from all frames). The two
sub-experiments train on different numbers of frames, so each is capped at the
smallest training count over its own runs (recorded per run). F-1a's runs come
first (tasks 0-19) and are those of the original F-1a design. Writes
``items/design_f1.json`` (with the split it was built from, which training
checks); an existing design is kept unless ``--force`` is given. Prints the
``sbatch --array`` range that covers its runs.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
import yaml
from shared.prepare_data import load_jsonl
from sklearn.cluster import KMeans

from bead.cli.display import print_header, print_info, print_success


def frame_loadings(
    gold: np.ndarray, n_components: int
) -> tuple[np.ndarray, np.ndarray]:
    """PCA loadings of the frames (columns) and the explained variance shares.

    Parameters
    ----------
    gold
        Verbs x frames scores.
    n_components
        Number of components kept.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Frames x components loadings (scaled by the component SD) and the
        variance share of every component.
    """
    centered = gold - gold.mean(axis=0)
    _, sv, vt = np.linalg.svd(centered, full_matrices=False)
    share = sv**2 / (sv**2).sum()
    loadings = vt[:n_components].T * sv[:n_components] / np.sqrt(len(gold))
    return loadings, share


def frame_families(loadings: np.ndarray, k: int, n_init: int, seed: int) -> list[int]:
    """K-means families of the frames, numbered by size (largest first).

    Ties in size are ordered by the family's first frame, so the numbering does
    not depend on k-means' arbitrary labels.

    Parameters
    ----------
    loadings
        Frames x components loadings.
    k
        Number of families.
    n_init
        K-means restarts.
    seed
        K-means seed.

    Returns
    -------
    list[int]
        Family of every frame, in the loadings' row order.
    """
    labels = KMeans(k, n_init=n_init, random_state=seed).fit_predict(loadings)
    first = {int(c): int(np.flatnonzero(labels == c)[0]) for c in set(labels)}
    sizes = Counter(int(c) for c in labels)
    order = sorted(sizes, key=lambda c: (-sizes[c], first[c]))
    rename = {c: i for i, c in enumerate(order)}
    return [rename[int(c)] for c in labels]


def read_f1b_families(path: Path, frames: list[str]) -> tuple[list[int], list[str]]:
    """F-1b family of every frame, from the hand-written family file.

    Parameters
    ----------
    path
        YAML file with ``families``: a list of ``name`` and ``frames``.
    frames
        All frames; each must be listed in exactly one family.

    Returns
    -------
    tuple[list[int], list[str]]
        Family of every frame (numbered in the file's order) and the family
        names.

    Raises
    ------
    ValueError
        If a frame is missing, listed twice or unknown.
    """
    with open(path, encoding="utf-8") as handle:
        listed: list[dict[str, object]] = yaml.safe_load(handle)["families"]
    family_of: dict[str, int] = {}
    for k, family in enumerate(listed):
        for frame in family["frames"]:  # type: ignore[union-attr]
            if frame in family_of:
                raise ValueError(f"{frame!r} is listed in two families")
            family_of[str(frame)] = k
    unknown = sorted(set(family_of) - set(frames))
    missing = sorted(set(frames) - set(family_of))
    if unknown or missing:
        raise ValueError(f"unknown frames {unknown}; frames without a family {missing}")
    return [family_of[f] for f in frames], [str(f["name"]) for f in listed]


def draw_f1a(
    frames: list[str],
    families: list[int],
    n_draws: int,
    seed: int,
    prefix: str = "f1a",
) -> list[dict[str, object]]:
    """Training frames of every F-1 run, family and random arm alternating.

    Parameters
    ----------
    frames
        All frames.
    families
        Family of every frame.
    n_draws
        Number of draws; each gives one run per arm.
    seed
        Seed of one generator used for all draws in order.
    prefix
        Run id prefix (the sub-experiment).

    Returns
    -------
    list[dict[str, object]]
        Runs in task order (draw 0 family, draw 0 random, draw 1 family, ...),
        each with ``id``, ``arm``, ``draw`` and sorted ``train_frames``.
    """
    members: dict[int, list[str]] = {}
    for frame, family in zip(frames, families, strict=True):
        members.setdefault(family, []).append(frame)
    n_families = len(members)
    rng = Random(seed)
    runs: list[dict[str, object]] = []
    for draw in range(n_draws):
        family_arm = [rng.choice(sorted(members[f])) for f in sorted(members)]
        random_arm = rng.sample(sorted(frames), n_families)
        for arm, chosen in (("family", family_arm), ("random", random_arm)):
            runs.append(
                {
                    "id": f"{prefix}_{arm}_d{draw:02d}",
                    "arm": arm,
                    "draw": draw,
                    "train_frames": sorted(chosen),
                }
            )
    return runs


def main(args: argparse.Namespace) -> None:
    """Write the F-1 design.

    Parameters
    ----------
    args
        Parsed command-line arguments.
    """
    base_dir = Path(__file__).parent
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    paths: dict[str, str] = config["paths"]
    out = base_dir / paths["design_f1"]
    if out.exists() and not args.force:
        print_info(f"Kept the existing {paths['design_f1']} (use --force to rebuild)")
        return

    print_header("Experiment F-1 design")
    split = json.loads((base_dir / paths["split"]).read_text())
    frames: list[str] = split["frames"]
    train_verbs: list[str] = split["train_verbs"]
    fi = {f: j for j, f in enumerate(frames)}
    vi = {v: i for i, v in enumerate(train_verbs)}
    gold = np.full((len(train_verbs), len(frames)), np.nan)
    for row in load_jsonl(base_dir / paths["sentences"]):
        if row["verb"] in vi and row.get("responsenorm") is not None:
            gold[vi[row["verb"]], fi[row["frame"]]] = row["responsenorm"]
    if np.isnan(gold).any():
        raise ValueError(f"{int(np.isnan(gold).sum())} training cells lack ratings")

    fam: dict[str, int] = config["frame_families"]
    loadings, share = frame_loadings(gold, fam["n_components"])
    families_a = frame_families(loadings, fam["k"], fam["n_init"], fam["seed"])
    families_b, names_b = read_f1b_families(base_dir / paths["f1b_families"], frames)
    for sub, families in (("f1a", families_a), ("f1b", families_b)):
        sizes = Counter(families)
        print_info(f"{sub}: families of {[sizes[f] for f in sorted(sizes)]} frames")
    print_info(
        f"f1a PCA: first {fam['n_components']} components explain "
        f"{share[: fam['n_components']].sum():.1%}"
    )

    per_frame = Counter(
        str(r["frame"])
        for r in load_jsonl(base_dir / paths["ratings"])
        if r["verb"] in vi
    )
    runs: list[dict[str, object]] = []
    caps: dict[str, int] = {}
    for sub, families in (("f1a", families_a), ("f1b", families_b)):
        section: dict[str, int] = config[sub]
        sub_runs = draw_f1a(frames, families, section["n_draws"], section["seed"], sub)
        for run in sub_runs:
            run["sub"] = sub
            run["n_available"] = sum(per_frame[f] for f in run["train_frames"])  # type: ignore[union-attr]
        caps[sub] = min(int(run["n_available"]) for run in sub_runs)  # type: ignore[arg-type]
        for run in sub_runs:
            run["cap"] = caps[sub]
        print_info(
            f"{sub}: {len(sub_runs)} runs (tasks {len(runs)}-"
            f"{len(runs) + len(sub_runs) - 1}); training ratings {caps[sub]:,}-"
            f"{max(int(r['n_available']) for r in sub_runs):,}; cap {caps[sub]:,}"  # type: ignore[arg-type]
        )
        runs.extend(sub_runs)
    record = {
        "frame_families": fam,
        "f1a": config["f1a"],
        "f1b": config["f1b"],
        "frames": frames,
        "split": {
            k: split[k]
            for k in ("seed", "n_test", "n_dev", "frames", "train_verbs", "dev_verbs")
        },
        "families": {
            "f1a": dict(zip(frames, families_a, strict=True)),
            "f1b": dict(zip(frames, families_b, strict=True)),
        },
        "family_names": {"f1b": names_b},
        "explained_variance": [float(s) for s in share[:10]],
        "loadings": {
            f: [float(x) for x in row] for f, row in zip(frames, loadings, strict=True)
        },
        "caps": caps,
        "runs": runs,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print_success(f"Wrote {paths['design_f1']}; cluster: --array=0-{len(runs) - 1}%2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_f.yaml"
    )
    parser.add_argument("--force", action="store_true", help="rebuild the design")
    main(parser.parse_args())
