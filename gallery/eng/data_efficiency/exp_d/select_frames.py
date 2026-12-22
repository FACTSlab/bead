#!/usr/bin/env python3
"""Order experiment D's frames for batch-wise runs.

Each frame is summarized by two means over its sentences in ``paths.sentences``:
``responsenorm`` (MegaAcceptability's normalized acceptability) and
``responsevar`` (its variability). Both are standardized across the frames and
the score is z(``responsevar``) - z(``responsenorm``): a low score means an
acceptable frame with low variability, which puts the simple frames ``NP Ved``
and ``NP Ved NP`` at the low end.

Frames are ranked by that score and visited in a fixed quantile order: the frame
at quantile 0.5, then 0.25, 0.75, 0.125, 0.625, ... (a van der Corput sequence
over the ranks, skipping frames already taken). Every prefix of the order is
spread over the score, so each batch extends a balanced sample. Frames already
in ``grid.budgets`` come first, in their config order, so finished batches keep
their place.

Writes ``frame_order.json`` next to the sentences and prints the order in
batches. A batch is run by adding its experiments to ``grid.budgets`` and
``analysis.groups`` in ``config_d.yaml``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import fmean, pstdev

import yaml

from bead.cli.display import console, print_success


def van_der_corput(k: int) -> float:
    """Return the k-th base-2 van der Corput term (0.5, 0.25, 0.75, ...)."""
    q, digit = 0.0, 0.5
    while k:
        q += digit * (k & 1)
        k >>= 1
        digit /= 2
    return q


def quantile_order(ranked: list[str], first: Iterable[str] = ()) -> list[str]:
    """Visit ``ranked`` (low to high) at quantiles 0.5, 0.25, 0.75, ...

    Parameters
    ----------
    ranked
        Frames sorted by score.
    first
        Frames to put in front, in this order (frames already run); the
        quantile order skips them.

    Returns
    -------
    list[str]
        Every frame once; each prefix after ``first`` is spread over the ranks.
    """
    order = list(first)
    taken = set(order)
    k = 1
    while len(order) < len(ranked):
        frame = ranked[int(van_der_corput(k) * len(ranked))]
        if frame not in taken:
            order.append(frame)
            taken.add(frame)
        k += 1
    return order


def standardize(values: dict[str, float]) -> dict[str, float]:
    """Return z-scores across the frames (population SD)."""
    mean, sd = fmean(values.values()), pstdev(values.values())
    return {frame: (v - mean) / sd for frame, v in values.items()}


def frame_scores(norm: dict[str, float], var: dict[str, float]) -> dict[str, float]:
    """Score frames by z(``responsevar``) - z(``responsenorm``).

    Parameters
    ----------
    norm
        Mean ``responsenorm`` per frame.
    var
        Mean ``responsevar`` per frame.

    Returns
    -------
    dict[str, float]
        The score per frame; acceptable, low-variability frames score low.
    """
    z_norm, z_var = standardize(norm), standardize(var)
    return {frame: z_var[frame] - z_norm[frame] for frame in norm}


def main(args: argparse.Namespace) -> None:
    """Score the frames, order them and write ``frame_order.json``.

    Parameters
    ----------
    args
        Parsed command-line arguments.
    """
    base_dir = Path(__file__).parent
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    sentences_path = base_dir / config["paths"]["sentences"]
    # experiment D: one experiment per training frame
    experiment_of = {
        section["train_frames"][0]: name
        for name, section in config["experiments"].items()
        if len(section["train_frames"]) == 1
    }
    frame_of = {name: frame for frame, name in experiment_of.items()}
    already_run = [frame_of[name] for name in config["grid"]["budgets"]]

    norms: dict[str, list[float]] = defaultdict(list)
    variances: dict[str, list[float]] = defaultdict(list)
    with open(sentences_path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            norms[row["frame"]].append(float(row["responsenorm"]))
            variances[row["frame"]].append(float(row["responsevar"]))
    norm = {frame: fmean(v) for frame, v in norms.items()}
    var = {frame: fmean(v) for frame, v in variances.items()}
    z_norm, z_var = standardize(norm), standardize(var)
    score = frame_scores(norm, var)
    ranked = sorted(score, key=lambda f: (score[f], f))

    rows = [
        {
            "order": i,
            "batch": (i - 1) // args.batch_size + 1,
            "experiment": experiment_of.get(frame),
            "frame": frame,
            "run": frame in already_run,
            "score": score[frame],
            "rank": ranked.index(frame) + 1,
            "responsenorm": norm[frame],
            "responsevar": var[frame],
            "z_responsenorm": z_norm[frame],
            "z_responsevar": z_var[frame],
        }
        for i, frame in enumerate(quantile_order(ranked, already_run), start=1)
    ]
    out = sentences_path.parent / "frame_order.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")

    for row in rows:
        mark = "run" if row["run"] else "   "
        console.print(
            f"  batch {row['batch']:>2} {mark}  {row['experiment']}"
            f"  rank {row['rank']:>2}  {row['score']:+.2f}  {row['frame']}"
        )
    print_success(f"Wrote {len(rows)} frames to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Order frames for batch-wise runs")
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_d.yaml"
    )
    parser.add_argument("--batch-size", type=int, default=2, help="frames per batch")
    main(parser.parse_args())
