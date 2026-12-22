#!/usr/bin/env python3
"""Run the grid: every selected condition × every selected model, for one trainer.

The conditions are the rows of ``items/conditions.jsonl`` whose budget, depth
and seed are in ``config.yaml`` → ``grid`` (R 1 vs R 5 at 150-1,400 ratings
plus the full pool, which has its own seeds). The models come from
``grid.models``, or ``--model``; ``--trainer`` picks experiments A (``pair``,
the default) or B (``bt``), each with its own runs directory. Each run is a
``train.py`` subprocess, one at a time. Finished runs (with a ``metrics.json``)
are skipped, so the grid resumes after an interruption. Runs go seed by seed,
so a complete curve exists after each seed. ``--list`` prints the pending runs
and a time estimate without training. ``--experiment`` restricts the grid to
some experiments (one array task per experiment on a cluster). ``--analyze``
runs ``analyze.py`` at the end.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml
from conditions import in_grid

from bead.cli.display import (
    console,
    print_error,
    print_header,
    print_info,
    print_success,
)

# load, tokenizer and process start-up per run, on top of training and scoring
RUN_OVERHEAD_SECONDS = 20.0


def load_config(config_path: Path) -> dict[str, object]:
    """Load the YAML configuration file."""
    with open(config_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def grid_conditions(
    conditions_path: Path,
    grid: dict[str, object],
    experiments: list[str] | None = None,
) -> list[dict[str, object]]:
    """Select the grid's conditions, ordered by seed, budget, depth.

    Parameters
    ----------
    conditions_path
        ``items/conditions.jsonl``.
    grid
        The ``grid`` config section.
    experiments
        Experiments to keep; all when None.

    Returns
    -------
    list[dict[str, object]]
        Condition rows (without rating ids).
    """
    selected: list[dict[str, object]] = []
    with open(conditions_path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if in_grid(row, grid) and (
                experiments is None or row["experiment"] in experiments
            ):
                row.pop("rating_ids")
                selected.append(row)

    def order(row: dict[str, object]) -> tuple[int, float, int]:
        budget = row["budget"]
        size = float("inf") if budget == "all" else float(budget)  # type: ignore[arg-type]
        return (int(row["seed"]), size, int(row["depth"]))  # type: ignore[arg-type]

    return sorted(selected, key=order)


def run_dir(runs_dir: Path, condition_id: str, model: str) -> Path:
    """Output directory ``train.py`` uses for a run."""
    return runs_dir / f"{condition_id}__{model.split('/')[-1]}"


def seconds_per_run(runs_dir: Path) -> dict[tuple[str, str], float]:
    """Mean wall time of finished runs per (model, budget).

    Training time grows with the budget, so runs are averaged within a budget.

    Parameters
    ----------
    runs_dir
        The runs directory.

    Returns
    -------
    dict[tuple[str, str], float]
        Seconds per run, keyed by (short model name, budget).
    """
    times: dict[tuple[str, str], list[float]] = {}
    for path in runs_dir.glob("*/metrics.json"):
        metrics = json.loads(path.read_text())
        budget = str(metrics["condition_id"]).split("_")[1].removeprefix("n")
        key = (str(metrics["model"]).split("/")[-1], budget)
        seconds = metrics["train_seconds"] + metrics["score_seconds"]
        times.setdefault(key, []).append(seconds + RUN_OVERHEAD_SECONDS)
    return {key: sum(v) / len(v) for key, v in times.items()}


def estimate_seconds(
    runs: list[tuple[dict[str, object], str]],
    seconds: dict[tuple[str, str], float],
) -> float | None:
    """Total estimated time of ``runs``, or None if a (model, budget) is untimed."""
    total = 0.0
    for condition, model in runs:
        key = (model.split("/")[-1], str(condition["budget"]))
        if key not in seconds:
            return None
        total += seconds[key]
    return total


def main(args: argparse.Namespace) -> None:
    """List or run the pending grid runs.

    Parameters
    ----------
    args
        Parsed command-line arguments.
    """
    base_dir = args.config.resolve().parent
    script_dir = Path(__file__).parent
    config = load_config(args.config)
    paths: dict[str, str] = config["paths"]  # type: ignore[assignment]
    grid: dict[str, object] = config["grid"]  # type: ignore[assignment]
    models_config: dict[str, dict[str, object]] = config["models"]  # type: ignore[assignment]
    runs_dir = base_dir / paths["runs_dirs"][args.trainer]  # type: ignore[index]

    models: list[str] = args.model or list(grid["models"])  # type: ignore[arg-type]
    unknown = [m for m in models if m not in models_config]
    if unknown:
        print_error(f"Unknown models: {unknown}")
        sys.exit(1)
    conditions = grid_conditions(base_dir / paths["conditions"], grid, args.experiment)
    runs = [(c, m) for c in conditions for m in models]
    pending = [
        (c, m)
        for c, m in runs
        if not (run_dir(runs_dir, str(c["condition_id"]), m) / "metrics.json").exists()
    ]

    total = estimate_seconds(pending, seconds_per_run(runs_dir))
    print_header(f"Grid: {args.trainer}")
    print_info(
        f"{len(conditions)} conditions x {len(models)} models = {len(runs)} runs; "
        f"{len(runs) - len(pending)} done, {len(pending)} missing"
    )
    if total is None:
        print_info("No time estimate: some (model, budget) has no finished run yet")
    else:
        print_info(f"Estimated time, from finished runs: {total / 3600:.1f} h")
    if args.list:
        for c, m in pending:
            console.print(f"  {c['condition_id']}  {m}")
        return

    start = time.perf_counter()
    for index, (condition, model) in enumerate(pending, start=1):
        condition_id = str(condition["condition_id"])
        print_header(f"[{index}/{len(pending)}] {condition_id} | {model}")
        command = [
            sys.executable,
            str(script_dir / "train.py"),
            "--config",
            str(args.config),
            "--condition",
            condition_id,
            "--model",
            model,
            "--trainer",
            args.trainer,
        ]
        if subprocess.run(command, check=False).returncode != 0:
            print_error(f"{condition_id} | {model} failed; continuing")
        elapsed = time.perf_counter() - start
        console.print(f"  elapsed {elapsed / 3600:.2f} h")
    print_success(f"Grid finished in {(time.perf_counter() - start) / 3600:.2f} h")

    if args.analyze:
        subprocess.run(
            [
                sys.executable,
                str(script_dir / "analyze.py"),
                "--config",
                str(args.config),
            ],
            check=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the training grid")
    parser.add_argument(
        "--config", type=Path, required=True, help="an experiment's config"
    )
    parser.add_argument(
        "--model", action="append", default=None, help="override grid.models"
    )
    parser.add_argument(
        "--trainer", choices=["pair", "bt"], default="pair", help="experiments A or B"
    )
    parser.add_argument(
        "--experiment",
        action="append",
        default=None,
        help="experiment to run (repeatable; default: all)",
    )
    parser.add_argument("--list", action="store_true", help="show pending runs only")
    parser.add_argument(
        "--analyze", action="store_true", help="run analyze.py when done"
    )
    main(parser.parse_args())
