"""Tests for grid.py condition selection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grid import estimate_seconds, grid_conditions  # noqa: E402


def test_grid_selects_depths_and_orders_by_seed(tmp_path: Path) -> None:
    """Only grid depths and seeds are kept; ``all`` sorts last within a seed."""
    rows = [
        {
            "condition_id": f"exp1_n{b}_r{d}_s{s}",
            "experiment": "exp1",
            "budget": b,
            "depth": d,
            "seed": s,
            "rating_ids": [],
        }
        for s in (1, 0)
        for b, d in [("all", 5), (300, 1), (150, 5), (150, 2), (150, 1)]
    ]
    path = tmp_path / "conditions.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    grid = {
        "depths": [1, 5],
        "seeds": [0, 1],
        "full_pool_seeds": [0],
        "budgets": {"exp1": [150, 300, "all"]},
    }
    ids = [c["condition_id"] for c in grid_conditions(path, grid)]
    assert ids == [
        "exp1_n150_r1_s0",
        "exp1_n150_r5_s0",
        "exp1_n300_r1_s0",
        "exp1_nall_r5_s0",
        "exp1_n150_r1_s1",
        "exp1_n150_r5_s1",
        "exp1_n300_r1_s1",
    ]


def test_estimate_needs_every_model_budget_timed() -> None:
    """Pending runs are summed per (model, budget); an untimed one gives None."""
    seconds = {("gpt2", "150"): 60.0, ("gpt2", "all"): 3600.0}
    runs = [({"budget": 150}, "openai-community/gpt2"), ({"budget": "all"}, "gpt2")]
    assert estimate_seconds(runs, seconds) == 3660.0
    assert estimate_seconds([({"budget": 600}, "gpt2")], seconds) is None


def test_grid_keeps_only_the_given_experiments(tmp_path: Path) -> None:
    """``--experiment`` restricts the grid to some experiments."""
    rows = [
        {
            "condition_id": f"{e}_n150_r1_s0",
            "experiment": e,
            "budget": 150,
            "depth": 1,
            "seed": 0,
            "rating_ids": [],
        }
        for e in ("d01", "d02")
    ]
    path = tmp_path / "conditions.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    grid = {"depths": [1], "seeds": [0], "budgets": {"d01": [150], "d02": [150]}}
    assert len(grid_conditions(path, grid)) == 2
    kept = grid_conditions(path, grid, ["d02"])
    assert [c["condition_id"] for c in kept] == ["d02_n150_r1_s0"]
