"""Tests for conditions.py: condition planning, nested sampling and pairing."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from conditions import (  # noqa: E402
    ConditionSpec,
    Pairing,
    StoredRating,
    build_pairs,
    pair_stats,
    plan_conditions,
    sample_condition,
    shared_training,
)

FRAMES = ["NP Ved", "NP Ved NP", "NP Ved NP to NP"]
PAIRING = Pairing(scope="all", drop_ties=True, max_per_annotator=None)


def _pool(
    n_verbs: int = 20, n_raters: int = 5
) -> dict[tuple[str, str], list[StoredRating]]:
    """Build a synthetic pool; rater p{k} rates every sentence, with varied scores."""
    pool: dict[tuple[str, str], list[StoredRating]] = {}
    rating_id = 0
    for v in range(n_verbs):
        for f, frame in enumerate(FRAMES):
            cell: list[StoredRating] = []
            for k in range(n_raters):
                cell.append(
                    StoredRating(
                        rating_id=rating_id,
                        participant=f"p{k}",
                        verb=f"v{v:02d}",
                        frame=frame,
                        sentence=f"v{v:02d} {frame}",
                        response=float(1 + (v + f + k) % 7),
                    )
                )
                rating_id += 1
            pool[(f"v{v:02d}", frame)] = cell
    return pool


def test_plan_conditions_skips_infeasible_cells() -> None:
    """Budgets that need more verbs than the pool, or fewer than one, are skipped."""
    specs = plan_conditions(
        "exp1", [150, 4200, "all"], [1, 5], [0], n_verbs=700, n_frames=3
    )
    ids = [spec.condition_id for spec in specs]
    assert ids == [
        "exp1_n150_r1_s0",
        "exp1_n150_r5_s0",
        "exp1_n4200_r5_s0",
        "exp1_nall_r5_s0",
    ]


def test_sample_condition_sizes() -> None:
    """V = N // (F * R) verbs, each with all frames and R ratings per sentence."""
    pool = _pool()
    verbs, ratings = sample_condition(ConditionSpec("exp1", 30, 2, 0), pool, FRAMES)
    assert len(verbs) == 5
    assert len(ratings) == 30
    assert {(r.verb, r.frame) for r in ratings} == {
        (v, f) for v in verbs for f in FRAMES
    }


def test_conditions_are_nested_within_a_seed() -> None:
    """Fewer verbs or lower depth selects a subset of the larger condition."""
    pool = _pool()
    _, big = sample_condition(ConditionSpec("exp1", 150, 5, 3), pool, FRAMES)
    for budget, depth in [(30, 1), (60, 2), (45, 3), (75, 5)]:
        _, small = sample_condition(
            ConditionSpec("exp1", budget, depth, 3), pool, FRAMES
        )
        assert {r.rating_id for r in small} <= {r.rating_id for r in big}


def test_all_budget_takes_whole_pool() -> None:
    """The ``all`` budget selects every rating at full depth."""
    pool = _pool(n_verbs=4)
    _, ratings = sample_condition(ConditionSpec("exp1", None, 5, 0), pool, FRAMES)
    assert len(ratings) == 4 * 3 * 5


def test_pairs_are_within_rater_and_stats_add_up() -> None:
    """Every pair comes from one rater; the type counts sum to the pair count."""
    pool = _pool(n_verbs=4)
    _, ratings = sample_condition(ConditionSpec("exp1", None, 5, 0), pool, FRAMES)
    items = build_pairs(ratings, PAIRING, seed=0)
    by_sentence = {(r.participant, r.sentence) for r in ratings}
    for item in items:
        participant = str(item.item_metadata["participant_id"])
        assert (participant, item.rendered_elements["option_a"]) in by_sentence
        assert (participant, item.rendered_elements["option_b"]) in by_sentence
    stats = pair_stats(items)
    assert stats["same_verb"] + stats["same_frame"] + stats["cross"] == len(items)
    assert stats["sentence_pairs"] <= len(items)


def test_shared_training_groups_experiments_by_training_frames() -> None:
    """Experiments with the same training frames share their runs."""
    experiments = {
        "exp1": {"train_frames": ["NP Ved", "NP Ved NP"]},
        "exp2": {"train_frames": ["NP Ved NP", "NP Ved"]},
        "d01": {"train_frames": ["NP Ved"]},
    }
    assert shared_training(experiments, "exp2") == {"exp1", "exp2"}
    assert shared_training(experiments, "d01") == {"d01"}
