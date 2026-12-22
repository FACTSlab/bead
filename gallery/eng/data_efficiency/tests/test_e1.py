"""Tests for experiment E-1: folds, pair sampling, scoring items and the analysis."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exp_e.e1.analyze_cv import Grid, e4, spearman, verb_draws  # noqa: E402
from exp_e.e1.folds import dev_verbs, make_folds  # noqa: E402
from shared.pairs import pairs_per_rating, sample_pairs, to_items  # noqa: E402


def test_folds_cover_every_verb_once_in_equal_sizes() -> None:
    """Each verb gets one fold; fold sizes differ by at most one."""
    verbs = [f"v{i:03d}" for i in range(103)]
    fold_of = make_folds(verbs, 10, 0)
    assert set(fold_of) == set(verbs)
    sizes = Counter(fold_of.values())
    assert (
        set(sizes) == set(range(10)) and max(sizes.values()) - min(sizes.values()) <= 1
    )
    assert (
        make_folds(list(reversed(verbs)), 10, 0) == fold_of
    )  # input order is irrelevant


def test_dev_verbs_come_from_other_folds() -> None:
    """A fold's dev verbs are never its test verbs and are reproducible."""
    fold_of = make_folds([f"v{i}" for i in range(200)], 10, 0)
    dev = dev_verbs(fold_of, 3, 15, 0)
    assert len(dev) == len(set(dev)) == 15
    assert all(fold_of[v] != 3 for v in dev)
    assert dev == dev_verbs(fold_of, 3, 15, 0)


def ratings_fixture() -> list[dict[str, object]]:
    """Two raters with mixed responses and one who gives only ties."""
    rows = []
    for rater, responses in (
        ("a", [1, 2, 3, 4, 5, 6, 7]),
        ("b", [7, 7, 1, 1, 4]),
        ("c", [3, 3, 3]),
    ):
        for i, response in enumerate(responses):
            rows.append(
                {"participant": rater, "sentence_index": i, "response": float(response)}
            )
    return rows


@pytest.mark.parametrize("weighting", ["rating", "pair"])
def test_sampled_pairs_are_distinct_untied_within_rater(weighting: str) -> None:
    """Winners outrank losers for the same rater; no tie, no duplicate pair."""
    rows = ratings_fixture()
    response = {
        (str(r["participant"]), r["sentence_index"]): r["response"] for r in rows
    }
    pairs = sample_pairs(rows, 20, weighting, 0)
    assert len(pairs) == 20
    keys = {(rater, min(w, lo), max(w, lo)) for w, lo, rater in pairs}
    assert len(keys) == len(pairs)
    for winner, loser, rater in pairs:
        assert rater != "c"
        assert response[(rater, winner)] > response[(rater, loser)]


def test_sampling_stops_at_the_pool_size() -> None:
    """Asking for more pairs than exist returns every non-tied pair."""
    # rater a: 21 non-tied pairs; rater b: 8 (2x7s, 2x1s, 1x4: 25 - 9 = 16 / 2)
    pairs = sample_pairs(ratings_fixture(), 1000, "rating", 0)
    assert len(pairs) == 21 + 8


def test_per_rating_pairs_anchor_every_untied_rating() -> None:
    """Every rating of a rater with varied responses is in some pair; no ties."""
    rows = ratings_fixture()
    response = {
        (str(r["participant"]), r["sentence_index"]): r["response"] for r in rows
    }
    pairs = pairs_per_rating(rows, 0)
    keys = {(rater, min(w, lo), max(w, lo)) for w, lo, rater in pairs}
    assert len(keys) == len(pairs) <= 7 + 5  # at most one per anchor (a: 7, b: 5)
    used = {(rater, i) for w, lo, rater in pairs for i in (w, lo)}
    assert used == {(rater, i) for rater, i in response if rater != "c"}
    for winner, loser, rater in pairs:
        assert response[(rater, winner)] > response[(rater, loser)]
    assert pairs == pairs_per_rating(rows, 0)


def test_items_put_the_winner_under_the_gold_label() -> None:
    """The gold label names the option holding the winning sentence."""
    texts = [f"s{i}" for i in range(4)]
    pairs = [(0, 1, "a"), (2, 3, "a"), (3, 0, "b")] * 10
    items, labels, raters = to_items(pairs, texts, 0)
    assert raters == [p[2] for p in pairs]
    assert set(labels) == {"option_a", "option_b"}
    for item, label, (winner, _, _) in zip(items, labels, pairs, strict=True):
        assert item.rendered_elements[label] == texts[winner]


def grid_fixture() -> Grid:
    """4 verbs x 3 frames, verbs in folds 0, 0, 1, 1."""
    rows = []
    for v, fold in enumerate([0, 0, 1, 1]):
        for f in range(3):
            rows.append(
                {
                    "verb": f"v{v}",
                    "frame": f"f{f}",
                    "fold": fold,
                    "responsenorm": float(v + 10 * f),
                    "responsevar": 1.0,
                }
            )
    return Grid(rows)


def test_grid_arranges_verbs_by_frames() -> None:
    """Fields land at (verb, frame); folds are per verb."""
    grid = grid_fixture()
    assert grid.gold.shape == (4, 3)
    assert grid.gold[2, 1] == 12.0
    assert list(grid.fold) == [0, 0, 1, 1]


def test_e1_and_e4() -> None:
    """E1 ranks all cells; E4 ranks verbs within each frame."""
    grid = grid_fixture()
    assert spearman(grid.gold, grid.gold) == pytest.approx(1.0)
    flipped = grid.gold[::-1]  # verb order reversed within every frame
    assert e4(flipped, grid.gold) == pytest.approx(-1.0)
    assert spearman(flipped, grid.gold) > 0.5  # frame differences dominate E1


def test_verb_draws_resample_within_folds() -> None:
    """Replicate 0 is every verb once; others keep each fold's verb count."""
    grid = grid_fixture()
    draws = verb_draws(grid, 20, 0)
    assert sorted(draws[0]) == [0, 1, 2, 3]
    for draw in draws[1:]:
        assert Counter(grid.fold[draw]) == Counter({0: 2, 1: 2})
    assert len({tuple(d) for d in draws}) > 1
    assert np.all(np.isin(np.concatenate(draws), [0, 1, 2, 3]))
