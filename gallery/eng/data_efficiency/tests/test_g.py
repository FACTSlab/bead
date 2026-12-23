"""Tests for experiment G: sparse frames, left-out kinds and the comparison."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exp_g.analyze_g import compare, unrated_measures  # noqa: E402
from exp_g.design_g import (  # noqa: E402
    draw_g1,
    draw_g2,
    sparse_frames,
    training_cells,
)

VERBS = [f"v{i:03d}" for i in range(75)]


def test_sparse_frames_are_balanced_and_varied() -> None:
    """Every frame gets equally many verbs, in varied combinations."""
    chosen = sparse_frames(VERBS, [list(range(50))], 6, Random(0))
    assert all(len(set(frames)) == 6 for frames in chosen.values())
    assert set(Counter(f for x in chosen.values() for f in x).values()) == {9}
    assert len({tuple(x) for x in chosen.values()}) == len(VERBS)


def test_family_arm_takes_one_frame_per_family() -> None:
    """Each verb gets every family once; a family's frames are used evenly."""
    families = [0, 0, 0, 1, 1, 2]
    runs = draw_g1(VERBS, families, 3, 2, 0)
    assert [r["arm"] for r in runs] == ["sparse_random", "sparse_family"] * 2
    frames_of = runs[1]["frames_of"]
    assert all([families[j] for j in x] == [0, 1, 2] for x in frames_of.values())
    counts = Counter(j for x in frames_of.values() for j in x)
    assert [counts[j] for j in range(3)] == [25, 25, 25]
    assert len(training_cells(runs[1], list("abcdef"))) == 3 * len(VERBS)


def test_kind_out_drops_the_kind_and_random_out_as_many() -> None:
    """Both arms train the same number of verbs; only one lacks the kind."""
    kind = set(VERBS[:20]) | {"a test verb"}
    kind_out, random_out = draw_g2(VERBS, {"k": kind}, 1, 0)
    assert set(kind_out["train_verbs"]) == set(VERBS[20:])
    assert len(random_out["train_verbs"]) == len(kind_out["train_verbs"])
    assert set(random_out["train_verbs"]) & kind


def test_compare_finds_a_better_arm_and_no_difference() -> None:
    """Less noise gives a clear difference; equal noise gives none."""
    rng = np.random.default_rng(0)
    gold = rng.normal(size=(40, 10))

    def arm(noise: float) -> np.ndarray:
        return gold + noise * rng.normal(size=(6, 40, 10))

    settings = {"n_bootstrap": 100, "n_permutations": 500, "seed": 0}
    for row in compare(arm(0.5), arm(2.0), gold, settings):
        assert row["ci_low"] > 0
        assert row["p_permutation"] < 0.02
    for row in compare(arm(1.0), arm(1.0), gold, settings):
        assert row["ci_low"] < 0 < row["ci_high"]


def test_unrated_measures_ignore_the_rated_cells() -> None:
    """Wrong scores on rated cells and on other verbs do not count."""
    gold = np.random.default_rng(0).normal(size=(20, 10))
    rated = np.zeros(gold.shape, dtype=bool)
    for i in range(20):
        rated[i, [i % 10, (i + 3) % 10]] = True
    verbs = np.arange(15)
    scores = np.where(rated, -100 * gold, gold)
    scores[15:] = 0
    by_frame, by_verb = unrated_measures([scores, -gold], gold, rated, verbs)
    assert np.allclose(by_frame, [1, -1])
    assert np.allclose(by_verb[:, :15], [[1], [-1]])
    assert np.isnan(by_verb[:, 15:]).all()
