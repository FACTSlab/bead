"""Tests for analyze.py: rank correlations, ceilings, replicates, seed means."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analyze import (  # noqa: E402
    Aggregator,
    Source,
    TestSet,
    drop_untrainable,
    noise_ceiling,
    rank_corr,
    replicate,
    split_halves,
    unpaired_seeds,
)


def _test_set(ratings: list[list[float]]) -> TestSet:
    """Four verbs x two frames; ``ratings`` per cell in (verb, frame) order."""
    cells = tuple((f"v{v}", f) for v in range(4) for f in ("F1", "F2"))
    gold = np.array([float(np.mean(r)) for r in ratings])
    return TestSet(
        experiment="exp",
        group="test_simple",
        cells=cells,
        gold=gold,
        frame=np.array([0 if c[1] == "F1" else 1 for c in cells]),
        verb_cells=tuple(np.array([2 * v, 2 * v + 1]) for v in range(4)),
        halves=split_halves(ratings, 5, 0),
    )


def test_rank_corr_matches_scipy() -> None:
    """Row-wise Spearman equals scipy's, against one target or one per row."""
    rng = np.random.default_rng(0)
    x = rng.integers(0, 5, size=(3, 20)).astype(float)
    y = rng.normal(size=20)
    assert np.allclose(rank_corr(x, y), [spearmanr(r, y).statistic for r in x])
    z = rng.normal(size=(3, 20))
    assert np.allclose(
        rank_corr(x, z), [spearmanr(a, b).statistic for a, b in zip(x, z, strict=True)]
    )
    assert math.isnan(rank_corr(np.ones((1, 5)), y[:5])[0])


def test_noise_ceiling_formula() -> None:
    """Spearman-Brown doubles a split-half r; the ceiling is its square root."""
    assert math.isclose(noise_ceiling(0.5), math.sqrt(2 / 3))
    assert noise_ceiling(-0.2) == 0.0


def test_split_halves_skip_single_ratings() -> None:
    """Halves are deterministic; a cell with one rating has none."""
    ratings = [[1.0, 2.0, 3.0, 4.0], [5.0]]
    a, b = split_halves(ratings, 3, 7), split_halves(ratings, 3, 7)
    assert np.array_equal(a, b, equal_nan=True)
    assert np.isnan(a[:, :, 1]).all()
    assert np.allclose(a[:, 0, 0] * 2 + a[:, 1, 0] * 2, 10.0)  # halves of 2 + 2


def test_replicate_zero_matches_scipy() -> None:
    """With every verb once, E1 and E4 equal plain Spearman correlations."""
    rng = np.random.default_rng(1)
    ratings = [list(rng.integers(1, 8, size=4).astype(float)) for _ in range(8)]
    ts = _test_set(ratings)
    scores = np.stack([ts.gold, rng.normal(size=8)])
    got = replicate(ts, scores, np.arange(4))
    for i, row in enumerate(scores):
        assert math.isclose(got["e1"][i], spearmanr(row, ts.gold).statistic)
        per_frame = [
            spearmanr(row[ts.frame == f], ts.gold[ts.frame == f]).statistic
            for f in (0, 1)
        ]
        assert math.isclose(got["e4"][i], float(np.mean(per_frame)))


def test_ceiling_is_one_when_halves_agree() -> None:
    """Raters who all agree give a noise ceiling of 1."""
    ratings = [[float(i)] * 4 for i in range(8)]
    got = replicate(_test_set(ratings), np.arange(8.0)[None], np.arange(4))
    assert math.isclose(float(got["ceiling_e1"]), 1.0)
    assert math.isclose(float(got["ceiling_e4"]), 1.0)


def test_aggregator_pairs_cells_on_seeds() -> None:
    """Replicate 0 is the plain seed mean; resamples reuse one seed draw."""
    sources = [
        Source("A", "trained", "m", d, 600, s, "exp1") for d in (1, 5) for s in range(3)
    ]
    values = np.array([[float(s + d)] * 4 for d in (1, 5) for s in range(3)])
    agg = Aggregator(sources, 4, np.random.default_rng(0))
    shallow, deep = (
        agg.cell(values, ("A", "m", 1, 600, "exp1")),
        agg.cell(values, ("A", "m", 5, 600, "exp1")),
    )
    assert shallow[0] == 2.0
    assert np.allclose(deep - shallow, 4.0)  # same seeds drawn for both cells


def test_aggregator_keeps_experiments_apart() -> None:
    """Runs of two experiments at the same budget and depth are two cells."""
    sources = [
        Source("A", "trained", "m", 1, 600, s, e)
        for e in ("d01", "d02")
        for s in range(2)
    ]
    values = np.array([[v] * 3 for v in (1.0, 3.0, 10.0, 30.0)])
    agg = Aggregator(sources, 3, np.random.default_rng(0))
    assert agg.cell(values, ("A", "m", 1, 600, "d01"))[0] == 2.0
    assert agg.cell(values, ("A", "m", 1, 600, "d02"))[0] == 20.0


def test_unpaired_seeds_flags_a_missing_run() -> None:
    """A seed present in one arm only is reported; matched arms are not."""
    sources = [
        Source("A", "trained", "m", d, 600, s, "exp1") for d in (1, 5) for s in range(3)
    ]
    sources += [Source("A", "trained", "m", 1, 1000, s, "exp1") for s in range(3)]
    sources += [Source("A", "trained", "m", 5, 1000, s, "exp1") for s in range(2)]
    sources.append(Source("A", "zero_shot", "m", 0, 0, -1))
    assert unpaired_seeds(sources) == [
        "A exp1 m 1000: R1 seeds [0, 1, 2], R5 seeds [0, 1]"
    ]


def test_unpaired_seeds_compares_within_an_experiment() -> None:
    """R1 of one experiment is not paired with R5 of another."""
    sources = [Source("A", "trained", "m", 1, 600, s, "d01") for s in range(3)]
    sources += [Source("A", "trained", "m", 5, 600, s, "d02") for s in range(2)]
    assert unpaired_seeds(sources) == []


def test_unpaired_seeds_flags_families_on_different_seeds() -> None:
    """Family B must have the seeds family A has in the same cell."""
    sources = [Source("A", "trained", "m", 1, 600, s, "exp1") for s in range(3)]
    sources += [Source("B", "trained", "m", 1, 600, s, "exp1") for s in range(2)]
    assert unpaired_seeds(sources) == [
        "exp1 m R1 600: B seeds [0, 1], A seeds [0, 1, 2]"
    ]


def test_drop_untrainable_keeps_the_shared_seeds() -> None:
    """The untrainable seed goes from both depths of its cell only."""
    sources = [
        Source("B", "trained", "m", d, b, s, "d01")
        for d in (1, 5)
        for b in (150, 300)
        for s in range(3)
        if (d, b, s) != (5, 150, 1)
    ]
    sources.append(Source("B", "zero_shot", "m", 0, 0, -1))
    maps = [{} for _ in sources]
    conditions = {"x": {"experiment": "d01", "budget": 150, "seed": 1}}
    kept, kept_maps, n = drop_untrainable(sources, maps, ["x"], conditions)
    assert n == 1 and len(kept) == len(kept_maps) == len(sources) - 1
    assert unpaired_seeds(kept) == []
    assert Source("B", "trained", "m", 1, 300, 1, "d01") in kept
