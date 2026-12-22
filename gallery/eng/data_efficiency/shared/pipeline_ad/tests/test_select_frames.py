"""Tests for select_frames.py's quantile order."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "exp_d"))

import pytest  # noqa: E402
from select_frames import frame_scores, quantile_order, van_der_corput  # noqa: E402


def test_van_der_corput_starts_at_the_median() -> None:
    """The sequence halves the remaining gaps: 0.5, 0.25, 0.75, 0.125, ..."""
    assert [van_der_corput(k) for k in range(1, 6)] == [0.5, 0.25, 0.75, 0.125, 0.625]


def test_quantile_order_covers_every_frame_once() -> None:
    """All 50 ranks appear exactly once."""
    ranked = [f"f{i:02d}" for i in range(50)]
    order = quantile_order(ranked)
    assert sorted(order) == ranked


def test_quantile_order_prefixes_are_spread() -> None:
    """The first frames sit at the median, then the quartiles."""
    ranked = [f"f{i:02d}" for i in range(50)]
    order = quantile_order(ranked)
    assert order[:4] == ["f25", "f12", "f37", "f06"]
    # any prefix of 8 has a frame in each quarter of the ranks
    quarters = {int(f[1:]) * 4 // 50 for f in order[:8]}
    assert quarters == {0, 1, 2, 3}


def test_quantile_order_keeps_frames_already_run_first() -> None:
    """Frames already run lead; the rest follow the quantile order without them."""
    ranked = [f"f{i:02d}" for i in range(50)]
    order = quantile_order(ranked, ["f03", "f25"])
    assert order[:4] == ["f03", "f25", "f12", "f37"]
    assert sorted(order) == ranked


def test_frame_scores_put_acceptable_low_variability_frames_first() -> None:
    """Acceptable, low-variability frames score low; the scores are centered."""
    norm = {"good": 1.5, "mid": 0.0, "bad": -1.5, "odd": 0.2}
    var = {"good": -1.3, "mid": -1.1, "bad": -0.9, "odd": -1.25}
    score = frame_scores(norm, var)
    assert min(score, key=score.__getitem__) == "good"
    assert max(score, key=score.__getitem__) == "bad"
    assert sum(score.values()) == pytest.approx(0.0)
