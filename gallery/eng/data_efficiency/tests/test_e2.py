"""Tests for experiment E-2: the verb split, the rating cap and run discovery."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exp_e.e2.analyze_e2 import RUN_NAME, rank_matrix_corr  # noqa: E402
from exp_e.e2.split_e2 import CONTROL, split_verbs, training_counts  # noqa: E402
from shared.pairs import cap_ratings  # noqa: E402


def test_split_is_disjoint_complete_and_reproducible() -> None:
    """Test, dev and training verbs partition the verbs in the requested sizes."""
    verbs = [f"v{i:03d}" for i in range(120)]
    split = split_verbs(verbs, 20, 5, 0)
    assert (len(split["test"]), len(split["dev"]), len(split["train"])) == (20, 5, 95)
    assert set(split["test"]) | set(split["dev"]) | set(split["train"]) == set(verbs)
    assert not set(split["test"]) & set(split["dev"])
    assert split_verbs(list(reversed(verbs)), 20, 5, 0) == split


def test_training_counts_drop_the_held_out_frame() -> None:
    """A frame model loses its frame's training ratings; the control keeps all."""
    ratings = [
        {"verb": verb, "frame": frame}
        for verb in ("a", "b", "c")
        for frame, n in (("F1", 2), ("F2", 3))
        for _ in range(n)
    ]
    counts = training_counts(ratings, {"a", "b"}, ["F1", "F2"])
    assert counts == {"F1": 6, "F2": 4, CONTROL: 10}


def frame_ratings(sizes: dict[str, int]) -> list[dict[str, object]]:
    """Rating rows with the given count per frame."""
    return [
        {"frame": frame, "rating_id": f"{frame}{i}"}
        for frame, n in sizes.items()
        for i in range(n)
    ]


def test_cap_drops_equally_over_frames() -> None:
    """A surplus of 2 x frames + 3 drops 2 per frame plus 1 in 3 frames."""
    sizes = {f"F{k}": 40 + k % 3 for k in range(10)}
    ratings = frame_ratings(sizes)
    cap = len(ratings) - 23
    kept = cap_ratings(ratings, cap, seed=1)
    assert len(kept) == cap
    dropped = Counter(sizes) - Counter(str(r["frame"]) for r in kept)
    assert sorted(dropped.values()) == [2] * 7 + [3] * 3
    assert kept == cap_ratings(ratings, cap, seed=1)
    assert kept != cap_ratings(ratings, cap, seed=2)
    order = [r["rating_id"] for r in ratings]
    assert [r["rating_id"] for r in kept] == [
        i for i in order if i in {r["rating_id"] for r in kept}
    ]  # input order kept


def test_cap_keeps_everything_at_the_cap_and_rejects_too_few() -> None:
    """No surplus drops nothing; a cap above the count is an error."""
    ratings = frame_ratings({"F1": 5, "F2": 5})
    assert cap_ratings(ratings, 10, seed=0) == ratings
    with pytest.raises(ValueError):
        cap_ratings(ratings, 11, seed=0)


def test_run_names_parse() -> None:
    """Frame, control and smoke run directories map to (frame index, rep)."""
    assert RUN_NAME.match("frame07_rep2").groups() == ("07", "2")  # type: ignore[union-attr]
    assert RUN_NAME.match("control_rep0").groups() == (None, "0")  # type: ignore[union-attr]
    assert RUN_NAME.match("frame00_rep0_p2000") is not None
    assert RUN_NAME.match("analysis") is None


def test_rank_matrix_corr_is_spearman() -> None:
    """Row-wise rank correlation: monotone transforms agree perfectly."""
    x = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 4.0, 9.0, 16.0], [4.0, 3.0, 2.0, 1.0]])
    corr = rank_matrix_corr(x)
    assert corr[0, 1] == pytest.approx(1.0)
    assert corr[0, 2] == pytest.approx(-1.0)
