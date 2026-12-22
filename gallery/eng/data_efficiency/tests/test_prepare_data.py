"""Tests for prepare_data.py: frame table, verb split and group assignment."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.prepare_data import FRAME_INFO, assign_group, split_verbs  # noqa: E402


def test_frame_table_matches_megaacceptability() -> None:
    """The table holds all 50 frames with the planned class sizes."""
    assert len(FRAME_INFO) == 50
    classes = Counter(info.frame_class for info in FRAME_INFO.values())
    assert classes == {
        "simple": 2,
        "pp": 7,
        "clausal_2arg": 15,
        "clausal_3arg": 6,
        "control": 4,
        "passive": 15,
        "parenthetical": 1,
    }
    assert max(info.n_args for info in FRAME_INFO.values()) == 3


def test_split_verbs_ratio_and_stratification() -> None:
    """Every block of ten verbs is divided 7/1/2, so splits span the range."""
    scores = {f"v{i:03d}": float(i) for i in range(1000)}
    split = split_verbs(scores, {"train": 7, "dev": 1, "test": 2}, seed=0)
    assert Counter(split.values()) == {"train": 700, "dev": 100, "test": 200}
    for start in range(0, 1000, 10):
        block = [split[f"v{i:03d}"] for i in range(start, start + 10)]
        assert Counter(block) == {"train": 7, "dev": 1, "test": 2}


def test_split_verbs_is_deterministic_and_handles_partial_block() -> None:
    """The same seed gives the same split; a partial block rounds toward train."""
    scores = {f"v{i}": float(i) for i in range(25)}
    ratio = {"train": 7, "dev": 1, "test": 2}
    assert split_verbs(scores, ratio, seed=1) == split_verbs(scores, ratio, seed=1)
    counts = Counter(split_verbs(scores, ratio, seed=1).values())
    assert counts == {"train": 18, "dev": 2, "test": 5}


def test_assign_group() -> None:
    """Verb split x frame role gives the five groups."""
    assert assign_group("train", train_frame=True) == "train_pool"
    assert assign_group("train", train_frame=False) == "unused"
    assert assign_group("dev", train_frame=True) == "dev"
    assert assign_group("dev", train_frame=False) == "unused"
    assert assign_group("test", train_frame=True) == "test_simple"
    assert assign_group("test", train_frame=False) == "test_pp"


def test_assign_group_excludes_frames_outside_both_lists() -> None:
    """A frame that is neither trained nor a transfer frame is excluded."""
    for split in ("train", "dev", "test"):
        assert assign_group(split, train_frame=False, test_frame=False) == "excluded"
    assert assign_group("test", train_frame=True, test_frame=False) == "test_simple"


def test_assign_group_custom_test_names() -> None:
    """An experiment can rename its two test groups."""
    names = {"seen_group": "test_seen", "test_group": "test_near"}
    assert assign_group("test", train_frame=True, **names) == "test_seen"
    assert assign_group("test", train_frame=False, **names) == "test_near"
    assert assign_group("train", train_frame=True, **names) == "train_pool"
