"""Tests for experiment F: frame and verb families, run draws and measures."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exp_e.e1.analyze_cv import spearman  # noqa: E402
from exp_f.analyze_f1 import contrasts, frame_e1  # noqa: E402
from exp_f.analyze_f2 import pooled_e1, row_e1  # noqa: E402
from exp_f.design_f import (  # noqa: E402
    draw_f1a,
    frame_families,
    frame_loadings,
    read_f1b_families,
)
from exp_f.design_f2 import draw_f2a, draw_f2b, verb_scores  # noqa: E402
from shared.pairs import all_pairs  # noqa: E402


def _toy_gold(seed: int = 0) -> np.ndarray:
    """60 verbs x 9 frames in three blocks of three correlated frames."""
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(60, 3))
    return np.repeat(factors, 3, axis=1) + 0.1 * rng.normal(size=(60, 9))


def test_loadings_shape_and_variance_shares() -> None:
    """One row per frame, n_components columns; shares sum to 1."""
    loadings, share = frame_loadings(_toy_gold(), 2)
    assert loadings.shape == (9, 2)
    assert np.isclose(share.sum(), 1.0)
    assert np.all(np.diff(share) <= 1e-12)


def test_families_recover_blocks_and_are_numbered_by_size() -> None:
    """Correlated frames share a family; numbering is deterministic."""
    loadings, _ = frame_loadings(_toy_gold(), 3)
    families = frame_families(loadings, 3, 10, 0)
    assert families == frame_families(loadings, 3, 10, 0)
    blocks = [families[i : i + 3] for i in (0, 3, 6)]
    assert all(len(set(b)) == 1 for b in blocks)
    assert sorted(b[0] for b in blocks) == [0, 1, 2]
    assert families[0] == 0  # equal sizes: ordered by first frame


def test_family_numbering_puts_largest_first() -> None:
    """A family with more frames gets a lower number."""
    rng = np.random.default_rng(1)
    loadings = np.concatenate(
        [rng.normal(0, 0.01, (2, 2)), rng.normal(5, 0.01, (4, 2))]
    )
    assert frame_families(loadings, 2, 10, 0) == [1, 1, 0, 0, 0, 0]


def test_draws_cover_families_and_match_sizes() -> None:
    """Family arm: one frame per family; random arm: as many frames."""
    frames = [f"f{i}" for i in range(12)]
    families = [i % 4 for i in range(12)]
    family_of = dict(zip(frames, families, strict=True))
    runs = draw_f1a(frames, families, 5, 0)
    assert [r["arm"] for r in runs] == ["family", "random"] * 5
    assert len({r["id"] for r in runs}) == 10
    for run in runs:
        chosen = run["train_frames"]
        assert isinstance(chosen, list)
        assert len(chosen) == len(set(chosen)) == 4
        assert chosen == sorted(chosen)
        if run["arm"] == "family":
            assert Counter(family_of[f] for f in chosen) == dict.fromkeys(range(4), 1)
    assert runs == draw_f1a(frames, families, 5, 0)
    assert runs != draw_f1a(frames, families, 5, 1)


FAMILY_FILE = Path(__file__).resolve().parent.parent / "exp_f" / "f1b_families.yaml"


def test_f1b_family_file_lists_every_frame_once() -> None:
    """The hand-written F-1b families partition MegaAcceptability's 50 frames."""
    listed = yaml.safe_load(FAMILY_FILE.read_text())["families"]
    frames = [f for family in listed for f in family["frames"]]
    assert len(frames) == len(set(frames)) == 50
    families, names = read_f1b_families(FAMILY_FILE, sorted(frames))
    assert len(names) == 5
    assert Counter(families) == {0: 28, 1: 5, 2: 4, 3: 12, 4: 1}


def test_f1b_family_file_errors(tmp_path: Path) -> None:
    """Missing, repeated or unknown frames are rejected."""
    path = tmp_path / "families.yaml"
    path.write_text("families:\n  - name: a\n    frames: [x, y]\n")
    assert read_f1b_families(path, ["x", "y"]) == ([0, 0], ["a"])
    with pytest.raises(ValueError, match="without a family"):
        read_f1b_families(path, ["x", "y", "z"])
    with pytest.raises(ValueError, match="unknown"):
        read_f1b_families(path, ["x"])
    path.write_text(
        "families:\n  - name: a\n    frames: [x]\n  - name: b\n    frames: [x]\n"
    )
    with pytest.raises(ValueError, match="two families"):
        read_f1b_families(path, ["x"])


def test_draw_prefix_names_the_runs() -> None:
    """F-1b runs get their own ids; the draws do not depend on the prefix."""
    frames = [f"f{i}" for i in range(6)]
    families = [0, 0, 0, 1, 1, 2]
    a = draw_f1a(frames, families, 2, 0)
    b = draw_f1a(frames, families, 2, 0, "f1b")
    assert [r["id"] for r in b][:2] == ["f1b_family_d00", "f1b_random_d00"]
    assert [r["train_frames"] for r in a] == [r["train_frames"] for r in b]


def test_all_pairs_lists_every_non_tied_within_rater_pair_once() -> None:
    """Ties and cross-rater pairs are excluded; the winner is the higher rating."""
    ratings = [
        {"participant": "p", "sentence_index": 0, "response": 1.0},
        {"participant": "p", "sentence_index": 1, "response": 3.0},
        {"participant": "p", "sentence_index": 2, "response": 3.0},
        {"participant": "q", "sentence_index": 3, "response": 5.0},
        {"participant": "q", "sentence_index": 0, "response": 2.0},
    ]
    pairs = all_pairs(ratings, 0)
    assert sorted(pairs) == [(1, 0, "p"), (2, 0, "p"), (3, 0, "q")]
    assert sorted(all_pairs(ratings, 1)) == sorted(pairs)


def test_frame_e1_matches_spearman_per_run_and_frame() -> None:
    """The vectorized E1 equals the per-column Spearman, ties included."""
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(3, 30, 4))
    gold = np.round(rng.normal(size=(30, 4)), 1)  # ties
    e1 = frame_e1(scores, gold)
    for r in range(3):
        for j in range(4):
            assert np.isclose(e1[r, j], spearman(scores[r, :, j], gold[:, j]))


def test_contrasts_on_a_toy_design() -> None:
    """Family − random is paired by frame; represented-vs-not uses random runs."""
    families = np.array([0, 0, 1, 1])
    e1 = np.array(
        [
            [np.nan, 0.8, np.nan, 0.6],  # family run: trained frames 0, 2
            [np.nan, np.nan, 0.2, 0.4],  # random run: trained 0, 1 (family 0 only)
        ]
    )
    test = ~np.array([[1, 0, 1, 0], [1, 1, 0, 0]], dtype=bool)
    represented = np.array([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=bool)
    out = contrasts(
        e1,
        test,
        represented,
        {"family": np.array([0]), "random": np.array([1])},
        families,
    )
    assert np.isclose(out["mean_family"], 0.7)
    assert np.isclose(out["mean_random"], 0.3)
    assert np.isclose(out["mean_diff_paired_by_frame"], 0.2)  # only frame 3
    assert np.isnan(out["random_represented_minus_not"])  # no frame has both
    assert np.allclose(out["frame_random_unrepresented"][2:], [0.2, 0.4])


def test_f2b_family_arm_takes_one_unused_verb_per_group() -> None:
    """Any membership: every group gets a distinct member; arms match in size."""
    groups = {"a": ["1", "2"], "b": ["2"], "c": ["3"], "d": ["3", "4"], "e": ["4"]}
    runs = draw_f2b(sorted(groups), groups, 4, 0)
    assert [r["arm"] for r in runs] == ["family", "random"] * 4
    for run in runs:
        verbs = run["train_verbs"]
        assert isinstance(verbs, list)
        assert len(verbs) == len(set(verbs)) == 4
        if run["arm"] == "family":
            assert {g for v in verbs for g in groups[v]} == {"1", "2", "3", "4"}
            assert run["n_topped_up"] == 0
    assert runs == draw_f2b(sorted(groups), groups, 4, 0)


def test_f2b_tops_up_when_a_group_has_no_unused_member() -> None:
    """Two singleton groups share their only verb: the second is topped up."""
    groups = {"a": ["1", "2"], "b": ["3"], "c": ["3"]}
    family = draw_f2b(sorted(groups), groups, 1, 0)[0]
    assert family["n_topped_up"] == 1
    assert len(family["train_verbs"]) == 3  # type: ignore[arg-type]


def test_f2a_one_verb_per_family_and_verb_pca_shapes() -> None:
    """One verb per PCA family; the scores project like the training rows."""
    pool = [f"v{i}" for i in range(12)]
    runs = draw_f2a(pool, [i % 3 for i in range(12)], 2, 0)
    family = {v: int(v[1:]) % 3 for v in pool}
    for run in runs:
        verbs = run["train_verbs"]
        assert isinstance(verbs, list) and len(verbs) == 3
        if run["arm"] == "family":
            assert sorted(family[v] for v in verbs) == [0, 1, 2]
    gold = _toy_gold()
    scores, means, components, share = verb_scores(gold, 2)
    assert scores.shape == (60, 2) and components.shape == (2, 9)
    assert np.allclose((gold - means) @ components.T, scores)
    assert np.isclose(share.sum(), 1.0)


def test_f2_row_and_pooled_e1_match_spearman() -> None:
    """Per-verb E1 is the Spearman over frames; pooled E1 over all cells."""
    rng = np.random.default_rng(2)
    scores = rng.normal(size=(2, 5, 7))
    gold = np.round(rng.normal(size=(5, 7)), 1)
    per_verb = row_e1(scores, gold)
    pooled = pooled_e1(scores, gold)
    for r in range(2):
        assert np.isclose(pooled[r], spearman(scores[r], gold))
        for i in range(5):
            assert np.isclose(per_verb[r, i], spearman(scores[r, i], gold[i]))
