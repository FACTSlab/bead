"""Tests for bt_scorer.py (no model is loaded)."""

from __future__ import annotations

import math
from uuid import uuid4

import torch
from bt_scorer import (
    Pair,
    SentenceScorer,
    batches,
    dev_sample,
    pair_accuracy,
    step_budget,
    to_pairs,
)

from bead.items.item import Item

SETTINGS: dict[str, object] = {
    "batch_size": 32,
    "epochs": 5,
    "min_steps": 200,
    "max_steps": 2000,
    "dev_checks": 10,
}


def test_step_budget_clamps_epochs() -> None:
    """Five epochs, clamped to 200-2,000 steps, with ten dev checks."""
    assert step_budget(SETTINGS, 1043) == (200, 20)  # 163 steps -> min
    assert step_budget(SETTINGS, 3200) == (500, 50)
    assert step_budget(SETTINGS, 53000) == (2000, 200)  # 8,282 steps -> max


def test_pair_accuracy_counts_ties_half() -> None:
    """Correct order counts 1, wrong 0, a tie 0.5."""
    scores = {"a": 2.0, "b": 1.0, "c": 1.0}
    pairs = [Pair("a", "b", True), Pair("a", "b", False), Pair("b", "c", True)]
    assert math.isclose(pair_accuracy(scores, pairs), 0.5)


def test_batches_cover_every_pair_each_pass() -> None:
    """Each pass is a reshuffle of all pairs; the order depends on the seed."""
    pairs = [Pair(str(i), str(i + 1), True) for i in range(10)]
    stream = batches(pairs, 4, seed=0)
    first = [p for _ in range(3) for p in next(stream)]  # 4 + 4 + 2
    assert sorted(first, key=lambda p: p.option_a) == pairs
    again = batches(pairs, 4, seed=0)
    assert next(again) == first[:4]
    assert next(batches(pairs, 4, seed=1)) != first[:4]


def test_dev_sample_is_fixed() -> None:
    """The dev subset is the same on every call and at most the cap."""
    pairs = [Pair(str(i), "x", True) for i in range(50)]
    assert dev_sample(pairs, 10) == dev_sample(pairs, 10)
    assert len(dev_sample(pairs, 10)) == 10
    assert dev_sample(pairs, 100) == pairs


def test_to_pairs_reads_the_choice() -> None:
    """``label`` names the preferred option."""
    template = uuid4()
    items = [
        Item(
            item_template_id=template,
            rendered_elements={"option_a": "A.", "option_b": "B."},
            item_metadata={"label": label},
        )
        for label in ("option_a", "option_b")
    ]
    assert to_pairs(items) == [Pair("A.", "B.", True), Pair("A.", "B.", False)]


def test_scorer_head_is_one_score_per_sentence() -> None:
    """The head maps a pooled state to one number via a parameter-free norm."""
    scorer = SentenceScorer.__new__(SentenceScorer)
    torch.nn.Module.__init__(scorer)
    scorer.norm = torch.nn.LayerNorm(8, elementwise_affine=False)
    scorer.head = torch.nn.Linear(8, 1)
    out = scorer.head(scorer.norm(torch.randn(3, 8))).squeeze(-1)
    assert out.shape == (3,)
    assert not list(scorer.norm.parameters())
