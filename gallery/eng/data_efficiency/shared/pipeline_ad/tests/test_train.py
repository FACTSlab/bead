"""Tests for train.py and forced_choice.py pieces that need no model weights."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import torch
from torch import nn
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forced_choice import (  # noqa: E402
    PilotForcedChoiceModel,
    PooledEncoder,
    pool_states,
)
from train import (  # noqa: E402
    evaluation_set,
    round_robin_pairs,
    run_name,
    win_rates,
)

from bead.active_learning.models.forced_choice import ForcedChoiceModel  # noqa: E402
from bead.items.item import Item  # noqa: E402


def test_last_pooling_takes_last_real_token() -> None:
    """With right padding, ``last`` picks position length - 1 of each row."""
    states = torch.arange(2 * 4 * 1, dtype=torch.float).reshape(2, 4, 1)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    assert pool_states(states, mask, "last").squeeze(-1).tolist() == [2.0, 7.0]
    assert pool_states(states, mask, "first").squeeze(-1).tolist() == [0.0, 4.0]


class _Encoder(nn.Module):
    """Stand-in encoder: the state of token t is t, in every dimension."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=3)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> SimpleNamespace:
        states = input_ids.float()[:, :, None].expand(-1, -1, 3)
        return SimpleNamespace(last_hidden_state=states)


def test_pooled_encoder_puts_the_pooled_state_at_position_zero() -> None:
    """Bead reads position 0, which must hold the pooled state."""
    ids = torch.tensor([[5, 6, 7, 0], [1, 2, 3, 4]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    for pooling, expected in (("first", [5.0, 1.0]), ("last", [7.0, 4.0])):
        out = PooledEncoder(_Encoder(), pooling)(ids, mask).last_hidden_state
        assert out.shape == (2, 1, 3)
        assert out[:, 0, 0].tolist() == expected
    assert PooledEncoder(_Encoder(), "last").config.hidden_size == 3


@pytest.mark.parametrize(
    ("model_name", "joined"),
    [
        ("bert-base-uncased", "Someone ate. [SEP] Someone ate something."),
        ("openai-community/gpt2", "Someone ate.<|endoftext|>Someone ate something."),
    ],
)
def test_separator_follows_the_tokenizer(model_name: str, joined: str) -> None:
    """Masked models keep bead's [SEP] join; decoders join with eos."""
    model = PilotForcedChoiceModel.__new__(PilotForcedChoiceModel)
    model.tokenizer = AutoTokenizer.from_pretrained(model_name)
    model.option_names = ["option_a", "option_b"]
    item = Item(
        item_template_id=uuid4(),
        rendered_elements={
            "option_a": "Someone ate.",
            "option_b": "Someone ate something.",
        },
    )
    assert model._single_encoder_text(item) == joined


def test_prediction_runs_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bead's prediction sees at most chunk_size items; rows stay in order."""
    sizes: list[int] = []

    def fake(
        self: ForcedChoiceModel, items: list[int], participant_ids: list[str]
    ) -> np.ndarray:
        sizes.append(len(items))
        return np.array([[item, -item] for item in items], dtype=float)

    monkeypatch.setattr(ForcedChoiceModel, "_do_predict_proba", fake)
    model = PilotForcedChoiceModel.__new__(PilotForcedChoiceModel)
    model.chunk_size = 4
    proba = model._do_predict_proba(list(range(10)), ["r"] * 10)  # type: ignore[arg-type]
    assert sizes == [4, 4, 2]
    assert proba[:, 0].tolist() == list(range(10))


def test_round_robin_pairs_cover_both_orders() -> None:
    """Four sentences give 12 ordered pairs, each unordered pair twice."""
    pairs = round_robin_pairs(4)
    assert len(pairs) == 12
    assert {(j, i) for i, j in pairs} == set(pairs)


def test_win_rates_recover_the_ranking_and_cancel_position_bias() -> None:
    """A consistent classifier ranks by strength; a pure position bias cancels."""
    strength = np.array([0.0, 2.0, 1.0])
    pairs = round_robin_pairs(3)
    p_first = np.array([1 / (1 + np.exp(strength[j] - strength[i])) for i, j in pairs])
    rates = win_rates(3, pairs, p_first)
    assert list(np.argsort(rates)) == [0, 2, 1]
    assert np.isclose(rates.mean(), 0.5)
    biased = win_rates(3, pairs, np.full(len(pairs), 0.8))
    assert np.allclose(biased, 0.5)


def test_evaluation_set() -> None:
    """A sentence's test set is the test group it has in any experiment."""
    assert (
        evaluation_set({"groups": {"exp1": "test_simple", "exp2": "test_simple"}})
        == "test_simple"
    )
    assert evaluation_set({"groups": {"exp1": "excluded", "exp2": "test_pp"}}) == (
        "test_pp"
    )
    assert evaluation_set({"groups": {"exp1": "train_pool"}}) is None


def test_evaluation_set_counts_only_the_given_experiments() -> None:
    """A run scores only the test sets of experiments sharing its frames."""
    row = {"groups": {"d01": "test_train", "d02": "excluded"}}
    assert evaluation_set(row, {"d01"}) == "test_train"
    assert evaluation_set(row, {"d02"}) is None


def test_run_name() -> None:
    """Run directories name the condition and model."""
    assert run_name("exp1_n600_r5_s0", "openai-community/gpt2") == (
        "exp1_n600_r5_s0__gpt2"
    )
