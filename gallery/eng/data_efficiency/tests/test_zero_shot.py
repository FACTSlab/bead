"""Tests for zero_shot.py input construction (tokenizers only, no model weights)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.zero_shot import causal_inputs, pll_variants  # noqa: E402


@pytest.fixture(scope="module")
def gpt2_tokenizer():  # noqa: ANN201
    """GPT-2's tokenizer, which adds no start token."""
    return AutoTokenizer.from_pretrained("openai-community/gpt2")


@pytest.fixture(scope="module")
def bert_tokenizer():  # noqa: ANN201
    """BERT's tokenizer, which splits *abhorred* into three word pieces."""
    return AutoTokenizer.from_pretrained("bert-base-uncased")


def test_causal_inputs_prepend_context_and_skip_it(gpt2_tokenizer) -> None:  # noqa: ANN001
    """A context token is prepended and every real token is scored."""
    ids, scored = causal_inputs(gpt2_tokenizer, "Someone abhorred.")
    assert ids[0] == gpt2_tokenizer.eos_token_id
    assert scored[0] is False
    assert all(scored[1:])
    assert gpt2_tokenizer.decode(ids[1:]) == "Someone abhorred."


def test_pll_masks_rest_of_word(bert_tokenizer) -> None:  # noqa: ANN001
    """word-l2r masks the target plus later pieces of its word, never specials."""
    ids, variants = pll_variants(bert_tokenizer, "Someone abhorred.")
    tokens = bert_tokenizer.convert_ids_to_tokens(ids)
    assert tokens == ["[CLS]", "someone", "ab", "##hor", "##red", ".", "[SEP]"]
    masked_at = {
        position: [
            tokens[i] if token != bert_tokenizer.mask_token_id else "M"
            for i, token in enumerate(masked)
        ]
        for masked, position, _ in variants
    }
    assert sorted(masked_at) == [1, 2, 3, 4, 5]
    assert masked_at[2] == ["[CLS]", "someone", "M", "M", "M", ".", "[SEP]"]
    assert masked_at[4] == ["[CLS]", "someone", "ab", "##hor", "M", ".", "[SEP]"]
    assert all(target == ids[position] for _, position, target in variants)
