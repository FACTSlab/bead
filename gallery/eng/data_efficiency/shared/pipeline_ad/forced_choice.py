"""Bead's ``ForcedChoiceModel`` with a pooling choice, so decoders can use it.

``ForcedChoiceModel`` reads the encoder's state at position 0 in every path
(the training wrapper, prediction, dev early stopping). In a causal decoder
that token sees only itself, and every sentence here starts with *Someone*, so
the head would get the same vector for every pair. ``PooledEncoder`` wraps the
encoder and puts the pooled state at position 0: the first token for masked
models, the last real token for autoregressive ones, which has read both
options. Everything else (head, trainer, early stopping) is bead's.

Decoders also get a pad token (``eos``) and join the two options with ``eos``;
masked models keep bead's ``" [SEP] "`` join. Prediction runs in chunks:
bead's train metrics predict every training pair in one batch, which does not
fit in memory on the full pool.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutput

from bead.active_learning.models.forced_choice import ForcedChoiceModel
from bead.config.active_learning import ForcedChoiceModelConfig
from bead.items.item import Item

type Pooling = Literal["first", "last"]


def pool_states(
    states: torch.Tensor, attention_mask: torch.Tensor, pooling: Pooling
) -> torch.Tensor:
    """Pick one hidden state per sequence.

    Parameters
    ----------
    states
        Hidden states, shape ``(batch, length, hidden)``.
    attention_mask
        Right-padded mask, shape ``(batch, length)``.
    pooling
        ``first`` token, or ``last`` non-pad token.

    Returns
    -------
    torch.Tensor
        Pooled states, shape ``(batch, hidden)``.
    """
    if pooling == "first":
        return states[:, 0]
    # right padding: the last real token sits at length - 1
    last = attention_mask.sum(dim=1) - 1
    return states[torch.arange(states.size(0), device=states.device), last]


class PooledEncoder(nn.Module):
    """An encoder whose output holds only the pooled state, at position 0.

    Parameters
    ----------
    encoder
        A Hugging Face base model.
    pooling
        ``first`` or ``last``.
    """

    def __init__(self, encoder: nn.Module, pooling: Pooling) -> None:
        super().__init__()
        self.encoder = encoder
        self.pooling: Pooling = pooling
        self.config = encoder.config  # bead sizes the head from config.hidden_size

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs: torch.Tensor,
    ) -> BaseModelOutput:
        """Encode and pool; the result has length 1."""
        states = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask, **kwargs
        ).last_hidden_state
        pooled = pool_states(states, attention_mask, self.pooling)
        return BaseModelOutput(last_hidden_state=pooled[:, None, :])


class PilotForcedChoiceModel(ForcedChoiceModel):
    """``ForcedChoiceModel`` with first- or last-token pooling.

    Parameters
    ----------
    config
        Bead's forced-choice config.
    pooling
        ``first`` for masked models, ``last`` for autoregressive ones.
    chunk_size
        Items per prediction batch.
    """

    def __init__(
        self, config: ForcedChoiceModelConfig, pooling: Pooling, chunk_size: int
    ) -> None:
        super().__init__(config)
        self.chunk_size = chunk_size
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.encoder.config.pad_token_id is None:
            self.encoder.config.pad_token_id = self.tokenizer.pad_token_id
        self.encoder = PooledEncoder(self.encoder, pooling).to(config.device)

    def _do_predict_proba(
        self, items: list[Item], participant_ids: list[str]
    ) -> np.ndarray:
        """Bead's ``_do_predict_proba``, run ``chunk_size`` items at a time."""
        return np.concatenate(
            [
                super()._do_predict_proba(
                    items[start : start + self.chunk_size],
                    participant_ids[start : start + self.chunk_size],
                )
                for start in range(0, len(items), self.chunk_size)
            ]
        )

    def _single_encoder_text(self, item: Item) -> str:
        """Join the options with ``[SEP]`` (masked models) or ``eos`` (decoders)."""
        if self.tokenizer.sep_token is not None:
            return super()._single_encoder_text(item)
        if self.option_names is None:
            raise ValueError("Model not initialized. Call train() first.")
        return str(self.tokenizer.eos_token).join(
            item.rendered_elements.get(opt, "") for opt in self.option_names
        )
