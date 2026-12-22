"""A per-sentence Bradley-Terry acceptability scorer (the B experiments).

Each sentence is encoded on its own and mapped to one score: the pooled state
(the first token for masked models, the last real token for autoregressive
ones) goes through a parameter-free LayerNorm and a linear head, ``a(s)``. A
pair is decided by the score difference,

    P(option A preferred) = sigmoid(a(A) - a(B)),

so the two sentences of a pair meet only in the loss, the binary cross-entropy
against the rater's choice. Test sentences are scored directly, one forward
pass each, with no rater or position term.

A run takes ``epochs`` passes over the condition's pairs (reshuffled each
pass), clamped to ``min_steps``-``max_steps`` steps, with AdamW, linear warmup
and decay, and gradient clipping. Dev pair accuracy is checked ``dev_checks``
times per run; training stops after ``early_stopping_patience`` checks without
improvement and restores the best checkpoint.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from random import Random

import torch
from forced_choice import Pooling, pool_states
from torch import nn
from transformers import (
    AutoModel,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

from bead.items.item import Item


@dataclass(frozen=True)
class Pair:
    """A 2AFC pair as sentence texts.

    Attributes
    ----------
    option_a
        First sentence.
    option_b
        Second sentence.
    a_wins
        Whether the rater preferred ``option_a``.
    """

    option_a: str
    option_b: str
    a_wins: bool


def to_pairs(items: Sequence[Item]) -> list[Pair]:
    """Read the sentences and the rater's choice from bead 2AFC items."""
    return [
        Pair(
            option_a=item.rendered_elements["option_a"],
            option_b=item.rendered_elements["option_b"],
            a_wins=item.item_metadata["label"] == "option_a",
        )
        for item in items
    ]


class SentenceScorer(nn.Module):
    """Pretrained backbone -> pooled state -> LayerNorm -> scalar score.

    Parameters
    ----------
    model_name
        Hugging Face model identifier.
    pooling
        ``first`` (masked models) or ``last`` non-pad token (autoregressive).
    """

    def __init__(self, model_name: str, pooling: Pooling) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.pooling: Pooling = pooling
        hidden = int(self.backbone.config.hidden_size)
        # decoder states can be large; normalizing keeps a(s) near the label scale
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False)
        self.head = nn.Linear(hidden, 1)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Return one score per sequence, shape ``(batch,)``."""
        states = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        pooled = pool_states(states, attention_mask, self.pooling)
        return self.head(self.norm(pooled)).squeeze(-1)


def load_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    """Load a right-padding tokenizer, giving decoders a pad token if needed."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def pair_accuracy(lookup: dict[str, float], pairs: Sequence[Pair]) -> float:
    """Share of pairs the scores order like the rater; a tie counts half."""
    correct = sum(
        0.5
        if lookup[p.option_a] == lookup[p.option_b]
        else float((lookup[p.option_a] > lookup[p.option_b]) == p.a_wins)
        for p in pairs
    )
    return correct / len(pairs)


def step_budget(settings: dict[str, object], n_pairs: int) -> tuple[int, int]:
    """Return the steps of one run and its dev-check interval.

    ``epochs`` passes over ``n_pairs`` pairs, clamped to
    ``min_steps``..``max_steps``; dev is checked every ``steps // dev_checks``
    steps (at least every step).
    """
    batch = int(settings["batch_size"])  # type: ignore[arg-type]
    steps = math.ceil(float(settings["epochs"]) * n_pairs / batch)  # type: ignore[arg-type]
    steps = max(int(settings["min_steps"]), min(int(settings["max_steps"]), steps))  # type: ignore[arg-type]
    return steps, max(1, steps // int(settings["dev_checks"]))  # type: ignore[arg-type]


def batches(pairs: Sequence[Pair], batch_size: int, seed: int) -> Iterator[list[Pair]]:
    """Yield batches forever, reshuffling the pairs each pass."""
    rng = Random(seed)
    order = list(pairs)
    while True:
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            yield order[start : start + batch_size]


def dev_sample(pairs: Sequence[Pair], max_pairs: int) -> list[Pair]:
    """Take a fixed random subset of at most ``max_pairs`` dev pairs."""
    return (
        list(pairs) if len(pairs) <= max_pairs else Random(0).sample(pairs, max_pairs)
    )


class BTScorer:
    """A ``SentenceScorer`` with its tokenizer, trainer and batch scoring.

    Parameters
    ----------
    model_name
        Hugging Face model identifier.
    pooling
        ``first`` or ``last``.
    settings
        The ``training.bt`` config section.
    device
        Torch device.
    seed
        Seeds the head's initialization and the batch order.
    """

    def __init__(
        self,
        model_name: str,
        pooling: Pooling,
        settings: dict[str, object],
        device: str,
        seed: int,
    ) -> None:
        self.settings = settings
        self.device = device
        self.seed = seed
        self.max_length = int(settings["max_length"])  # type: ignore[arg-type]
        torch.manual_seed(seed)
        self.tokenizer = load_tokenizer(model_name)
        self.model = SentenceScorer(model_name, pooling).to(device)
        if self.model.backbone.config.pad_token_id is None:
            self.model.backbone.config.pad_token_id = self.tokenizer.pad_token_id

    def _forward(self, sentences: Sequence[str]) -> torch.Tensor:
        encoded = self.tokenizer(
            list(sentences),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return self.model(
            encoded["input_ids"].to(self.device),
            encoded["attention_mask"].to(self.device),
        )

    @torch.no_grad()
    def score(self, sentences: Sequence[str]) -> list[float]:
        """Score sentences in batches of ``score_batch_size``, in eval mode."""
        size = int(self.settings["score_batch_size"])  # type: ignore[arg-type]
        self.model.eval()
        scores: list[float] = []
        for start in range(0, len(sentences), size):
            scores.extend(
                self._forward(sentences[start : start + size]).float().cpu().tolist()
            )
        return scores

    def dev_accuracy(self, pairs: Sequence[Pair]) -> float:
        """Accuracy of the current scores on dev pairs."""
        sentences = sorted({s for p in pairs for s in (p.option_a, p.option_b)})
        return pair_accuracy(
            dict(zip(sentences, self.score(sentences), strict=True)), pairs
        )

    def pair_loss(self, batch: Sequence[Pair]) -> torch.Tensor:
        """Binary cross-entropy of ``sigmoid(a(A) - a(B))`` on a batch of pairs."""
        sentences = sorted({s for p in batch for s in (p.option_a, p.option_b)})
        scores = dict(zip(sentences, self._forward(sentences), strict=True))
        logits = torch.stack([scores[p.option_a] - scores[p.option_b] for p in batch])
        targets = torch.tensor([float(p.a_wins) for p in batch], device=logits.device)
        return nn.functional.binary_cross_entropy_with_logits(logits, targets)

    def train(
        self, pairs: Sequence[Pair], dev_pairs: Sequence[Pair]
    ) -> dict[str, object]:
        """Train with early stopping on dev accuracy; keep the best checkpoint.

        Parameters
        ----------
        pairs
            The condition's 2AFC pairs.
        dev_pairs
            Fixed dev pairs.

        Returns
        -------
        dict[str, object]
            ``steps``, ``best_step``, ``best_dev_accuracy``, ``eval_every`` and
            the dev ``history``.
        """
        s = self.settings
        steps, every = step_budget(s, len(pairs))
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(s["learning_rate"]),  # type: ignore[arg-type]
            weight_decay=float(s["weight_decay"]),  # type: ignore[arg-type]
        )
        warmup = math.ceil(steps * float(s["warmup_fraction"]))  # type: ignore[arg-type]
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup, steps)
        patience = int(s["early_stopping_patience"])  # type: ignore[arg-type]
        stream = batches(pairs, int(s["batch_size"]), self.seed)  # type: ignore[arg-type]

        best_accuracy, best_step, stale = -1.0, 0, 0
        best_state: dict[str, torch.Tensor] | None = None
        history: list[dict[str, float]] = []
        step = 0
        while step < steps:
            self.model.train()
            loss = self.pair_loss(next(stream))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), float(s["max_grad_norm"]))  # type: ignore[arg-type]
            optimizer.step()
            scheduler.step()
            step += 1
            if step % every and step != steps:
                continue
            accuracy = self.dev_accuracy(dev_pairs)
            history.append(
                {"step": step, "loss": loss.item(), "dev_accuracy": accuracy}
            )
            if accuracy > best_accuracy:
                best_accuracy, best_step, stale = accuracy, step, 0
                best_state = {
                    k: v.detach().to("cpu", copy=True)
                    for k, v in self.model.state_dict().items()
                }
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return {
            "steps": step,
            "best_step": best_step,
            "best_dev_accuracy": best_accuracy,
            "eval_every": every,
            "history": history,
        }
