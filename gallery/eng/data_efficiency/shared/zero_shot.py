#!/usr/bin/env python3
"""Score sentences with each model's own LM probability: the no-training baseline.

Every model in ``config_e1.yaml`` scores the evaluated sentences without seeing any
MegaAcceptability data. Autoregressive models give the sum of token
log-probabilities. If the tokenizer adds no start token, BOS (or EOS) is
prepended so the first word is scored too. Masked models give the
pseudo-log-likelihood (PLL), in the "word-l2r" variant of Kauf & Ivanova (2023):
each token is masked together with the later tokens of the same word, which
avoids inflating the scores of multi-token words. Special tokens are never scored.
Both the sum and the per-token mean are written; the sum is the baseline score.

The family follows the model's pooling in ``config_e1.yaml``: ``last`` pooling means
autoregressive, ``first`` means masked.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

from bead.cli.display import (
    console,
    create_summary_table,
    print_error,
    print_header,
    print_info,
    print_success,
)

type TokenScores = tuple[float, int]


def load_config(config_path: Path) -> dict[str, object]:
    """Load the YAML configuration file."""
    with open(config_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_device(requested: str) -> str:
    """Map ``auto`` to mps, cuda or cpu."""
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# --- autoregressive ---------------------------------------------------------


def causal_inputs(tokenizer, sentence: str) -> tuple[list[int], list[bool]]:  # noqa: ANN001
    """Return token ids with a leading context token, and which ids to score.

    Parameters
    ----------
    tokenizer
        The model's tokenizer.
    sentence
        Sentence to encode.

    Returns
    -------
    tuple[list[int], list[bool]]
        Ids (starting with a special context token) and, per id, whether its
        log-probability counts. The first id and all special tokens are skipped.
    """
    ids: list[int] = tokenizer(sentence)["input_ids"]
    special = set(tokenizer.all_special_ids)
    if not ids or ids[0] not in special:
        start = tokenizer.bos_token_id
        ids = [start if start is not None else tokenizer.eos_token_id, *ids]
    scored = [index > 0 and token not in special for index, token in enumerate(ids)]
    return ids, scored


@torch.no_grad()
def score_causal(
    model: torch.nn.Module,
    tokenizer,  # noqa: ANN001
    sentences: list[str],
    *,
    device: str,
    batch_size: int,
) -> list[TokenScores]:
    """Sum of token log-probabilities and token count per sentence."""
    results: list[TokenScores] = []
    for start in range(0, len(sentences), batch_size):
        encoded = [
            causal_inputs(tokenizer, s) for s in sentences[start : start + batch_size]
        ]
        length = max(len(ids) for ids, _ in encoded)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        input_ids = torch.full((len(encoded), length), pad, dtype=torch.long)
        attention = torch.zeros((len(encoded), length), dtype=torch.long)
        scored = torch.zeros((len(encoded), length), dtype=torch.bool)
        for row, (ids, mask) in enumerate(encoded):
            input_ids[row, : len(ids)] = torch.tensor(ids)
            attention[row, : len(ids)] = 1
            scored[row, : len(ids)] = torch.tensor(mask)
        logits = model(
            input_ids=input_ids.to(device), attention_mask=attention.to(device)
        ).logits.float()
        # position t predicts token t + 1
        log_probs = torch.log_softmax(logits[:, :-1], dim=-1)
        targets = input_ids[:, 1:].to(device)
        token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        keep = scored[:, 1:].to(device)
        sums = (token_lp * keep).sum(dim=1).cpu().tolist()
        counts = keep.sum(dim=1).cpu().tolist()
        results.extend(zip(sums, counts, strict=True))
    return results


# --- masked (PLL word-l2r) --------------------------------------------------


def pll_variants(
    tokenizer,  # noqa: ANN001
    sentence: str,
) -> tuple[list[int], list[tuple[list[int], int, int]]]:
    """Build one masked copy per scored token (word-l2r masking).

    Parameters
    ----------
    tokenizer
        A fast tokenizer with a mask token.
    sentence
        Sentence to encode.

    Returns
    -------
    tuple[list[int], list[tuple[list[int], int, int]]]
        The unmasked ids, and per scored token a (masked ids, position, target id)
        triple. Position i is masked along with the later tokens of its word.
    """
    encoded = tokenizer(sentence, return_special_tokens_mask=True)
    ids: list[int] = encoded["input_ids"]
    special: list[int] = encoded["special_tokens_mask"]
    words = encoded.word_ids()
    variants: list[tuple[list[int], int, int]] = []
    for position, token in enumerate(ids):
        if special[position]:
            continue
        masked = list(ids)
        for later in range(position, len(ids)):
            if words[later] is not None and words[later] == words[position]:
                masked[later] = tokenizer.mask_token_id
        variants.append((masked, position, token))
    return ids, variants


@torch.no_grad()
def score_masked(
    model: torch.nn.Module,
    tokenizer,  # noqa: ANN001
    sentences: list[str],
    *,
    device: str,
    batch_size: int,
) -> list[TokenScores]:
    """PLL (word-l2r) sum and scored-token count per sentence."""
    queue: list[tuple[int, list[int], int, int]] = []
    counts = [0] * len(sentences)
    for index, sentence in enumerate(sentences):
        _, variants = pll_variants(tokenizer, sentence)
        counts[index] = len(variants)
        queue.extend((index, masked, pos, target) for masked, pos, target in variants)

    sums = [0.0] * len(sentences)
    pad = tokenizer.pad_token_id
    for start in range(0, len(queue), batch_size):
        chunk = queue[start : start + batch_size]
        length = max(len(masked) for _, masked, _, _ in chunk)
        input_ids = torch.full((len(chunk), length), pad, dtype=torch.long)
        attention = torch.zeros((len(chunk), length), dtype=torch.long)
        for row, (_, masked, _, _) in enumerate(chunk):
            input_ids[row, : len(masked)] = torch.tensor(masked)
            attention[row, : len(masked)] = 1
        logits = model(
            input_ids=input_ids.to(device), attention_mask=attention.to(device)
        ).logits.float()
        rows = torch.arange(len(chunk), device=device)
        positions = torch.tensor([pos for _, _, pos, _ in chunk], device=device)
        targets = torch.tensor([t for _, _, _, t in chunk], device=device)
        log_probs = torch.log_softmax(logits[rows, positions], dim=-1)
        values = log_probs[rows, targets].cpu().tolist()
        for (index, _, _, _), value in zip(chunk, values, strict=True):
            sums[index] += value
    return list(zip(sums, counts, strict=True))


# --- main -------------------------------------------------------------------


def main(args: argparse.Namespace) -> None:
    """Score the evaluated sentences with every requested model.

    Parameters
    ----------
    args
        Parsed command-line arguments.
    """
    base_dir = args.config.parent  # paths are relative to the config
    config = load_config(args.config)
    paths: dict[str, str] = config["paths"]  # type: ignore[assignment]
    training: dict[str, object] = config["training"]  # type: ignore[assignment]
    models: dict[str, dict[str, object]] = config["models"]  # type: ignore[assignment]
    out_root = base_dir / paths["results_dir"] / "zero_shot"

    with open(base_dir / paths["sentences"], encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    rows = [row for row in rows if row["evaluated"]]
    sentences = [str(row["sentence"]) for row in rows]
    device = resolve_device(args.device or str(training["device"]))

    summary: dict[str, str] = {}
    for name in args.model or list(models):
        if name not in models:
            print_error(f"Unknown model {name}")
            sys.exit(1)
        out_dir = out_root / name.split("/")[-1]
        if (out_dir / "metrics.json").exists() and not args.force:
            print_info(f"Done already: {out_dir} (use --force to rerun)")
            continue
        causal = models[name]["pooling"] == "last"
        method = "logprob" if causal else "pll_word_l2r"
        print_header(f"{name}: {method}, {len(sentences):,} sentences on {device}")

        tokenizer = AutoTokenizer.from_pretrained(name)
        loader = AutoModelForCausalLM if causal else AutoModelForMaskedLM
        model = loader.from_pretrained(name).to(device).eval()
        start = time.perf_counter()
        scorer = score_causal if causal else score_masked
        scores = scorer(
            model, tokenizer, sentences, device=device, batch_size=args.batch_size
        )
        seconds = round(time.perf_counter() - start, 1)

        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "scores.jsonl", "w", encoding="utf-8") as handle:
            for row, (total, count) in zip(rows, scores, strict=True):
                record = {
                    "verb": row["verb"],
                    "frame": row["frame"],
                    "logprob_sum": total,
                    "logprob_mean": total / count if count else 0.0,
                    "n_tokens": count,
                }
                handle.write(json.dumps(record) + "\n")
        metrics = {
            "model": name,
            "method": method,
            "n_scored": len(scores),
            "seconds": seconds,
            "device": device,
        }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print_success(f"{name}: {seconds} s -> {out_dir}")
        summary[name] = f"{method}, {seconds} s"
        del model

    if summary:
        console.print(create_summary_table(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zero-shot LM-probability baseline")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "exp_e" / "e1" / "config_e1.yaml",
    )
    parser.add_argument(
        "--model", action="append", default=None, help="model (repeatable; default all)"
    )
    parser.add_argument("--device", default=None, help="override training.device")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--force", action="store_true", help="rerun if done")
    main(parser.parse_args())
