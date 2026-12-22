#!/usr/bin/env python3
"""Check the generated pairs and lists against config.yaml.

Reads the pair and list files on disk (from any of ``make data``,
``make data-full`` and ``make data-past``) and exits with status 1 if a check
fails. Nothing is generated or modified.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).parent


def load_jsonl(path: Path) -> list[dict]:
    """Load one JSON object per line."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_lists(
    pairs: dict[str, dict], lists: list[dict], config: dict
) -> list[str]:
    """Return the problems in the lists: size, composition, repeats, coverage."""
    problems = []
    size = config["lists"]["items_per_list"]
    per_type = config["lists"]["split_by"]["per_list"]

    for exp_list in lists:
        name, refs = exp_list["name"], exp_list["item_refs"]
        unknown = [ref for ref in refs if ref not in pairs]
        if unknown:
            problems.append(f"{name}: {len(unknown)} items are not in the pairs file")
            continue
        if len(refs) != size:
            problems.append(f"{name}: {len(refs)} items, expected {size}")
        metas = [pairs[ref]["item_metadata"] for ref in refs]
        types = dict(Counter(m["pair_type"] for m in metas))
        if types != per_type:
            problems.append(f"{name}: pair types {types}, expected {per_type}")
        verbs = Counter(v for m in metas for v in {m["verb_a"], m["verb_b"]})
        repeated = [v for v, n in verbs.items() if n > 1]
        if repeated:
            problems.append(f"{name}: verbs shown twice: {', '.join(repeated)}")

    used = Counter(ref for exp_list in lists for ref in exp_list["item_refs"])
    shared = sum(n > 1 for n in used.values())
    if shared:
        problems.append(f"{shared} pairs appear more than once across the lists")

    # A small test batch has fewer items than frames, so it can't cover them.
    frames = {p["item_metadata"]["frame_id"] for p in pairs.values()}
    shown = {pairs[r]["item_metadata"]["frame_id"] for r in used if r in pairs}
    if len(used) >= len(frames) and shown != frames:
        problems.append(f"{len(frames - shown)} of {len(frames)} frames are in no list")
    return problems


def verb_coverage(pairs: dict[str, dict], verbs_path: Path) -> float:
    """Return the share of lexicon verbs (adjectives excluded) in the pairs."""
    lemmas, adjectives = set(), set()
    for entry in load_jsonl(verbs_path):
        tags = entry["features"]["unimorph_features"]
        (adjectives if tags.startswith("ADJ") else lemmas).add(entry["lemma"])
    shown = {
        p["item_metadata"][key] for p in pairs.values() for key in ("verb_a", "verb_b")
    }
    targets = lemmas - adjectives
    return len(shown & targets) / len(targets)


def main() -> None:
    """Run every check and report the problems found."""
    with open(BASE_DIR / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    pairs_path = BASE_DIR / "items" / "2afc_pairs.jsonl"
    lists_path = BASE_DIR / "lists" / "experiment_lists.jsonl"
    for path in (pairs_path, lists_path):
        if not path.exists():
            sys.exit(f"{path} not found: run `make data` first")

    rows = load_jsonl(pairs_path)
    lists = load_jsonl(lists_path)
    pairs = {row["id"]: row for row in rows}

    problems = check_lists(pairs, lists, config)
    if not rows or not lists:
        problems.append("the pairs or lists file is empty")
    if len(pairs) != len(rows):
        problems.append(f"{len(rows) - len(pairs)} duplicate pair ids")
    same = sum(len(set(row["options"])) != 2 for row in rows)
    if same:
        problems.append(f"{same} pairs don't have two different sentences")

    coverage = verb_coverage(pairs, BASE_DIR / "lexicons" / "verbs.jsonl")
    print(f"{len(rows)} pairs, {len(lists)} lists, {coverage:.1%} of verbs covered")
    # Only the past-tense test aims to use every verb.
    past = config["past_test"]
    is_past_test = len(lists) == past["n_lists"]
    if is_past_test and coverage < past["min_verb_coverage"]:
        problems.append(
            f"verb coverage {coverage:.1%} is below {past['min_verb_coverage']:.0%}"
        )

    for problem in problems:
        print(f"  FAILED: {problem}", file=sys.stderr)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
