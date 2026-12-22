"""Rating pairs for the forced-choice trainers of experiments E-1, E-2 and F.

Ratings are rows with ``participant``, ``sentence_index`` and ``response`` (and
``frame`` for :func:`cap_ratings`). A pair is two sentences one rater rated
differently, as ``(winner sentence index, loser sentence index, rater)``.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from random import Random
from uuid import UUID

import numpy as np

from bead.items.item import Item

TEMPLATE_ID = UUID(int=0)  # one shared template id for every pair item


def all_pairs(
    ratings: list[dict[str, object]], seed: int
) -> list[tuple[int, int, str]]:
    """Every distinct within-rater, non-tied rating pair, in shuffled order.

    Parameters
    ----------
    ratings
        Rating rows with ``participant``, ``sentence_index`` and ``response``.
    seed
        Shuffle seed.

    Returns
    -------
    list[tuple[int, int, str]]
        ``(winner sentence index, loser sentence index, rater)``.
    """
    by_rater: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for r in ratings:
        by_rater[str(r["participant"])].append(
            (int(r["sentence_index"]), float(r["response"]))  # type: ignore[arg-type]
        )
    pairs: list[tuple[int, int, str]] = []
    for rater in sorted(by_rater):
        for a, b in combinations(sorted(by_rater[rater]), 2):
            if a[1] != b[1]:
                winner, loser = (a, b) if a[1] > b[1] else (b, a)
                pairs.append((winner[0], loser[0], rater))
    Random(seed).shuffle(pairs)
    return pairs


def sample_pairs(
    ratings: list[dict[str, object]], n: int, weighting: str, seed: int
) -> list[tuple[int, int, str]]:
    """Sample distinct within-rater, non-tied rating pairs.

    Pairs are drawn one at a time and redrawn when tied or already taken. When
    ``n`` is at least half the pool, redrawing would stall, so the pool is
    listed and shuffled instead (:func:`all_pairs`, without ``weighting``).

    Parameters
    ----------
    ratings
        Rating rows with ``rating_id``, ``participant``, ``sentence_index`` and
        ``response``.
    n
        Number of pairs; fewer are returned if the pool is smaller.
    weighting
        How the rater of each pair is drawn: ``rating`` with probability
        proportional to its number of ratings, ``pair`` proportional to its
        number of non-tied pairs. The pair is then uniform over that rater's
        non-tied pairs.
    seed
        Sampling seed.

    Returns
    -------
    list[tuple[int, int, str]]
        ``(winner sentence index, loser sentence index, rater)``, in random order.
    """
    by_rater: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for r in ratings:
        by_rater[str(r["participant"])].append(
            (int(r["sentence_index"]), float(r["response"]))  # type: ignore[arg-type]
        )
    raters = sorted(by_rater)
    # non-tied pairs per rater: (n^2 - sum of squared response counts) / 2
    pair_counts = []
    for rater in raters:
        values = [v for _, v in by_rater[rater]]
        counts: dict[float, int] = defaultdict(int)
        for v in values:
            counts[v] += 1
        pair_counts.append(
            (len(values) ** 2 - sum(c * c for c in counts.values())) // 2
        )
    total = sum(pair_counts)
    n = min(n, total)
    if 2 * n >= total:
        return all_pairs(ratings, seed)[:n]
    rng = Random(seed)
    usable = [i for i, c in enumerate(pair_counts) if c > 0]
    if weighting == "rating":
        weights = [len(by_rater[raters[i]]) for i in usable]
    elif weighting == "pair":
        weights = [pair_counts[i] for i in usable]
    else:
        raise ValueError(f"unknown weighting {weighting!r}")
    cumulative = list(np.cumsum(weights))

    seen: set[tuple[str, int, int]] = set()
    pairs: list[tuple[int, int, str]] = []
    while len(pairs) < n:
        rater = raters[
            usable[rng.choices(range(len(usable)), cum_weights=cumulative)[0]]
        ]
        rows = by_rater[rater]
        a = rows[rng.randrange(len(rows))]
        b = rows[rng.randrange(len(rows))]
        if a[1] == b[1]:
            continue  # tie (or the same rating): redraw both
        key = (rater, min(a[0], b[0]), max(a[0], b[0]))
        if key in seen:
            continue
        seen.add(key)
        winner, loser = (a, b) if a[1] > b[1] else (b, a)
        pairs.append((winner[0], loser[0], rater))
    return pairs


def pairs_per_rating(
    ratings: list[dict[str, object]], seed: int, max_tries: int = 20
) -> list[tuple[int, int, str]]:
    """One within-rater, non-tied pair anchored on every rating.

    Each rating, in random order, is paired with a uniform non-tied rating of the
    same rater, redrawn (up to ``max_tries``) if that pair is already taken.
    Ratings whose rater gave only one response value anchor nothing (they can
    still be another rating's partner).

    Parameters
    ----------
    ratings
        Rating rows with ``participant``, ``sentence_index`` and ``response``.
    seed
        Sampling seed.
    max_tries
        Partner draws per rating before it is skipped.

    Returns
    -------
    list[tuple[int, int, str]]
        ``(winner sentence index, loser sentence index, rater)``, in random order.
    """
    by_rater: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for r in ratings:
        by_rater[str(r["participant"])].append(
            (int(r["sentence_index"]), float(r["response"]))  # type: ignore[arg-type]
        )
    anchors = [(rater, row) for rater, rows in by_rater.items() for row in rows]
    rng = Random(seed)
    rng.shuffle(anchors)
    seen: set[tuple[str, int, int]] = set()
    pairs: list[tuple[int, int, str]] = []
    for rater, a in anchors:
        rows = by_rater[rater]
        if all(row[1] == a[1] for row in rows):
            continue
        for _ in range(max_tries):
            b = rows[rng.randrange(len(rows))]
            key = (rater, min(a[0], b[0]), max(a[0], b[0]))
            if b[1] != a[1] and key not in seen:
                seen.add(key)
                winner, loser = (a, b) if a[1] > b[1] else (b, a)
                pairs.append((winner[0], loser[0], rater))
                break
    return pairs


def to_items(
    pairs: list[tuple[int, int, str]], sentences: list[str], seed: int
) -> tuple[list[Item], list[str], list[str]]:
    """Turn pairs into bead items with a random option order.

    Parameters
    ----------
    pairs
        ``(winner, loser, rater)`` sentence-index pairs.
    sentences
        Sentence texts by index.
    seed
        Seed for the option order.

    Returns
    -------
    tuple[list[Item], list[str], list[str]]
        Items, gold option names, raters.
    """
    rng = Random(seed)
    items, labels, raters = [], [], []
    for winner, loser, rater in pairs:
        first = rng.random() < 0.5
        a, b = (winner, loser) if first else (loser, winner)
        items.append(
            Item(
                item_template_id=TEMPLATE_ID,
                rendered_elements={"option_a": sentences[a], "option_b": sentences[b]},
            )
        )
        labels.append("option_a" if first else "option_b")
        raters.append(rater)
    return items, labels, raters


def cap_ratings(
    ratings: list[dict[str, object]], cap: int, seed: int
) -> list[dict[str, object]]:
    """Drop ratings down to ``cap``, spreading the drop equally over frames.

    Each frame loses ``surplus // n_frames`` ratings and the remainder is one more
    in that many randomly chosen frames; within a frame the dropped ratings are
    random.

    Parameters
    ----------
    ratings
        Rating rows with ``frame``.
    cap
        Number of ratings to keep.
    seed
        Seed for both draws.

    Returns
    -------
    list[dict[str, object]]
        The kept ratings, in their input order.

    Raises
    ------
    ValueError
        If there are fewer ratings than ``cap`` or a frame has too few to drop.
    """
    surplus = len(ratings) - cap
    if surplus < 0:
        raise ValueError(f"{len(ratings)} ratings, fewer than the cap {cap}")
    by_frame: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(ratings):
        by_frame[str(r["frame"])].append(i)
    frames = sorted(by_frame)
    rng = Random(seed)
    base, extra = divmod(surplus, len(frames))
    plus_one = set(rng.sample(frames, extra))
    dropped: set[int] = set()
    for frame in frames:
        k = base + (frame in plus_one)
        if k > len(by_frame[frame]):
            raise ValueError(f"{frame}: cannot drop {k} of {len(by_frame[frame])}")
        dropped.update(rng.sample(by_frame[frame], k))
    return [r for i, r in enumerate(ratings) if i not in dropped]
