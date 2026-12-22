#!/usr/bin/env python3
"""Prepare MegaAcceptability for the data-efficiency experiments.

Reads the raw and normalized MegaAcceptability TSVs, tags every frame with its
argument count, class and voice, draws the verb split shared by both experiments,
and assigns each sentence to a group per experiment. An experiment names its
training frames and its transfer (test-only) frames; every other frame is
``excluded``:

- ``train_pool``: train verb, training frame (the conditions subsample this)
- ``dev``: dev verb, training frame (early stopping)
- ``test_simple``: test verb, training frame (unseen verb, seen frame)
- ``test_pp``: test verb, transfer frame (unseen verb, unseen frame)

An experiment can rename its two test groups (``seen_group``, ``test_group``);
any group starting with ``test_`` is a test group.
- ``unused``: train or dev verb, transfer frame
- ``excluded``: a frame the experiment neither trains nor tests on

A sentence is ``evaluated`` when it is in a test group of any experiment; the
trainer and the zero-shot baseline score only those.

Writes one row per sentence (``items/sentences.jsonl``), one row per rating with a
stable ``rating_id`` (``items/ratings.jsonl``) and the split with its counts
(``items/split.json``).
The loader is adapted from ``argument_structure/prepare_megaacceptability.py``,
which reads comma-separated CSV with integer responses; the data are TSV with
float responses.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from statistics import fmean
from typing import Literal

import yaml

from bead.cli.display import (
    console,
    create_summary_table,
    print_error,
    print_header,
    print_info,
    print_success,
)

type Voice = Literal["active", "passive", "parenthetical"]
type VerbSplit = Literal["train", "dev", "test"]
# train_pool, dev, unused, excluded, or a test group (prefix ``test_``)
type Group = str

GROUPS: tuple[Group, ...] = (
    "train_pool",
    "dev",
    "test_simple",
    "test_pp",
    "unused",
    "excluded",
)


@dataclass(frozen=True)
class ExperimentFrames:
    """The frames an experiment trains on and the frames it transfers to.

    Attributes
    ----------
    train
        Training frames (``train_pool``, ``dev``, ``seen_group``).
    test
        Transfer frames, never trained on (``test_group``).
    seen_group
        Name of the test-verb x training-frame group.
    test_group
        Name of the test-verb x transfer-frame group.
    """

    train: frozenset[str]
    test: frozenset[str]
    seen_group: str = "test_simple"
    test_group: str = "test_pp"


@dataclass(frozen=True)
class FrameInfo:
    """Fixed annotation of a MegaAcceptability frame.

    Attributes
    ----------
    n_args
        Overt arguments: the subject plus each complement (NP, PP, clause, VP).
    frame_class
        One of ``simple``, ``pp``, ``clausal_2arg``, ``clausal_3arg``,
        ``control``, ``passive`` or ``parenthetical``.
    voice
        ``active``, ``passive`` or ``parenthetical`` (``S, I V``).
    has_pp
        Whether the frame contains a preposition heading a PP.
    """

    n_args: int
    frame_class: str
    voice: Voice
    has_pp: bool


def _active(n_args: int, frame_class: str, *, has_pp: bool = False) -> FrameInfo:
    return FrameInfo(n_args, frame_class, "active", has_pp)


def _passive(n_args: int, *, has_pp: bool = False) -> FrameInfo:
    return FrameInfo(n_args, "passive", "passive", has_pp)


# argument counts and frame classes
FRAME_INFO: dict[str, FrameInfo] = {
    # simple
    "NP Ved": _active(1, "simple"),
    "NP Ved NP": _active(2, "simple"),
    # PP + NP
    "NP Ved NP to NP": _active(3, "pp", has_pp=True),
    "NP Ved about NP": _active(2, "pp", has_pp=True),
    "NP Ved to NP that S": _active(3, "pp", has_pp=True),
    "NP Ved to NP that S[+future]": _active(3, "pp", has_pp=True),
    "NP Ved to NP that S[-tense]": _active(3, "pp", has_pp=True),
    "NP Ved to NP whether S": _active(3, "pp", has_pp=True),
    "NP Ved to NP whether S[+future]": _active(3, "pp", has_pp=True),
    # two-argument clausal and other complements
    "NP Ved about whether S": _active(2, "clausal_2arg", has_pp=True),
    "NP Ved for NP to VP": _active(2, "clausal_2arg"),
    "NP Ved that S": _active(2, "clausal_2arg"),
    "NP Ved that S[+future]": _active(2, "clausal_2arg"),
    "NP Ved that S[-tense]": _active(2, "clausal_2arg"),
    "NP Ved S": _active(2, "clausal_2arg"),
    "NP Ved whether S": _active(2, "clausal_2arg"),
    "NP Ved whether S[+future]": _active(2, "clausal_2arg"),
    "NP Ved whether to VP": _active(2, "clausal_2arg"),
    "NP Ved whichNP S": _active(2, "clausal_2arg"),
    "NP Ved whichNP to VP": _active(2, "clausal_2arg"),
    "NP Ved to VP[+eventive]": _active(2, "clausal_2arg"),
    "NP Ved to VP[-eventive]": _active(2, "clausal_2arg"),
    "NP Ved VPing": _active(2, "clausal_2arg"),
    "NP Ved so": _active(2, "clausal_2arg"),
    # three-argument clausal
    "NP Ved NP that S": _active(3, "clausal_3arg"),
    "NP Ved NP that S[+future]": _active(3, "clausal_3arg"),
    "NP Ved NP that S[-tense]": _active(3, "clausal_3arg"),
    "NP Ved NP whether S": _active(3, "clausal_3arg"),
    "NP Ved NP whether S[+future]": _active(3, "clausal_3arg"),
    "NP Ved NP whichNP S": _active(3, "clausal_3arg"),
    # control / ECM
    "NP Ved NP to VP[+eventive]": _active(3, "control"),
    "NP Ved NP to VP[-eventive]": _active(3, "control"),
    "NP Ved NP VP": _active(3, "control"),
    "NP Ved NP VPing": _active(3, "control"),
    # passives: overt arguments only
    "NP was Ved": _passive(1),
    "NP was Ved about NP": _passive(2, has_pp=True),
    "NP was Ved about whether S": _passive(2, has_pp=True),
    "NP was Ved that S": _passive(2),
    "NP was Ved that S[+future]": _passive(2),
    "NP was Ved that S[-tense]": _passive(2),
    "NP was Ved S": _passive(2),
    "NP was Ved whether S": _passive(2),
    "NP was Ved whether S[+future]": _passive(2),
    "NP was Ved whether to VP": _passive(2),
    "NP was Ved whichNP S": _passive(2),
    "NP was Ved whichNP to VP": _passive(2),
    "NP was Ved to VP[+eventive]": _passive(2),
    "NP was Ved to VP[-eventive]": _passive(2),
    "NP was Ved so": _passive(2),
    # present-tense parenthetical
    "S, I V": FrameInfo(2, "parenthetical", "parenthetical", False),
}


@dataclass(frozen=True)
class Rating:
    """One MegaAcceptability rating.

    Attributes
    ----------
    participant
        Annotator identifier.
    list_id
        Identifier of the list the annotator was rating.
    presentation_order
        Position of the sentence within the list.
    verb
        Verb lemma.
    frame
        Frame label.
    sentence
        Rated sentence, as shown to the annotator.
    response
        Ordinal rating on the 1-7 scale.
    """

    participant: str
    list_id: str
    presentation_order: int
    verb: str
    frame: str
    sentence: str
    response: float


@dataclass(frozen=True)
class Normalized:
    """Normalized rating of one verb x frame cell (White & Rawlins 2020).

    Attributes
    ----------
    verbform
        Past-tense form shown in the sentence.
    responsenorm
        Normalized acceptability.
    responsevar
        Log variance of the normalized acceptability.
    """

    verbform: str
    responsenorm: float
    responsevar: float


# --- loading ----------------------------------------------------------------


def ensure_dataset(cache_dir: Path, data: dict[str, object]) -> Path:
    """Return the dataset directory, downloading and extracting it if absent.

    Parameters
    ----------
    cache_dir
        Directory holding downloads.
    data
        The ``data`` config section.

    Returns
    -------
    Path
        Directory containing the raw and normalized TSVs.
    """
    dataset_dir = cache_dir / str(data["dataset_dir"])
    if (dataset_dir / str(data["raw_file"])).exists():
        return dataset_dir
    url = str(data["source_url"])
    archive = cache_dir / Path(url).name
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print_info(f"Downloading {url}")
        urllib.request.urlretrieve(url, archive)  # noqa: S310
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(cache_dir)
    return dataset_dir


def load_ratings(path: Path, *, native_only: bool) -> list[Rating]:
    """Read raw ratings, dropping missing responses and optionally non-natives.

    Parameters
    ----------
    path
        The raw MegaAcceptability TSV.
    native_only
        Whether to keep only native English speakers.

    Returns
    -------
    list[Rating]
        Ratings in file order.
    """
    ratings: list[Rating] = []
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["response"] in ("", "NA"):
                continue
            if native_only and row["nativeenglish"] != "True":
                continue
            ratings.append(
                Rating(
                    participant=row["participant"],
                    list_id=row["list"],
                    presentation_order=int(row["presentationorder"]),
                    verb=row["verb"],
                    frame=row["frame"],
                    sentence=row["sentence"],
                    response=float(row["response"]),
                )
            )
    return ratings


def load_normalized(path: Path) -> dict[tuple[str, str], Normalized]:
    """Read the normalized TSV, keyed by (verb, frame).

    Parameters
    ----------
    path
        The normalized MegaAcceptability TSV.

    Returns
    -------
    dict[tuple[str, str], Normalized]
        Normalized ratings per verb x frame cell.
    """
    normalized: dict[tuple[str, str], Normalized] = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            normalized[(row["verb"], row["frame"])] = Normalized(
                verbform=row["verbform"],
                responsenorm=float(row["responsenorm"]),
                responsevar=float(row["responsevar"]),
            )
    return normalized


# --- split and groups -------------------------------------------------------


def split_verbs(
    verb_scores: dict[str, float], ratio: dict[str, int], seed: int
) -> dict[str, VerbSplit]:
    """Assign verbs to train/dev/test, stratified by score.

    Verbs are sorted by score (ties broken by name) and cut into consecutive
    blocks of ``sum(ratio)`` verbs. Each block is shuffled and divided in the
    given ratio, so every split spans the score range. A final partial block is
    divided in proportion, rounding toward train.

    Parameters
    ----------
    verb_scores
        A stratifying score per verb.
    ratio
        Integer parts for ``train``, ``dev`` and ``test``.
    seed
        Seed for the within-block shuffles.

    Returns
    -------
    dict[str, VerbSplit]
        The split of each verb.
    """
    names: tuple[VerbSplit, ...] = ("train", "dev", "test")
    parts = [ratio[name] for name in names]
    block_size = sum(parts)
    ordered = sorted(verb_scores, key=lambda verb: (verb_scores[verb], verb))
    rng = Random(seed)
    assignment: dict[str, VerbSplit] = {}
    for start in range(0, len(ordered), block_size):
        block = ordered[start : start + block_size]
        rng.shuffle(block)
        if len(block) == block_size:
            counts = parts
        else:
            dev = len(block) * parts[1] // block_size
            test = len(block) * parts[2] // block_size
            counts = [len(block) - dev - test, dev, test]
        position = 0
        for name, count in zip(names, counts, strict=True):
            for verb in block[position : position + count]:
                assignment[verb] = name
            position += count
    return assignment


def assign_group(
    verb_split: VerbSplit,
    *,
    train_frame: bool,
    test_frame: bool = True,
    seen_group: str = "test_simple",
    test_group: str = "test_pp",
) -> Group:
    """Map a sentence's verb split and frame role to its experiment group.

    Parameters
    ----------
    verb_split
        The split of the sentence's verb.
    train_frame
        Whether the sentence's frame is a training frame in the experiment.
    test_frame
        Whether the frame is one of the experiment's transfer frames; ignored for
        training frames.
    seen_group
        Group name for a test verb in a training frame.
    test_group
        Group name for a test verb in a transfer frame.

    Returns
    -------
    Group
        The sentence's group in that experiment.
    """
    if not train_frame and not test_frame:
        return "excluded"
    if verb_split == "test":
        return seen_group if train_frame else test_group
    if not train_frame:
        return "unused"
    return "train_pool" if verb_split == "train" else "dev"


# --- main -------------------------------------------------------------------


def load_config(config_path: Path) -> dict[str, object]:
    """Load the YAML configuration file."""
    with open(config_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_sentences(
    ratings: list[Rating],
    normalized: dict[tuple[str, str], Normalized],
    verb_split: dict[str, VerbSplit],
    experiments: dict[str, ExperimentFrames],
) -> list[dict[str, object]]:
    """Build one tagged row per verb x frame sentence.

    Parameters
    ----------
    ratings
        Filtered ratings.
    normalized
        Normalized ratings per cell.
    verb_split
        Split of each verb.
    experiments
        Training and transfer frames per experiment.

    Returns
    -------
    list[dict[str, object]]
        Sentence rows sorted by verb, then frame.

    Raises
    ------
    ValueError
        If a cell has more than one sentence or lacks a normalized rating.
    """
    by_cell: dict[tuple[str, str], list[Rating]] = defaultdict(list)
    for rating in ratings:
        by_cell[(rating.verb, rating.frame)].append(rating)

    rows: list[dict[str, object]] = []
    for (verb, frame), cell in sorted(by_cell.items()):
        sentences = {rating.sentence for rating in cell}
        if len(sentences) != 1:
            raise ValueError(f"{verb} / {frame}: {len(sentences)} distinct sentences")
        if (verb, frame) not in normalized:
            raise ValueError(f"{verb} / {frame}: no normalized rating")
        norm = normalized[(verb, frame)]
        groups: dict[str, Group] = {
            name: assign_group(
                verb_split[verb],
                train_frame=frame in frames.train,
                test_frame=frame in frames.test,
                seen_group=frames.seen_group,
                test_group=frames.test_group,
            )
            for name, frames in experiments.items()
        }
        rows.append(
            {
                "verb": verb,
                "verbform": norm.verbform,
                "frame": frame,
                "sentence": sentences.pop(),
                **asdict(FRAME_INFO[frame]),
                "verb_split": verb_split[verb],
                "groups": groups,
                "evaluated": any(g.startswith("test_") for g in groups.values()),
                "n_ratings": len(cell),
                "mean_response": fmean(rating.response for rating in cell),
                "responsenorm": norm.responsenorm,
                "responsevar": norm.responsevar,
            }
        )
    return rows


def load_jsonl(path: Path) -> list[dict[str, object]]:
    """Read JSON lines."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows as JSON lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(config_path: Path) -> None:
    """Prepare sentences, ratings and the verb split.

    Parameters
    ----------
    config_path
        Path to the configuration file.
    """
    base_dir = config_path.resolve().parent
    config = load_config(config_path)
    paths: dict[str, str] = config["paths"]  # type: ignore[assignment]
    data: dict[str, object] = config["data"]  # type: ignore[assignment]
    split: dict[str, object] = config["split"]  # type: ignore[assignment]
    experiment_config: dict[str, dict[str, object]] = config["experiments"]  # type: ignore[assignment]

    print_header("1/4 Loading MegaAcceptability")
    dataset_dir = ensure_dataset(base_dir / paths["cache_dir"], data)
    ratings = load_ratings(
        dataset_dir / str(data["raw_file"]), native_only=bool(data["native_only"])
    )
    normalized = load_normalized(dataset_dir / str(data["normalized_file"]))
    verbs = sorted({rating.verb for rating in ratings})
    frames = sorted({rating.frame for rating in ratings})
    extra = sorted({verb for verb, _ in normalized} - set(verbs))
    print_success(
        f"{len(ratings):,} ratings, {len(verbs):,} verbs, {len(frames)} frames"
    )
    if extra:
        print_info(f"Dropped {len(extra)} normalized-only verbs: {', '.join(extra)}")

    unknown = set(frames) - set(FRAME_INFO)
    missing = set(FRAME_INFO) - set(frames)
    if unknown or missing:
        print_error(f"Frame mismatch: unknown {unknown}, missing {missing}")
        sys.exit(1)
    experiments = {
        name: ExperimentFrames(
            train=frozenset(section["train_frames"]),  # type: ignore[arg-type]
            test=frozenset(section.get("test_frames") or []),  # type: ignore[arg-type]
            seen_group=str(section.get("seen_group", "test_simple")),
            test_group=str(section.get("test_group", "test_pp")),
        )
        for name, section in experiment_config.items()
    }
    for name, frames in experiments.items():
        unknown_frames = (frames.train | frames.test) - set(FRAME_INFO)
        if unknown_frames or frames.train & frames.test:
            print_error(f"{name}: unknown {unknown_frames} or train/test overlap")
            sys.exit(1)

    print_header("2/4 Splitting Verbs")
    stratify = set(split["stratify_frames"])  # type: ignore[arg-type]
    verb_scores = {
        verb: fmean(
            normalized[(verb, frame)].responsenorm
            for frame in stratify
            if (verb, frame) in normalized
        )
        for verb in verbs
    }
    verb_split = split_verbs(
        verb_scores,
        split["ratio"],  # type: ignore[arg-type]
        int(split["seed"]),  # type: ignore[arg-type]
    )
    split_counts = Counter(verb_split.values())
    print_success(
        ", ".join(f"{name} {split_counts[name]}" for name in ("train", "dev", "test"))
    )

    print_header("3/4 Tagging Sentences")
    sentences = build_sentences(ratings, normalized, verb_split, experiments)
    n_evaluated = sum(bool(row["evaluated"]) for row in sentences)
    print_success(f"{len(sentences):,} sentences, {n_evaluated:,} evaluated")

    print_header("4/4 Writing")
    write_jsonl(base_dir / paths["sentences"], sentences)
    write_jsonl(
        base_dir / paths["ratings"],
        [
            {"rating_id": index, **asdict(rating)}
            for index, rating in enumerate(ratings)
        ],
    )

    counts: dict[str, dict[str, dict[str, int]]] = {}
    for name, roles in experiments.items():
        names = (*GROUPS[:2], roles.seen_group, roles.test_group, *GROUPS[4:])
        per_group: dict[str, dict[str, int]] = {
            group: {"sentences": 0, "ratings": 0, "frames": 0} for group in names
        }
        group_frames: dict[str, set[str]] = defaultdict(set)
        for row in sentences:
            group = row["groups"][name]  # type: ignore[index]
            per_group[group]["sentences"] += 1
            per_group[group]["ratings"] += int(row["n_ratings"])  # type: ignore[arg-type]
            group_frames[group].add(str(row["frame"]))
        for group, frame_set in group_frames.items():
            per_group[group]["frames"] = len(frame_set)
        counts[name] = per_group
    split_record = {
        "seed": split["seed"],
        "ratio": split["ratio"],
        "stratify_frames": sorted(stratify),
        "verbs": {
            name: sorted(verb for verb, value in verb_split.items() if value == name)
            for name in ("train", "dev", "test")
        },
        "experiments": {
            name: {
                "train_frames": sorted(frames.train),
                "test_frames": sorted(frames.test),
                "counts": counts[name],
            }
            for name, frames in experiments.items()
        },
    }
    split_path = base_dir / paths["split"]
    split_path.write_text(json.dumps(split_record, indent=2) + "\n", encoding="utf-8")
    print_success(f"Wrote {paths['sentences']}, {paths['ratings']}, {paths['split']}")

    for name in experiments:
        print_header(f"Summary: {name}")
        console.print(
            create_summary_table(
                {
                    group: (
                        f"{values['sentences']:,} sentences, "
                        f"{values['ratings']:,} ratings, {values['frames']} frames"
                    )
                    for group, values in counts[name].items()
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare MegaAcceptability sentences, ratings and verb split"
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to configuration file",
    )
    args = parser.parse_args()
    main(args.config)
