#!/usr/bin/env python3
"""Build experiment F-2's verb families and its runs (F-2a and F-2b).

Reads experiment E-1's sentences and ratings and experiment E-2's verb split;
every run trains on its verbs x all frames.

- **F-2b (VerbNet).** A verb's families are the numeric groups (``31`` for
  ``amuse-31.1``) of every VerbNet class it is a member of, subclasses included
  (any membership). VerbNet comes from glazing, the package behind bead's
  ``GlazingAdapter``, walked through subclasses (the adapter reads only each
  class's own members). Family arm: one verb from each group present among the
  training verbs, smallest groups first and without reusing a verb, topped up at
  random if a group has no unused member left. Random arm: as many verbs drawn
  from the training verbs in VerbNet.
- **F-2a (PCA).** The training verbs' ``responsenorm`` as a verbs x frames
  matrix, frames centered, PCA by SVD, k-means on the verbs' scores on the
  first components with as many families as F-2b has groups, so both
  sub-experiments train on the same number of verbs. Test and dev verbs are
  projected on the training components and assigned to the nearest family (for
  the analysis only). Family arm: one random verb per family. Random arm: as
  many verbs drawn from all training verbs.

Every run is capped at the smallest training count over all F-2 runs. Writes
``items/design_f2.json``; an existing design is kept unless ``--force`` is
given. Prints the ``sbatch --array`` range that covers its runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
import yaml
from shared.prepare_data import load_jsonl
from sklearn.cluster import KMeans

from bead.cli.display import print_header, print_info, print_success

GROUP = re.compile(r"-(\d+)")


def verbnet_groups(lemmas: list[str]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """VerbNet numeric groups of each lemma, subclasses included.

    Parameters
    ----------
    lemmas
        Verb lemmas.

    Returns
    -------
    tuple[dict[str, list[str]], dict[str, str]]
        Sorted groups of every lemma that is a VerbNet member, and the source
        (glazing version, data file and its SHA-256).
    """
    import glazing  # noqa: PLC0415 (only the design step needs VerbNet)
    from glazing.verbnet.loader import VerbNetLoader  # noqa: PLC0415

    loader = VerbNetLoader()
    wanted = set(lemmas)
    groups: dict[str, set[str]] = {}

    def walk(verb_class: object, group: str) -> None:
        for member in getattr(verb_class, "members", None) or []:
            if member.name in wanted:
                groups.setdefault(member.name, set()).add(group)
        for sub in getattr(verb_class, "subclasses", None) or []:
            walk(sub, group)

    for verb_class in loader.classes.values():
        if verb_class.parent_class:
            continue
        match = GROUP.search(verb_class.id)
        if match is None:
            raise ValueError(f"no numeric group in {verb_class.id}")
        walk(verb_class, match[1])
    data = Path(str(loader.data_path))
    source = {
        "glazing": str(getattr(glazing, "__version__", "unknown")),
        "data_file": data.name,
        "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
    }
    return {v: sorted(g, key=int) for v, g in sorted(groups.items())}, source


def verb_scores(
    gold: np.ndarray, n_components: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PCA scores of the verbs (rows) and what is needed to project new rows.

    Parameters
    ----------
    gold
        Verbs x frames scores.
    n_components
        Number of components kept.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Verbs x components scores, the frame means, the components
        (components x frames) and the variance share of every component.
    """
    means = gold.mean(axis=0)
    _, sv, vt = np.linalg.svd(gold - means, full_matrices=False)
    share = sv**2 / (sv**2).sum()
    components = vt[:n_components]
    return (gold - means) @ components.T, means, components, share


def draw_f2b(
    pool: list[str], groups: dict[str, list[str]], n_draws: int, seed: int
) -> list[dict[str, object]]:
    """Training verbs of every F-2b run, family and random arm alternating.

    Parameters
    ----------
    pool
        Training verbs that are VerbNet members.
    groups
        VerbNet groups of every pool verb.
    n_draws
        Number of draws; each gives one run per arm.
    seed
        Seed of one generator used for all draws in order.

    Returns
    -------
    list[dict[str, object]]
        Runs with ``id``, ``sub``, ``arm``, ``draw``, sorted ``train_verbs`` and
        ``n_topped_up`` (family-arm verbs added at random because a group had
        no unused member).
    """
    members: dict[str, list[str]] = {}
    for verb in sorted(pool):
        for group in groups[verb]:
            members.setdefault(group, []).append(verb)
    order = sorted(members, key=lambda g: (len(members[g]), int(g)))
    n = len(order)
    rng = Random(seed)
    runs: list[dict[str, object]] = []
    for draw in range(n_draws):
        chosen: list[str] = []
        for group in order:
            free = [v for v in members[group] if v not in chosen]
            if free:
                chosen.append(rng.choice(free))
        topped = n - len(chosen)
        chosen += rng.sample(sorted(set(pool) - set(chosen)), topped)
        random_arm = rng.sample(sorted(pool), n)
        for arm, verbs, extra in (
            ("family", chosen, topped),
            ("random", random_arm, 0),
        ):
            runs.append(
                {
                    "id": f"f2b_{arm}_d{draw:02d}",
                    "sub": "f2b",
                    "arm": arm,
                    "draw": draw,
                    "train_verbs": sorted(verbs),
                    "n_topped_up": extra,
                }
            )
    return runs


def draw_f2a(
    pool: list[str], families: list[int], n_draws: int, seed: int
) -> list[dict[str, object]]:
    """Training verbs of every F-2a run, family and random arm alternating.

    Parameters
    ----------
    pool
        Training verbs.
    families
        PCA family of every pool verb.
    n_draws
        Number of draws; each gives one run per arm.
    seed
        Seed of one generator used for all draws in order.

    Returns
    -------
    list[dict[str, object]]
        Runs with ``id``, ``sub``, ``arm``, ``draw`` and sorted ``train_verbs``.
    """
    members: dict[int, list[str]] = {}
    for verb, family in zip(pool, families, strict=True):
        members.setdefault(family, []).append(verb)
    rng = Random(seed)
    runs: list[dict[str, object]] = []
    for draw in range(n_draws):
        family_arm = [rng.choice(sorted(members[f])) for f in sorted(members)]
        random_arm = rng.sample(sorted(pool), len(members))
        for arm, verbs in (("family", family_arm), ("random", random_arm)):
            runs.append(
                {
                    "id": f"f2a_{arm}_d{draw:02d}",
                    "sub": "f2a",
                    "arm": arm,
                    "draw": draw,
                    "train_verbs": sorted(verbs),
                }
            )
    return runs


def main(args: argparse.Namespace) -> None:
    """Write the F-2 design.

    Parameters
    ----------
    args
        Parsed command-line arguments.
    """
    base_dir = Path(__file__).parent
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    paths: dict[str, str] = config["paths"]
    out = base_dir / paths["design_f2"]
    if out.exists() and not args.force:
        print_info(f"Kept the existing {paths['design_f2']} (use --force to rebuild)")
        return

    print_header("Experiment F-2 design")
    split = json.loads((base_dir / paths["split"]).read_text())
    frames: list[str] = split["frames"]
    train_verbs: list[str] = split["train_verbs"]
    other = split["test_verbs"] + split["dev_verbs"]
    fi = {f: j for j, f in enumerate(frames)}
    everyone = train_verbs + other
    vi = {v: i for i, v in enumerate(everyone)}
    gold = np.full((len(everyone), len(frames)), np.nan)
    for row in load_jsonl(base_dir / paths["sentences"]):
        if row["verb"] in vi and row.get("responsenorm") is not None:
            gold[vi[row["verb"]], fi[row["frame"]]] = row["responsenorm"]
    if np.isnan(gold).any():
        raise ValueError(f"{int(np.isnan(gold).sum())} cells lack ratings")

    # F-2b: VerbNet groups of every verb (test verbs for the analysis)
    groups, source = verbnet_groups(everyone)
    pool_b = [v for v in train_verbs if v in groups]
    section_b: dict[str, int] = config["f2b"]
    runs_b = draw_f2b(pool_b, groups, section_b["n_draws"], section_b["seed"])
    n_verbs = len(runs_b[0]["train_verbs"])  # type: ignore[arg-type]
    n_groups = len({g for v in pool_b for g in groups[v]})
    topped = [r["n_topped_up"] for r in runs_b if r["arm"] == "family"]
    print_info(
        f"VerbNet ({source['data_file']}): {len(pool_b)} of {len(train_verbs)} "
        f"training verbs, {sum(v in groups for v in split['test_verbs'])} of "
        f"{len(split['test_verbs'])} test verbs; {n_groups} groups -> {n_verbs} "
        f"verbs per run; topped up {topped}"
    )

    # F-2a: PCA families with as many families as F-2b's verbs per run
    fam: dict[str, int] = config["verb_families"]
    n_train = len(train_verbs)
    scores, means, components, share = verb_scores(gold[:n_train], fam["n_components"])
    kmeans = KMeans(n_verbs, n_init=fam["n_init"], random_state=fam["seed"])
    labels = kmeans.fit_predict(scores)
    other_labels = kmeans.predict((gold[n_train:] - means) @ components.T)
    sizes = sorted(Counter(labels.tolist()).values())
    print_info(
        f"PCA: first {fam['n_components']} components explain "
        f"{share[: fam['n_components']].sum():.1%}; {n_verbs} families of "
        f"{sizes[0]}-{sizes[-1]} training verbs (median {int(np.median(sizes))})"
    )
    section_a: dict[str, int] = config["f2a"]
    runs_a = draw_f2a(
        train_verbs, labels.tolist(), section_a["n_draws"], section_a["seed"]
    )

    per_verb = Counter(
        str(r["verb"])
        for r in load_jsonl(base_dir / paths["ratings"])
        if r["verb"] in vi
    )
    runs = runs_a + runs_b
    for run in runs:
        run["n_available"] = sum(per_verb[v] for v in run["train_verbs"])  # type: ignore[union-attr]
    cap = min(int(run["n_available"]) for run in runs)  # type: ignore[arg-type]
    print_info(
        f"{len(runs)} runs; training ratings "
        f"{cap:,}-{max(int(r['n_available']) for r in runs):,}; cap {cap:,}"  # type: ignore[arg-type]
    )
    record = {
        "verb_families": fam,
        "f2a": section_a,
        "f2b": section_b,
        "seed_offset": config["design_f2_seed_offset"],
        "frames": frames,
        "split": {
            k: split[k]
            for k in ("seed", "n_test", "n_dev", "frames", "train_verbs", "dev_verbs")
        },
        "pca_family": {
            v: int(c)
            for v, c in zip(
                everyone, [*labels.tolist(), *other_labels.tolist()], strict=True
            )
        },
        "explained_variance": [float(s) for s in share[:10]],
        "verbnet_source": source,
        "verbnet_groups": groups,
        "cap": cap,
        "runs": runs,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print_success(
        f"Wrote {paths['design_f2']}; cluster: "
        f"sbatch --export=ALL,SUB=f2 --array=0-{len(runs) - 1}%2 exp_f/run_f.sh"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "config_f.yaml"
    )
    parser.add_argument("--force", action="store_true", help="rebuild the design")
    main(parser.parse_args())
