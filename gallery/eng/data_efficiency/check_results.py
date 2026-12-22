#!/usr/bin/env python3
"""Check that E-2's and F's analyses still give the reference tables.

Reruns the analysis scripts on the stored model runs, writes their tables to a
temporary folder and compares every cell with ``reference_tables/``. Run it
after changing ``shared/`` or an analysis script; nothing is retrained, and
``results/`` is not touched. Exits with status 1 if a table differs. After an
intended change, ``--update`` replaces the reference with the new tables.

Run from this directory: ``uv run python check_results.py``.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).parent
REFERENCE_DIR = BASE_DIR / "reference_tables"
# Allows for rounding differences between machines, not for changed results.
TOLERANCE = 1e-9
MAX_SHOWN = 10  # differing cells printed per table

# module, its config, the reference subfolder and the tables it writes
ANALYSES = [
    (
        "exp_e.e2.analyze_e2",
        "exp_e/e2/config_e2.yaml",
        "e2",
        ["agreement.csv", "frames.csv", "summary.csv"],
    ),
    (
        "exp_f.analyze_f1",
        "exp_f/config_f.yaml",
        "f1",
        ["f1_families.csv", "f1_frames.csv", "f1_runs.csv", "f1_summary.csv"],
    ),
    (
        "exp_f.analyze_f2",
        "exp_f/config_f.yaml",
        "f2",
        ["f2_runs.csv", "f2_summary.csv", "f2_verbs.csv"],
    ),
]


def start_analysis(module: str, config_path: str, out_dir: Path) -> subprocess.Popen:
    """Start one analysis with its tables redirected to ``out_dir``."""
    with open(BASE_DIR / config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    out_dir.mkdir()
    # An absolute path replaces the folder the script would join it to.
    config["paths"]["analysis_dir"] = str(out_dir)
    temp_config = out_dir / "config.yaml"
    temp_config.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    with open(out_dir / "log.txt", "w", encoding="utf-8") as log:
        return subprocess.Popen(
            [sys.executable, "-m", module, "--config", str(temp_config)],
            cwd=BASE_DIR,
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def same_value(old: str, new: str) -> bool:
    """Compare two cells: numbers within the tolerance, anything else exactly."""
    if old == new:
        return True
    try:
        return math.isclose(
            float(old), float(new), rel_tol=TOLERANCE, abs_tol=TOLERANCE
        )
    except ValueError:
        return False


def compare_tables(reference: Path, current: Path) -> list[str]:
    """Return one line per difference between two CSV tables."""
    with open(reference, encoding="utf-8", newline="") as handle:
        old = list(csv.reader(handle))
    with open(current, encoding="utf-8", newline="") as handle:
        new = list(csv.reader(handle))
    if old[0] != new[0]:
        return [f"columns changed: {old[0]} -> {new[0]}"]
    if len(old) != len(new):
        return [f"{len(old) - 1} rows -> {len(new) - 1} rows"]
    return [
        f"line {line} ({old_row[0]}), {column}: {a} -> {b}"
        for line, (old_row, new_row) in enumerate(
            zip(old[1:], new[1:], strict=True), start=2
        )
        for column, a, b in zip(old[0], old_row, new_row, strict=True)
        if not same_value(a, b)
    ]


def main() -> None:
    """Rerun the analyses, then compare with or replace the reference."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--update", action="store_true", help="replace the reference tables"
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temp:
        print("Rerunning the E-2, F-1 and F-2 analyses...", flush=True)
        jobs = [
            (name, tables, start_analysis(module, config, Path(temp) / name))
            for module, config, name, tables in ANALYSES
        ]
        failed = False
        for name, tables, process in jobs:
            out_dir = Path(temp) / name
            code = process.wait()
            missing = [t for t in tables if not (out_dir / t).exists()]
            if code or missing:
                failed = True
                print(f"FAILED {name}: exit status {code}, missing {missing}")
                print((out_dir / "log.txt").read_text(encoding="utf-8")[-2000:])
        if failed:
            sys.exit(1)

        for name, tables, _ in jobs:
            for table in tables:
                reference = REFERENCE_DIR / name / table
                current = Path(temp) / name / table
                if args.update:
                    reference.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(current, reference)
                    print(f"updated {name}/{table}")
                    continue
                if not reference.exists():
                    failed = True
                    print(f"FAILED {name}/{table}: no reference table")
                    continue
                differences = compare_tables(reference, current)
                if not differences:
                    print(f"same    {name}/{table}")
                    continue
                failed = True
                print(f"CHANGED {name}/{table}: {len(differences)} differences")
                for difference in differences[:MAX_SHOWN]:
                    print(f"  {difference}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
