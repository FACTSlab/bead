"""Tests of the results check's table comparison."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from check_results import compare_tables  # noqa: E402

TABLE = "measure,estimate,ci_low\nmean_seen,0.668370329258,\n"


def _compare(tmp_path: Path, new: str) -> list[str]:
    (tmp_path / "old.csv").write_text(TABLE)
    (tmp_path / "new.csv").write_text(new)
    return compare_tables(tmp_path / "old.csv", tmp_path / "new.csv")


def test_rounding_noise_is_not_a_change(tmp_path: Path) -> None:
    """Differences below the tolerance pass."""
    assert _compare(tmp_path, TABLE.replace("329258", "3292580001")) == []


def test_changes_are_reported(tmp_path: Path) -> None:
    """A changed number, a filled cell, a renamed column and a new row all show."""
    changed = _compare(tmp_path, TABLE.replace("0.6683", "0.6684"))
    assert len(changed) == 1
    assert "mean_seen" in changed[0]
    assert len(_compare(tmp_path, TABLE.replace("258,\n", "258,0.1\n"))) == 1
    assert _compare(tmp_path, TABLE.replace("ci_low", "ci_high"))
    assert _compare(tmp_path, TABLE + "mean_unseen,0.6,\n")
