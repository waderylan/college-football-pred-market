import json
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURE = (Path(__file__).parents[2] / "fixtures/baseline.csv").read_text(
    encoding="utf8"
)
CUTOFF = "2025-01-03T00:00:00Z"


def baseline(folder, rows=FIXTURE, cutoff=CUTOFF, status=0, installed=False):
    path = folder / "with spaces.csv"
    path.write_text(rows, encoding="utf8")
    cmd = ["satlab"] if installed else [sys.executable, "-m", "satlab.cli"]
    run = subprocess.run(
        [*cmd, "baseline", str(path), "--cutoff", cutoff],
        check=False,
        capture_output=True,
        cwd=folder,
        text=True,
        encoding="utf8",
    )
    assert run.returncode == status, (run.stdout, run.stderr)
    return json.loads(run.stdout)


def test_baseline_future_labels(tmp_path):
    expected = {
        "train_ids": ["a", "b"],
        "evaluation_ids": ["c", "d"],
        "mean": 4,
        "predictions": {"c": 4, "d": 4},
        "mae": 3,
        "exclusions": {},
    }
    assert baseline(tmp_path, installed=True) == expected
    changed = FIXTURE.replace(",9\n", ",19\n")
    assert baseline(tmp_path, changed) == dict(expected, mae=8)


def test_baseline_late_label(tmp_path):
    late = FIXTURE.replace("2025-01-02T13:00:00Z", CUTOFF)
    header, *records = late.splitlines()
    expected = {
        "train_ids": ["a"],
        "evaluation_ids": ["c", "d"],
        "mean": 2,
        "predictions": {"c": 2, "d": 2},
        "mae": 4,
        "exclusions": {"late_label": 1},
    }
    assert baseline(tmp_path, late) == expected
    assert baseline(tmp_path, "\n".join([header, *reversed(records)])) == expected


def test_baseline_invalid_input(tmp_path):
    for data, code, key in [
        (FIXTURE.replace("\nd,", "\nc,"), "duplicate_id", "c"),
        (FIXTURE.replace("12:00:00Z", "12:00:00"), "invalid_time", "a.decision_at"),
        (FIXTURE.replace(",9\n", ",NaN\n"), "invalid_number", "c.target"),
    ]:
        assert baseline(tmp_path, data, status=2) == {"error": code, "key": key}
    assert baseline(tmp_path, cutoff="2025-01-01T00:00:00Z", status=3) == {
        "error": "empty_training",
        "key": "cutoff",
    }
    assert baseline(tmp_path, cutoff="2025-01-05T00:00:00Z", status=3) == {
        "error": "empty_evaluation",
        "key": "cutoff",
    }


def test_baseline_at_cutoff(tmp_path):
    data = FIXTURE.replace("2025-01-03T12:00:00Z", "2025-01-02T17:00:00-07:00")
    assert baseline(tmp_path, data)["evaluation_ids"] == ["c", "d"]


def test_mae_lengths():
    from satlab.core.metrics import mae

    for a, p in [([], []), ([1], [1, 2]), ([1, 2], [1])]:
        with pytest.raises(ValueError):
            mae(a, p)
