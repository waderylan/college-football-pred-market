import csv
import json
import math
import os
import random
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from satlab.core.contracts import ContractError

START = datetime(2025, 9, 15, tzinfo=UTC)
END = START + timedelta(days=7)
SCORE_AT = END + timedelta(hours=1)


def decision(row_id, group_id, when, horizon=90):
    return {
        "row_id": row_id,
        "group_id": group_id,
        "decision_at": when,
        "horizon": horizon,
        "task": "pregame_margin",
    }


def label(row_id, target, ready, revision=0):
    return {
        "row_id": row_id,
        "target": target,
        "label_available_at": ready,
        "revision": revision,
    }


def fold_values(partition):
    return {
        row["row_id"]: (row["group_id"], row["label_revision"], row["target"])
        for row in partition
    }


def check_split_cli(tmp_path):
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            sys.executable,
            str(root / "fixtures/cfb/generate.py"),
            "--out",
            str(tmp_path),
        ],
        check=True,
    )
    home = dict(os.environ, SATLAB_HOME=str(tmp_path / "home"))

    def run(*args):
        result = subprocess.run(
            ["satlab", *args],
            cwd=tmp_path,
            env=home,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert result.returncode == 0, (result.stdout, result.stderr)
        return json.loads(result.stdout)

    imported = run(
        "cfb",
        "import",
        "--plays",
        "plays.parquet",
        "--schedule",
        "schedule.csv",
        "--outcomes",
        "outcomes.csv",
        "--aliases",
        "aliases.csv",
    )
    config = root / "configs/windows.json"
    args = ("split", "--id", imported["snapshot_id"], "--windows", str(config))
    result = run(*args)
    assert result["snapshot_id"] == imported["snapshot_id"]
    assert run(*args) == result
    with (tmp_path / "schedule.csv").open(encoding="utf-8", newline="") as file:
        times = {
            row["game_id"]: datetime.fromisoformat(row["kickoff_at"])
            - timedelta(minutes=90)
            for row in csv.DictReader(file)
        }
    for window in json.loads(config.read_text(encoding="utf-8"))["windows"]:
        fold = window["fold_id"]
        start = datetime.fromisoformat(window["start"])
        end = datetime.fromisoformat(window["end"])
        for part, expected in [
            ("train", {game for game, at in times.items() if at < start}),
            ("evaluation", {game for game, at in times.items() if start <= at < end}),
        ]:
            rows = [row for row in result[part] if row["fold_id"] == fold]
            assert {row["group_id"] for row in rows} == expected
            assert all(row["label_revision"] == 0 for row in rows)


def test_group_embargo(tmp_path):
    from satlab.core.splits import build_folds

    just_before = START - timedelta(microseconds=1)
    decisions = [
        decision("train", "earlier", START - timedelta(days=7)),
        decision("late", "delayed", START - timedelta(days=1)),
        decision("cross-early", "split", just_before, 1440),
        decision("cross-start", "split", START),
        decision("partial-known", "partial", START - timedelta(days=3)),
        decision("partial-unknown", "partial", START - timedelta(days=3), 30),
        decision("test", "eval", START),
        decision("pending", "pending", START + timedelta(days=1)),
        decision("test-end", "following", END),
    ]
    labels = [
        label("train", 7, START - timedelta(days=6)),
        label("train", 70, START + timedelta(seconds=1), 1),
        label("late", 9, START),
        label("cross-early", 2, just_before),
        label("cross-start", 2, START + timedelta(hours=1)),
        label("partial-known", 11, just_before),
        label("test", 14, START + timedelta(hours=4)),
        label("test", -14, SCORE_AT, 4),
        label("test", 100, SCORE_AT + timedelta(microseconds=1), 5),
        label("pending", 21, SCORE_AT + timedelta(microseconds=1)),
    ]
    windows = [{"fold_id": "one", "start": START, "end": END}]
    result = build_folds(decisions, labels, windows, SCORE_AT)
    assert fold_values(result["train"]) == {"train": ("earlier", 0, 7)}
    assert fold_values(result["evaluation"]) == {
        "test": ("eval", 4, -14),
        "pending": ("pending", None, None),
    }
    assert {row["row_id"]: row["status"] for row in result["evaluation"]} == {
        "test": "resolved",
        "pending": "unresolved",
    }
    assert {row["row_id"]: row["reason"] for row in result["exclusions"]} == {
        "cross-early": "cross_boundary",
        "cross-start": "cross_boundary",
        "late": "label_unavailable",
        "partial-known": "label_unavailable",
        "partial-unknown": "label_unavailable",
        "test-end": "outside_window",
    }
    for table in ("train", "evaluation", "exclusions"):
        assert all(
            (row["fold_id"], row["cutoff"]) == ("one", START) for row in result[table]
        )

    earlier_label = [
        dict(row, label_available_at=just_before) if row["row_id"] == "late" else row
        for row in labels
    ]
    moved = build_folds(
        list(reversed(decisions)), earlier_label[::-1], windows, SCORE_AT
    )
    assert fold_values(moved["train"]) == {
        "train": ("earlier", 0, 7),
        "late": ("delayed", 0, 9),
    }
    assert moved["evaluation"] == result["evaluation"]

    with pytest.raises(ContractError) as overlap:
        build_folds(
            decisions,
            labels,
            [
                *windows,
                {"fold_id": "two", "start": END - timedelta(days=1), "end": SCORE_AT},
            ],
            SCORE_AT,
        )
    assert overlap.value.status == 2
    with pytest.raises(ContractError) as empty:
        build_folds(
            decisions,
            [row for row in labels if row["row_id"] != "train"],
            windows,
            SCORE_AT,
        )
    assert empty.value.status == 3
    check_split_cli(tmp_path)


def quadratic_crps(truth, draws):
    sample_error = sum(abs(draw - truth) for draw in draws) / len(draws)
    pair_error = sum(abs(a - b) for a in draws for b in draws) / (len(draws) ** 2)
    return sample_error - pair_error / 2


def test_scoring_oracles():
    from satlab.core.metrics import brier, crps, evaluate, log_loss

    actual, probabilities = [1, 0], [0.8, 0.25]
    assert brier(actual, probabilities) == pytest.approx(0.05125)
    assert log_loss(actual, probabilities) == pytest.approx(-math.log(0.6) / 2)
    assert brier([1, 0], [0.0, 1.0]) == 1
    endpoint_loss = -(math.log(1e-12) + math.log(1 - (1 - 1e-12))) / 2
    assert log_loss([1, 0], [0.0, 1.0]) == pytest.approx(endpoint_loss)
    assert crps(1, [0, 2]) == 0.5
    assert crps(1, [4]) == 3
    rng = random.Random(42)
    for count in range(1, 41):
        draws = [rng.randrange(-8, 11) / 2 for _ in range(count)]
        truth = rng.randrange(-8, 11) / 3
        assert crps(truth, draws) == pytest.approx(
            quadratic_crps(truth, draws), abs=1e-12
        )

    labels = [
        {"row_id": "a", "group_id": "one", "target": 1},
        {"row_id": "b", "group_id": "two", "target": 0},
    ]
    predictions = [
        {"row_id": "b", "prediction": 0.25},
        {"row_id": "a", "prediction": 0.8},
    ]
    keyed = evaluate(labels, predictions, metric="brier")["baseline"]
    assert keyed["loss"] == pytest.approx(0.05125)
    assert set(keyed["scored_ids"]) == {"a", "b"}

    for invalid in (1.1, -0.1, float("nan")):
        with pytest.raises(ContractError) as error:
            evaluate(
                labels,
                [predictions[0], dict(predictions[1], prediction=invalid)],
                metric="log_loss",
            )
        assert error.value.code == "invalid_probability"
    with pytest.raises(ContractError) as missing:
        evaluate(labels, predictions[:1], metric="brier")
    assert missing.value.code == "missing_prediction"
    with pytest.raises(ContractError) as mismatch:
        evaluate(
            labels, [predictions[0], dict(predictions[1], target=0)], metric="brier"
        )
    assert mismatch.value.code == "target_mismatch"
    with pytest.raises(ContractError):
        evaluate(labels, [*predictions, predictions[0]], metric="brier")

    unresolved = [
        *labels,
        {"row_id": "waiting", "group_id": "three", "target": None},
    ]
    held = evaluate(
        unresolved,
        [*predictions, {"row_id": "waiting", "prediction": 0.99}],
        metric="brier",
    )["baseline"]
    assert held["loss"] == keyed["loss"]
    assert held["coverage"]["row_fraction"] == 2 / 3
    assert held["exclusions"] == {"unresolved": 1}


def test_paired_group_weight():
    from satlab.core.metrics import evaluate

    ids_a = [f"a-{i:03}" for i in range(100)]
    labels = [{"row_id": row_id, "group_id": "A", "target": 0} for row_id in ids_a]
    labels.append({"row_id": "b", "group_id": "B", "target": 10})
    baseline = [{"row_id": row["row_id"], "prediction": 0} for row in reversed(labels)]
    absent_b = [
        {"row_id": "b", "status": "abstain", "reason": "no_features"},
        *baseline[1:],
    ]
    partial = evaluate(labels, baseline, metric="mae", challenger=absent_b)
    assert partial["baseline"]["loss"] == 5
    assert partial["challenger"]["loss"] == 0
    assert partial["challenger"]["exclusions"] == {"no_features": 1}
    paired = partial["paired"]
    assert (
        set(paired["matched_ids"])
        == set(ids_a)
        == set(partial["challenger"]["scored_ids"])
    )
    assert (
        paired["baseline_loss"],
        paired["challenger_loss"],
        paired["improvement"],
    ) == (0, 0, 0)
    assert paired["coverage"] == {
        "eligible_rows": 101,
        "scored_rows": 100,
        "eligible_groups": 2,
        "scored_groups": 1,
        "row_fraction": 100 / 101,
        "group_fraction": 0.5,
    }
    assert paired["interval"] is None
    assert paired["interval_status"] == "insufficient_groups"
    assert paired["exclusions"] == {"challenger_abstain": 1}

    complete = evaluate(labels, baseline, metric="mae", challenger=baseline[::-1])[
        "paired"
    ]
    assert set(complete["matched_ids"]) == {*ids_a, "b"}
    assert complete["improvement"] == 0
    assert complete["interval"] == [0, 0]

    perfect = [dict(baseline[0], prediction=10), *baseline[1:]]
    improved = evaluate(labels, baseline, metric="mae", challenger=perfect)["paired"]
    assert improved["improvement"] == 5
    # With two groups, bootstrap means lie in {0, 5, 10} with weights 1:2:1.
    assert improved["interval"] == [0, 10]
    same_week = evaluate(
        labels,
        baseline,
        metric="mae",
        challenger=perfect,
        blocks={"A": "week-1", "B": "week-1"},
    )["paired"]
    assert same_week["improvement"] == 5
    assert same_week["interval"] is None
    assert same_week["interval_status"] == "insufficient_blocks"
