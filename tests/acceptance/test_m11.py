"""End-to-end checks of immutable forecasts, registry replay and monitoring."""

import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from satlab.core.contracts import ContractError
from satlab.core.store import read_snapshot, write_snapshot

ROOT = Path(__file__).resolve().parents[2]
GAME = "week-03-1"
FOLD = "fold-01"


def process(home, args, *, expected=0):
    completed = subprocess.run(
        [sys.executable, *map(str, args)],
        cwd=ROOT,
        env=dict(os.environ, SATLAB_HOME=str(home)),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert completed.returncode == expected, (completed.stdout, completed.stderr)
    return json.loads(completed.stdout)


def cli(home, *args, expected=0):
    return process(home, ["-m", "satlab.cli", *args], expected=expected)


@pytest.fixture(scope="module")
def season(tmp_path_factory):
    home = tmp_path_factory.mktemp("m11-source")
    inputs = home / "inputs"
    subprocess.run(
        [sys.executable, str(ROOT / "fixtures/cfb/generate.py"), "--out", str(inputs)],
        check=True,
    )
    imported = cli(
        home,
        "cfb",
        "import",
        "--plays",
        inputs / "plays.parquet",
        "--schedule",
        inputs / "schedule.csv",
        "--outcomes",
        inputs / "outcomes.csv",
        "--aliases",
        inputs / "aliases.csv",
    )
    snapshot_id = imported["snapshot_id"]
    runs = {
        task: cli(home, "run", f"configs/cfb_{task}.yaml", "--snapshot", snapshot_id)[
            "run_id"
        ]
        for task in ("margin", "win")
    }
    return home, snapshot_id, runs


@pytest.fixture
def fitted_home(season, tmp_path):
    source, snapshot, runs = season
    home = tmp_path / "home"
    shutil.copytree(source, home)
    return home, snapshot, runs


def original_prediction(home, run_id, model, group=GAME, fold=FOLD):
    (row,) = (
        pl.read_parquet(home / "runs" / run_id / "predictions.parquet")
        .filter(
            (pl.col("group_id") == group)
            & (pl.col("model_id") == model)
            & (pl.col("fold_id") == fold)
        )
        .to_dicts()
    )
    return row


def register(home, run_id, model, alias, fold=FOLD):
    return cli(
        home, "register", run_id, "--model", model, "--fold", fold, "--alias", alias
    )


def issue(home, alias, snapshot, when, *, expected=0):
    return cli(
        home,
        "predict",
        "--alias",
        alias,
        "--snapshot",
        snapshot,
        "--at",
        when.isoformat(),
        expected=expected,
    )


def test_reload_parity(fitted_home):
    home, snapshot, runs = fitted_home
    versions = {}
    held_out = {}
    for task, model in (("margin", "combined"), ("win", "logistic")):
        registration = register(home, runs[task], model, task)
        versions[task] = registration["version_id"]
        held_out[task] = original_prediction(home, runs[task], model)
    register(home, runs["margin"], "combined", "future", fold="fold-02")
    (home / "runs").rename(home / "unavailable-runs")

    for task, expected in held_out.items():
        replay = issue(home, task, snapshot, expected["decision_at"])
        (row,) = replay["forecasts"]
        assert (row["version_id"], row["row_id"]) == (
            versions[task],
            expected["row_id"],
        )
        assert row["prediction"] == pytest.approx(
            expected["prediction"], abs=1e-10, rel=0
        )

    script = """
import json
from os import environ
from pathlib import Path
from satlab.core.contracts import ContractError
from satlab.core.model import FeatureMatrix
from satlab.core.registry import resolve_alias
fit = resolve_alias(Path(environ["SATLAB_HOME"]), "margin")
names = fit.manifest["columns"]
assert len(names) > 1
values = tuple(float(i) for i in range(len(names)))
ordered = FeatureMatrix(names, [values])
permuted = FeatureMatrix(names[::-1], [values[::-1]])
try:
    reordered = fit.fitted.predict(permuted)
except ContractError as error:
    print(json.dumps({"error": error.code}))
else:
    assert reordered == fit.fitted.predict(ordered)
    print(json.dumps({"reordered": True}))
"""
    swapped = process(home, ["-c", script])
    assert swapped in ({"error": "feature_order_mismatch"}, {"reordered": True})

    first = held_out["margin"]
    error = issue(home, "future", snapshot, first["decision_at"], expected=2)
    assert error["error"] == "future_trained_model"

    path = home / "models" / versions["margin"] / "state.json"
    weights = json.loads(path.read_text(encoding="utf-8"))
    weights["coefficients"][0] += 0.5
    path.write_text(json.dumps(weights), encoding="utf-8")
    error = issue(home, "margin", snapshot, first["decision_at"], expected=4)
    assert error["error"] == "model_checksum_mismatch"


def score_at(home, when, *, snapshot=None):
    args = ["score", "--as-of", when.isoformat()]
    if snapshot is not None:
        args.extend(("--snapshot", snapshot))
    return cli(home, *args)


def changed_result(home, snapshot, group):
    old = read_snapshot(home, snapshot)
    (label,) = [
        fact
        for fact in old.facts
        if (fact["source"], fact["key"]) == ("cfb.outcomes", group)
    ]
    updated_at = label["known_at"] + timedelta(days=1)
    payload = label["payload"]
    correction = {
        **label,
        "revision": label["revision"] + 1,
        "received_at": updated_at,
        "ready_at": updated_at,
        "raw_times": {
            name: raw
            for name, raw in label["raw_times"].items()
            if name not in ("received_at", "ready_at")
        },
        "payload": dict(payload, home_score=payload["home_score"] + 11),
    }
    new = write_snapshot(
        home,
        [*old.facts, correction],
        parser_version=old.manifest["parser_version"],
        parent_ids=(old.snapshot_id,),
    )
    return label, updated_at, new.snapshot_id


def test_shadow_settlement(fitted_home):
    home, snapshot, runs = fitted_home
    prior = register(home, runs["margin"], "elo_line", "shadow")["version_id"]
    result = original_prediction(home, runs["margin"], "elo_line")
    when = result["decision_at"]
    first = issue(home, "shadow", snapshot, when)["forecasts"]
    assert issue(home, "shadow", snapshot, when)["forecasts"] == first
    (original,) = first
    assert original["version_id"] == prior

    alternative = register(home, runs["margin"], "combined", "shadow")["version_id"]
    (challenger,) = issue(home, "shadow", snapshot, when)["forecasts"]
    assert prior != alternative == challenger["version_id"]
    assert challenger["row_id"] == original["row_id"] == result["row_id"]
    assert challenger["forecast_id"] != original["forecast_id"]
    assert challenger["prediction"] != pytest.approx(original["prediction"], abs=1e-10)

    label, corrected_at, revised_snapshot = changed_result(home, snapshot, GAME)
    ready = label["known_at"]
    target = label["payload"]["home_score"] - label["payload"]["away_score"]
    pending = score_at(home, ready - timedelta(microseconds=1))
    assert len(pending["scores"]) == 2
    assert all(
        row["status"] == "pending" and row["target"] is None and row["loss"] is None
        for row in pending["scores"]
    )

    resolved = score_at(home, ready)
    before_correction = score_at(
        home, corrected_at - timedelta(microseconds=1), snapshot=revised_snapshot
    )
    assert all(
        row["status"] == "resolved"
        and row["target"] == target
        and row["label_revision"] == label["revision"]
        for row in before_correction["scores"]
    )
    revised = score_at(home, corrected_at, snapshot=revised_snapshot)
    assert pending["score_id"] != resolved["score_id"] != revised["score_id"]
    assert score_at(home, ready) == resolved
    by_id = {row["forecast_id"]: row for row in (original, challenger)}
    for report, status, expected_target, revision, vintage in (
        (resolved, "resolved", target, label["revision"], snapshot),
        (revised, "revised", target + 11, label["revision"] + 1, revised_snapshot),
    ):
        assert {row["forecast_id"] for row in report["scores"]} == by_id.keys()
        for row in report["scores"]:
            forecast = by_id[row["forecast_id"]]
            assert (
                row["status"],
                row["target"],
                row["label_revision"],
                row["label_snapshot_id"],
            ) == (status, expected_target, revision, vintage)
            assert row["prediction"] == forecast["prediction"]
            assert row["loss"] == pytest.approx(
                abs(expected_target - forecast["prediction"])
            )

    persisted = score_at(home, corrected_at + timedelta(days=1))
    assert {row["forecast_id"] for row in persisted["scores"]} == by_id.keys()
    assert all(
        row["status"] == "revised"
        and row["target"] == target + 11
        and row["label_snapshot_id"] == revised_snapshot
        for row in persisted["scores"]
    )

    report = cli(home, "monitor", "--alias", "shadow")
    assert report["sample_count"] == 1
    assert report["abstention_rate"] == 0
    assert report["rolling"]["count"] == 1
    assert report["rolling"]["mae"] == pytest.approx(
        abs(challenger["prediction"] - (target + 11))
    )

    restored = cli(home, "rollback", "--alias", "shadow")
    assert restored["version_id"] == prior
    assert issue(home, "shadow", snapshot, when)["forecasts"] == first
    next_game = original_prediction(
        home, runs["margin"], "elo_line", group="week-04-1", fold="fold-02"
    )
    (next_forecast,) = issue(
        home, "shadow", revised_snapshot, next_game["decision_at"]
    )["forecasts"]
    assert (next_forecast["version_id"], next_forecast["row_id"]) == (
        prior,
        next_game["row_id"],
    )
    assert next_forecast["forecast_id"] not in by_id


def test_drift_and_pairing():
    from satlab.core.monitor import feature_drift, paired_performance, validate_stacking

    drift = feature_drift(
        {"signal": {"mean": 10, "std": 2}, "sparse": {"mean": 5, "std": 0}},
        [
            {"signal": 13, "sparse": None},
            {"signal": 15, "sparse": 5},
            {"signal": 13, "sparse": None},
            {"signal": 15, "sparse": 5},
        ],
    )
    assert drift["signal"]["normalized_shift"] == 2
    assert drift["signal"]["missing_fraction"] == 0
    assert drift["sparse"]["missing_fraction"] == 0.5
    assert drift["sparse"]["normalized_shift"] is None

    def forecast(key, group, predicted, target):
        return {
            "row_id": key,
            "group_id": group,
            "snapshot_id": "origin",
            "horizon": 90,
            "prediction": predicted,
            "target": target,
        }

    reference = [
        forecast("a1", "A", 2, 3),
        forecast("a2", "A", 5, 3),
        forecast("b", "B", 0, 4),
        forecast("pending", "C", 8, None),
    ]
    challenger = [
        forecast("b", "B", 2, 4),
        forecast("a1", "A", 3, 3),
        forecast("pending", "C", 7, None),
    ]
    paired = paired_performance(reference, challenger, kind="regression")
    assert set(paired["matched_ids"]) == {"a1", "b"}
    assert paired["coverage"]["eligible_rows"] == 4
    assert paired["coverage"]["scored_rows"] == 2
    assert (
        paired["baseline_loss"],
        paired["challenger_loss"],
        paired["improvement"],
    ) == (2.5, 1, 1.5)

    when = datetime(2025, 9, 20, 18, 30, tzinfo=UTC)
    clean = {
        "row_id": "a1",
        "group_id": "A",
        "decision_at": when,
        "training_cutoff": when - timedelta(days=1),
        "train_ids": ["train-row"],
        "train_group_ids": ["Train"],
    }
    assert validate_stacking([clean]) is None
    for tainted, code in [
        (dict(clean, train_ids=["a1"]), "in_sample_stacking"),
        (dict(clean, train_group_ids=["A"]), "in_sample_stacking"),
        (dict(clean, training_cutoff=when + timedelta(seconds=1)), "future_stacking"),
    ]:
        with pytest.raises(ContractError) as refused:
            validate_stacking([tainted])
        assert refused.value.code == code
        assert refused.value.key == "a1"
