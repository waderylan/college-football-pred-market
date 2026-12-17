"""Independent signal, temporal isolation and failed-attempt recovery checks."""

import json
import subprocess
import sys
from base64 import b64decode
from datetime import UTC, datetime, timedelta
from itertools import product
from pathlib import Path

import polars as pl
import pytest

from satlab.core.config import ExperimentConfig
from satlab.core.contracts import ContractError
from satlab.core.features import FeatureInputs, FeatureSpec
from satlab.core.store import write_snapshot
from satlab.models.estimators import fit_model

ROOT = Path(__file__).resolve().parents[2]
FIRST = datetime(2025, 9, 1, tzinfo=UTC)
BLOCK = timedelta(days=7)


def signal(decision, facts, upstream):
    return {"x": float(decision["signal"])}


def distractor(decision, facts, upstream):
    return {"z": float(decision["distractor"])}


FEATURES = {
    name: FeatureSpec(
        name, "1", FeatureInputs({name: int}, {}), {column: float}, compute
    )
    for name, column, compute in (
        ("signal", "x", signal),
        ("distractor", "z", distractor),
    )
}


def first_row(week):
    return f"w{week}-00"


def make_snapshot(home, *, train_weeks=3, flat=False, offset=0, late=False):
    rows = []
    for week in range(train_weeks + 1):
        for index, (x, z) in enumerate(list(product((-1, 1), repeat=2)) * 4):
            at = FIRST + week * BLOCK + timedelta(minutes=index)
            y = 3 * x
            if week < train_weeks and flat:
                y = 0
            if week == train_weeks:
                y += offset
            cutoff = FIRST + (train_weeks - 1) * BLOCK
            ready = cutoff if late and week == index == 0 else at + timedelta(hours=1)
            rows.append(
                {
                    "source": "study.fixture",
                    "key": f"w{week}-{index:02}",
                    "revision": 0,
                    "event_at": at,
                    "received_at": ready,
                    "ready_at": ready,
                    "payload": {"target": y, "signal": x, "distractor": z},
                    "provenance": "synthetic",
                }
            )
    return write_snapshot(home, rows)


def dataset(snapshot, horizon):
    decisions, labels = [], []
    for fact in snapshot.facts:
        row_id = fact["key"]
        decisions.append(
            {
                "row_id": row_id,
                "group_id": row_id,
                "subject_id": row_id,
                "decision_at": fact["event_at"],
                "horizon": horizon,
                "task": "study_margin",
                "provenance": "synthetic",
                **{k: fact["payload"][k] for k in ("signal", "distractor")},
            }
        )
        labels.append(
            {
                "row_id": row_id,
                "target": fact["payload"]["target"],
                "label_available_at": fact["known_at"],
                "revision": fact["revision"],
                "provenance": "synthetic",
            }
        )
    return {"decisions": decisions, "labels": labels}


def experiment(*, train_weeks, tree=False):
    start = FIRST + train_weeks * BLOCK
    models = [
        {"id": "mean", "estimator": "mean"},
        {"id": "full", "estimator": "ridge", "alpha": 0.1},
    ]
    if tree:
        models.append({"id": "tree", "estimator": "catboost"})
    return ExperimentConfig(
        version=1,
        experiment="study",
        variant="001",
        domain="invented",
        task="study_margin",
        minutes_before=90,
        features=["signal", "distractor"],
        models=models,
        metric="mae",
        baseline="mean",
        windows=[[start.isoformat(), (start + BLOCK).isoformat()]],
        score_as_of=(start + BLOCK).isoformat(),
    )


def run(
    home,
    snapshot,
    *,
    train_weeks=3,
    grid=(0.1,),
    budget=None,
    tree=False,
    factory=fit_model,
):
    from satlab.core.studies import StudySpec, run_study

    return run_study(
        home,
        snapshot,
        experiment(train_weeks=train_weeks, tree=tree),
        study=StudySpec(
            "full",
            ("signal", "distractor"),
            {"alpha": grid},
            len(grid) if budget is None else budget,
        ),
        dataset_builder=dataset,
        feature_registry=FEATURES,
        estimator_factory=factory,
        lock_path=ROOT / "uv.lock",
    )


def fold(result):
    (report,) = result["study"]["folds"].values()
    return report


def test_ablation_finds_signal(tmp_path):
    snapshot = make_snapshot(tmp_path)
    result = run(tmp_path, snapshot, tree=True)
    ablations = result["study"]["ablations"]
    outcomes = {
        fact["key"]: fact["payload"]
        for fact in snapshot.facts
        if fact["key"].startswith("w3-")
    }
    full = {}
    deltas = {}
    for name, report in ablations.items():
        assert set(report["matched_ids"]) == outcomes.keys()
        differences = []
        for row in report["rows"]:
            key = row["row_id"]
            event = outcomes[key]
            expected = event["target"]
            # With balanced signs, orthogonal columns and 48 training examples,
            # ridge shrinks the one signal coefficient by 48 / (48 + 0.1).
            assert row["full_prediction"] == pytest.approx(expected * 48 / 48.1)
            assert row["ablated_prediction"] == pytest.approx(
                0 if name == "signal" else row["full_prediction"], abs=1e-8
            )
            assert row["group_id"] == key
            assert row["full_loss"] == pytest.approx(
                abs(row["full_prediction"] - expected)
            )
            assert row["ablated_loss"] == pytest.approx(
                abs(row["ablated_prediction"] - expected)
            )
            differences.append(row["ablated_loss"] - row["full_loss"])
            full[key] = row["full_prediction"]
        deltas[name] = sum(differences) / len(differences)
        assert report["delta"] == pytest.approx(deltas[name])
        assert report["interval"] == pytest.approx([deltas[name]] * 2, abs=1e-8)
    assert deltas["signal"] > 2
    assert abs(deltas["distractor"]) < 1e-8
    placebo = result["study"]["placebo"]
    assert set(placebo["matched_ids"]) == outcomes.keys()
    assert all(row["full_prediction"] == full[row["row_id"]] for row in placebo["rows"])
    assert placebo["group"] == "signal"
    assert placebo["delta"] > 1

    # Load the native tree model independently and reproduce its recorded values.
    from catboost import CatBoostRegressor

    directory = tmp_path / "runs" / result["run_id"]
    fitted = json.loads((directory / "fitted.json").read_text(encoding="utf-8"))
    (state,) = fitted["models"]["tree"].values()
    native = tmp_path / "test.cbm"
    native.write_bytes(b64decode(state["native_base64"], validate=True))
    loaded = CatBoostRegressor().load_model(str(native), format="cbm")
    assert loaded.tree_count_ == 50
    predictions = (
        pl.read_parquet(directory / "predictions.parquet")
        .filter(pl.col("model_id") == "tree")
        .to_dicts()
    )
    matrix = [
        [
            outcomes[row["row_id"]][{"x": "signal", "z": "distractor"}[col]]
            for col in state["columns"]
        ]
        for row in predictions
    ]
    tree_values = [row["prediction"] for row in predictions]
    assert max(tree_values) - min(tree_values) > 2
    assert tree_values == pytest.approx(
        loaded.predict(matrix, thread_count=1), abs=1e-10
    )


def test_inner_search_isolation(tmp_path):
    snapshots = [
        make_snapshot(tmp_path, flat=True, late=True, offset=offset)
        for offset in (0, 10)
    ]
    first, changed = [run(tmp_path, snap, grid=(1.0, 0.1, 10.0)) for snap in snapshots]
    a, b = fold(first), fold(changed)
    assert a["chosen_parameters"] == b["chosen_parameters"] == {"alpha": 10}
    assert a["trials"] == b["trials"]
    assert [trial["parameters"]["alpha"] for trial in a["trials"]] == [0.1, 1, 10]
    assert {trial["loss"] for trial in a["trials"]} == {0}
    assert len(a["trials"]) == 3
    assert set(a["inner_validation_ids"]) == {f"w2-{i:02}" for i in range(16)}
    assert set(a["inner_train_ids"]) == {
        f"w{week}-{i:02}" for week in range(2) for i in range(16)
    } - {first_row(0)}
    assert first["primary"]["full"] == 3
    assert changed["primary"]["full"] == 10

    small = make_snapshot(tmp_path, train_weeks=1)
    sparse = fold(run(tmp_path, small, train_weeks=1, grid=(10.0, 1.0)))
    assert sparse["status"] == "insufficient_inner_history"
    assert sparse["chosen_parameters"] == {"alpha": 0.1}
    assert sparse["trials"] == []
    with pytest.raises(ContractError) as budget:
        run(tmp_path, snapshots[0], grid=(0.1, 1.0), budget=1)
    assert budget.value.code == "study_budget_exceeded"


def reopen_attempts(home):
    script = (
        "import json,sys; from pathlib import Path; "
        "from satlab.core.tracking import Tracker; "
        "print(json.dumps(Tracker(Path(sys.argv[1])).attempts()))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(home)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return json.loads(proc.stdout)


def test_trial_recovery(tmp_path):
    from satlab.core.tracking import compare_runs

    original = make_snapshot(tmp_path, train_weeks=1)
    completed = run(tmp_path, original, train_weeks=1)
    scores_path = tmp_path / "runs" / completed["run_id"] / "scores.json"
    stored_scores = scores_path.read_bytes()
    altered = make_snapshot(tmp_path, train_weeks=1, offset=6)

    def malformed_fit(estimator, X, y, **parameters):
        targets = [float("nan"), *list(y)[1:]] if estimator == "ridge" else y
        return fit_model(estimator, X, targets, **parameters)

    with pytest.raises(ContractError) as failed:
        run(tmp_path, altered, train_weeks=1, factory=malformed_fit)
    assert failed.value.code == "invalid_number"
    attempts = reopen_attempts(tmp_path)
    failures = [
        row
        for row in attempts
        if row["status"] == "failed" and row["context"]["kind"] == "outer_fit"
    ]
    assert len(failures) == 1, [(row["status"], row["context"]) for row in attempts]
    (failed_fit,) = failures
    assert failed_fit["error"] == "invalid_number"
    assert failed_fit["context"]["fold_id"] == "fold-01"
    assert failed_fit["context"]["model_id"] == "full"
    assert failed_fit["run_id"] is None
    assert failed_fit["finished_at"] is not None

    recovered = run(tmp_path, altered, train_weeks=1)
    after = reopen_attempts(tmp_path)
    assert failed_fit in after
    assert recovered["run_id"] != completed["run_id"]
    assert recovered["primary"]["full"] > completed["primary"]["full"]
    matching = [row for row in after if row["run_id"] == recovered["run_id"]]
    assert any(row["status"] == "succeeded" for row in matching)
    assert scores_path.read_bytes() == stored_scores
    self_comparison = compare_runs(tmp_path, completed["run_id"], completed["run_id"])
    perfect_parity = next(
        row
        for row in self_comparison["paired"]
        if row["model_a"] == row["model_b"] == "full"
    )
    assert perfect_parity["improvement"] == 0
    assert set(perfect_parity["matched_ids"]) == {f"w1-{i:02}" for i in range(16)}
    with pytest.raises(ContractError) as mismatch:
        compare_runs(tmp_path, completed["run_id"], recovered["run_id"])
    assert (mismatch.value.code, mismatch.value.key) == (
        "incompatible_runs",
        "evaluation_labels",
    )
