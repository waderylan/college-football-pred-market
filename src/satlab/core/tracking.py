"""Local experiment attempt events. Run manifests remain authoritative."""

import json
import sqlite3
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import polars as pl

from satlab.core.artifacts import read_run
from satlab.core.contracts import ContractError
from satlab.core.metrics import evaluate
from satlab.core.store import canonical_json, key_string


@dataclass
class Attempt:
    attempt_id: str
    run_id: str | None = None
    result: dict | None = None

    def succeed(self, run_id: str | None = None, result: dict | None = None) -> None:
        self.run_id = run_id
        self.result = result


class Tracker:
    def __init__(self, home: Path):
        self.path = Path(home) / "tracking.sqlite3"
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ContractError("tracking_storage", "attempts", 4) from exc
        with self._transaction() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS attempts (
                    attempt_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'failed')),
                    context TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    run_id TEXT,
                    result TEXT,
                    error TEXT
                )
                """
            )

    @contextmanager
    def _transaction(self):
        try:
            with closing(sqlite3.connect(self.path)) as connection, connection:
                connection.row_factory = sqlite3.Row
                yield connection
        except sqlite3.Error as exc:
            raise ContractError("tracking_storage", "attempts", 4) from exc

    @contextmanager
    def attempt(self, experiment_id: str, *, context: dict | None = None):
        experiment_id = key_string(experiment_id, "experiment_id")
        attempt = Attempt(uuid4().hex)
        with self._transaction() as connection:
            connection.execute(
                """
                INSERT INTO attempts (attempt_id, experiment_id, status, context, started_at)
                VALUES (?, ?, 'running', ?, ?)
                """,
                (
                    attempt.attempt_id,
                    experiment_id,
                    canonical_json(context or {}),
                    _now(),
                ),
            )
        # Commit the running event before fitting so a second process can inspect it.
        try:
            yield attempt
            result = (
                canonical_json(attempt.result) if attempt.result is not None else None
            )
        except BaseException as exc:
            error = exc.code if isinstance(exc, ContractError) else type(exc).__name__
            self._finish(attempt.attempt_id, "failed", error=error)
            raise
        else:
            self._finish(attempt.attempt_id, "succeeded", attempt.run_id, result)

    def _finish(self, attempt_id, status, run_id=None, result=None, error=None):
        with self._transaction() as connection:
            connection.execute(
                """
                UPDATE attempts SET status = ?, finished_at = ?, run_id = ?, result = ?, error = ?
                WHERE attempt_id = ? AND status = 'running'
                """,
                (status, _now(), run_id, result, error, attempt_id),
            )

    def attempts(self, experiment_id: str | None = None) -> list[dict]:
        with self._transaction() as connection:
            rows = connection.execute(
                """
                SELECT * FROM attempts WHERE (? IS NULL OR experiment_id = ?)
                ORDER BY started_at, attempt_id
                """,
                (experiment_id, experiment_id),
            ).fetchall()
        return [
            {
                **dict(row),
                "context": json.loads(row["context"]),
                "result": json.loads(row["result"])
                if row["result"] is not None
                else None,
            }
            for row in rows
        ]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def compare_runs(home: Path, run_a: str, run_b: str) -> dict:
    """Pair every model from A with every model from B on a checked cohort."""
    labels_a, models_a, scores_a = _comparison_data(home, run_a)
    labels_b, models_b, scores_b = _comparison_data(home, run_b)
    if not labels_a or not labels_b:
        raise ContractError("empty_evaluation", "compare", 3)
    for field in ("task", "horizon"):
        if {row[field] for row in labels_a} != {row[field] for row in labels_b}:
            raise ContractError("incompatible_runs", field)
    groups_a = {(row["fold_id"], row["row_id"]): row["group_id"] for row in labels_a}
    groups_b = {(row["fold_id"], row["row_id"]): row["group_id"] for row in labels_b}
    if groups_a.keys() == groups_b.keys() and groups_a != groups_b:
        raise ContractError("incompatible_runs", "group_id")
    if labels_a != labels_b:
        raise ContractError("incompatible_runs", "evaluation_labels")
    metric = scores_a["metric"]
    if metric != scores_b["metric"]:
        raise ContractError("incompatible_runs", "metric")
    return {
        "run_a": run_a,
        "run_b": run_b,
        "metric": metric,
        "primary_a": scores_a["primary"],
        "primary_b": scores_b["primary"],
        "paired": [
            {
                "model_a": model_a,
                "model_b": model_b,
                **evaluate(
                    labels_a, predictions_a, metric=metric, challenger=predictions_b
                )["paired"],
            }
            for model_a, predictions_a in sorted(models_a.items())
            for model_b, predictions_b in sorted(models_b.items())
        ],
    }


def _comparison_data(home: Path, run_id: str):
    _, scores = read_run(home, run_id)
    directory = Path(home) / "runs" / run_id
    try:
        labels = (
            pl.read_parquet(directory / "folds.parquet")
            .filter(pl.col("table") == "evaluation")
            .sort("fold_id", "row_id")
            .to_dicts()
        )
        predictions = pl.read_parquet(directory / "predictions.parquet").to_dicts()
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise ContractError("invalid_run", run_id, 4) from exc
    models = defaultdict(list)
    for row in predictions:
        models[row["model_id"]].append(row)
    if not models or set(models) != set(scores["primary"]):
        raise ContractError("invalid_run", run_id, 4)
    return labels, models, scores
