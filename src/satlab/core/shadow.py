"""Issue immutable frozen forecasts and settle them against delayed labels."""

import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from pathlib import Path

from threadpoolctl import threadpool_limits

from satlab.core.artifacts import digest
from satlab.core.contracts import ContractError, finite
from satlab.core.features import _graph, _implementation, build_features
from satlab.core.metrics import brier, log_loss
from satlab.core.model import FeatureMatrix
from satlab.core.store import canonical_json, read_snapshot, timestamp


@contextmanager
def _ledger(home: Path, *, write=False):
    path = Path(home) / "shadow.sqlite3"
    if not write and not path.exists():
        yield None
        return
    try:
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as connection, connection:
            if write:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS forecasts (
                        forecast_id TEXT PRIMARY KEY,
                        version_id TEXT NOT NULL,
                        payload TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS score_vintages (
                        score_id TEXT PRIMARY KEY,
                        as_of TEXT NOT NULL,
                        payload TEXT NOT NULL
                    )
                    """
                )
            yield connection
    except (sqlite3.Error, OSError, json.JSONDecodeError) as exc:
        raise ContractError("shadow_storage", "shadow.sqlite3", 4) from exc


def read_forecasts(home: Path, version_id: str | None = None) -> list[dict]:
    with _ledger(home) as connection:
        if connection is None:
            return []
        rows = connection.execute(
            """
            SELECT payload FROM forecasts WHERE (? IS NULL OR version_id = ?)
            ORDER BY forecast_id
            """,
            (version_id, version_id),
        )
        return [json.loads(payload) for (payload,) in rows]


def read_scores(home: Path, as_of=None) -> list[dict]:
    """Return the latest eligible scored vintage per forecast."""
    at = (
        timestamp(as_of, "as_of").isoformat(timespec="microseconds")
        if as_of is not None
        else None
    )
    with _ledger(home) as connection:
        if connection is None:
            return []
        vintages = connection.execute(
            """
            SELECT payload FROM score_vintages WHERE (? IS NULL OR as_of <= ?)
            ORDER BY as_of DESC, rowid DESC
            """,
            (at, at),
        )
        latest = {}
        for (payload,) in vintages:
            for row in json.loads(payload)["scores"]:
                latest.setdefault(row["forecast_id"], row)
        return [latest[key] for key in sorted(latest)]


def _feature_specs(manifest, registry):
    specs = _graph(manifest["features"], registry)
    versions = {spec.name: spec.version for spec in specs}
    if manifest.get("feature_versions") != versions:
        raise ContractError("incompatible_feature_versions", "features", 4)
    implementation = manifest.get("feature_implementation")
    if _implementation(specs, None) != implementation:
        raise ContractError("incompatible_feature_implementation", "features", 4)
    outputs = {
        name: dtype.__name__ for spec in specs for name, dtype in spec.outputs.items()
    }
    if any(
        name not in outputs or outputs[name] != manifest["feature_schema"].get(name)
        for name in manifest["columns"]
    ):
        raise ContractError("incompatible_feature_schema", "columns", 4)


def issue_forecasts(
    home: Path,
    model,
    snapshot,
    at,
    *,
    alias: str,
    decision_builder,
    feature_registry,
) -> dict:
    """Run one frozen version for all decisions at the requested inference time."""
    at = timestamp(at, "at")
    manifest = model.manifest
    if timestamp(manifest["training_cutoff"], "training_cutoff") > at:
        raise ContractError("future_trained_model", model.version_id)
    _feature_specs(manifest, feature_registry)
    decisions = sorted(
        [
            row
            for row in decision_builder(snapshot, manifest["horizon"])
            if row["task"] == manifest["task"] and row["decision_at"] == at
        ],
        key=lambda row: row["row_id"],
    )
    if not decisions:
        raise ContractError("no_decisions_at_time", "at", 3)

    features = build_features(
        decisions,
        snapshot,
        manifest["features"],
        registry=feature_registry,
        cache_home=home,
        domain=manifest["domain"],
    )
    by_id = {row["row_id"]: row for row in features["rows"]}
    columns = manifest["columns"]
    matrix = FeatureMatrix(
        columns,
        [
            [by_id[row["row_id"]]["values"][column] for column in columns]
            for row in decisions
        ],
    )
    with threadpool_limits(limits=1):
        predictions = list(model.fitted.predict(matrix))
    if len(predictions) != len(decisions):
        raise ContractError("invalid_prediction_count", model.version_id, 4)
    records = []
    for row, values, value in zip(decisions, matrix.rows, predictions, strict=True):
        row_id, horizon = row["row_id"], row["horizon"]
        prediction = finite(value, row_id) if value is not None else None
        if (
            prediction is not None
            and manifest["metric"] in ("brier", "log_loss")
            and not 0 <= prediction <= 1
        ):
            raise ContractError("invalid_probability", row_id)
        records.append(
            {
                "forecast_id": digest(
                    [model.version_id, row_id, horizon, snapshot.snapshot_id]
                ),
                "version_id": model.version_id,
                "alias": alias,
                "model_id": manifest["model_id"],
                "run_id": manifest["run_id"],
                "fold_id": manifest["fold_id"],
                "domain": manifest["domain"],
                "metric": manifest["metric"],
                "row_id": row_id,
                "group_id": row["group_id"],
                "subject_id": row["subject_id"],
                "task": row["task"],
                "horizon": horizon,
                "snapshot_id": snapshot.snapshot_id,
                "decision_at": row["decision_at"],
                "inference_at": at,
                "prediction": prediction,
                "status": "ok" if prediction is not None else "abstain",
                "feature_id": features["feature_id"],
                "feature_values": dict(zip(columns, values, strict=True)),
                "input_known_at": by_id[row_id]["input_known_at"],
                "provenance": row.get("provenance"),
                "decision": row,
            }
        )
    return {
        "alias": alias,
        "version_id": model.version_id,
        "snapshot_id": snapshot.snapshot_id,
        "forecasts": _store_forecasts(home, records),
    }


def _store_forecasts(home, forecasts):
    with _ledger(home, write=True) as connection:
        result = []
        for row in forecasts:
            key = row["forecast_id"]
            connection.execute(
                "INSERT OR IGNORE INTO forecasts VALUES (?, ?, ?)",
                (key, row["version_id"], canonical_json(row)),
            )
            (payload,) = connection.execute(
                "SELECT payload FROM forecasts WHERE forecast_id = ?", (key,)
            ).fetchone()
            result.append(json.loads(payload))
        return result


def score_forecasts(
    home: Path, as_of, *, label_provider, snapshot_id=None, snapshot_domain=None
) -> dict:
    """Settle eligible issued forecasts using labels visible by the scoring time."""
    as_of = timestamp(as_of, "as_of")
    previous = {row["forecast_id"]: row for row in read_scores(home, as_of)}
    groups = defaultdict(list)
    for row in read_forecasts(home):
        if timestamp(row["inference_at"], "inference_at") > as_of:
            continue
        if snapshot_domain is not None and row["domain"] != snapshot_domain:
            continue
        prior = previous.get(row["forecast_id"])
        known_snapshot = (
            prior["label_snapshot_id"] if prior is not None else row["snapshot_id"]
        )
        key = (
            snapshot_id or known_snapshot,
            row["domain"],
            row["task"],
            row["horizon"],
        )
        groups[key].append(row)
    scores = []
    snapshots = {}
    for (label_snapshot_id, domain, task, horizon), forecasts in sorted(groups.items()):
        if label_snapshot_id not in snapshots:
            snapshots[label_snapshot_id] = read_snapshot(home, label_snapshot_id)
        label_snapshot = snapshots[label_snapshot_id]
        candidates = label_provider(
            label_snapshot, domain, task, horizon, forecasts, as_of
        )
        for forecast in forecasts:
            scores.append(
                _settle(
                    forecast,
                    candidates.get(forecast["row_id"], ()),
                    as_of,
                    label_snapshot_id,
                    previous.get(forecast["forecast_id"]),
                )
            )
    counts = Counter(row["status"] for row in scores)
    payload = {
        "as_of": as_of,
        "label_snapshot_id": snapshot_id,
        "counts": {
            state: counts[state]
            for state in ("pending", "resolved", "revised", "excluded")
        },
        "scores": sorted(scores, key=lambda row: row["forecast_id"]),
    }
    score_id = digest(payload)
    result = {"score_id": score_id, **payload}
    with _ledger(home, write=True) as connection:
        connection.execute(
            "INSERT OR IGNORE INTO score_vintages VALUES (?, ?, ?)",
            (
                score_id,
                as_of.isoformat(timespec="microseconds"),
                canonical_json(result),
            ),
        )
    return result


def _settle(forecast, candidates, as_of, snapshot_id, previous):
    visible = [
        label
        for label in candidates
        if timestamp(label["label_available_at"], "label_available_at") <= as_of
    ]
    label = max(visible, key=lambda item: item["revision"], default=None)
    status = "pending"
    if label is not None:
        revision = label["revision"]
        earlier_revision = any(item["revision"] < revision for item in visible)
        previously_revised = (
            previous is not None
            and previous["label_revision"] is not None
            and (
                previous["label_revision"] < revision
                or (
                    previous["label_revision"] == revision
                    and previous["status"] == "revised"
                )
            )
        )
        if label["target"] is None:
            status = "excluded"
        else:
            status = "revised" if earlier_revision or previously_revised else "resolved"
    else:
        label = {}
    prediction, target = forecast["prediction"], label.get("target")
    return {
        **{
            key: forecast[key]
            for key in (
                "forecast_id",
                "version_id",
                "row_id",
                "group_id",
                "task",
                "horizon",
                "prediction",
                "decision_at",
                "inference_at",
                "metric",
            )
        },
        "prediction_status": forecast["status"],
        "label_snapshot_id": snapshot_id,
        "label_revision": label.get("revision"),
        "label_available_at": label.get("label_available_at"),
        "label_provenance": label.get("provenance"),
        "target": target,
        "status": status,
        "reason": label.get("reason"),
        "loss": _loss(forecast["metric"], target, prediction),
    }


def _loss(metric, target, prediction):
    if target is None or prediction is None:
        return None
    if metric == "mae":
        return abs(target - prediction)
    scorer = {"brier": brier, "log_loss": log_loss}.get(metric)
    if scorer is None:
        raise ContractError("invalid_metric", metric)
    return scorer([target], [prediction])
