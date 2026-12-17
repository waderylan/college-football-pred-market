"""Measure feature shifts and score only common, settled decisions."""

from collections import Counter
from statistics import mean

from satlab.core.contracts import ContractError
from satlab.core.metrics import brier, evaluate, mae
from satlab.core.model import model_number
from satlab.core.store import canonical_json, key_string, timestamp


def feature_drift(training_stats, rows):
    """Compare observed values, leaving shifts undefined for constant features."""
    rows = list(rows)
    result = {}
    for name, stats in training_stats.items():
        observed = [
            model_number(row[name], name) for row in rows if row.get(name) is not None
        ]
        current = mean(observed) if observed else None
        std, center = stats["std"], stats["mean"]
        if std is not None and model_number(std, name) < 0:
            raise ContractError("invalid_training_std", name)
        shift = None
        if current is not None and std and center is not None:
            shift = model_number((current - model_number(center, name)) / std, name)
        result[name] = {
            "mean": current,
            "missing_fraction": (len(rows) - len(observed)) / len(rows)
            if rows
            else None,
            "normalized_shift": shift,
        }
    return result


def validate_stacking(rows):
    """Require chronological, group-disjoint predictions before using them as features."""
    for row in rows:
        identity = key_string(row.get("row_id"), "row_id")
        group = key_string(row.get("group_id"), "group_id")
        for field, held_out in (("train_ids", identity), ("train_group_ids", group)):
            keys = row.get(field)
            if not isinstance(keys, (list, tuple, set, frozenset)) or not keys:
                raise ContractError("missing_training_lineage", identity)
            if held_out in keys:
                raise ContractError("in_sample_stacking", identity)
        cutoff = timestamp(row.get("training_cutoff"), "training_cutoff")
        if cutoff > timestamp(row.get("decision_at"), "decision_at"):
            raise ContractError("future_stacking", identity)


def _indexed(rows):
    result = {}
    for row in rows:
        key = (row["snapshot_id"], row["row_id"], row["horizon"])
        if key in result:
            raise ContractError("duplicate_forecast", row["row_id"])
        result[key] = row
    return result


def paired_performance(reference, challenger, *, kind="regression"):
    """The reference cohort defines coverage, including missing challenger forecasts."""
    base, other = _indexed(reference), _indexed(challenger)
    if not base:
        return None
    labels, baseline, candidate = [], [], []
    matched_keys = {}
    for key, row in base.items():
        match = other.get(key)
        rid = canonical_json(key)
        matched_keys[rid] = key
        labels.append(
            {"row_id": rid, "group_id": row["group_id"], "target": row["target"]}
        )
        baseline.append(
            {
                "row_id": rid,
                "prediction": row["prediction"],
                "status": row.get("status", "ok"),
            }
        )
        if match is None or match["target"] is None or row["target"] is None:
            candidate.append({"row_id": rid, "status": "abstain", "prediction": None})
            continue
        for field in ("target", "group_id", "task", "label_revision"):
            if match.get(field) != row.get(field):
                raise ContractError(f"{field}_mismatch", row["row_id"])
        candidate.append(
            {
                "row_id": rid,
                "prediction": match["prediction"],
                "status": match.get("status", "ok"),
            }
        )
    metric = "brier" if kind == "binary" else "mae"
    paired = evaluate(labels, baseline, metric=metric, challenger=candidate)["paired"]
    keys = [matched_keys[rid] for rid in paired["matched_ids"]]
    return {
        "metric": metric,
        **paired,
        "matched_ids": [row for _, row, _ in keys],
        "matched_keys": [
            {"snapshot_id": snapshot, "row_id": row, "horizon": horizon}
            for snapshot, row, horizon in keys
        ],
    }


def _rolling(rows, kind):
    resolved = [
        row for row in rows if row["target"] is not None and row["status"] == "ok"
    ]
    recent = sorted(
        resolved,
        key=lambda row: (
            timestamp(row["decision_at"], "decision_at"),
            row["forecast_id"],
        ),
    )[-100:]
    result = {"window": 100, "count": len(recent)}
    if not recent:
        return result
    actual = [row["target"] for row in recent]
    predicted = [row["prediction"] for row in recent]
    if kind == "binary":
        result.update(
            brier=brier(actual, predicted),
            mean_probability=mean(predicted),
            observed_frequency=mean(actual),
            calibration_gap=mean(predicted) - mean(actual),
        )
    else:
        result["mae"] = mae(actual, predicted)
    return result


def monitor_report(training_stats, forecasts, scores, *, kind, challenger=None):
    """One version at a time, using only the latest visible settlement per forecast."""
    if kind not in ("binary", "regression"):
        raise ContractError("invalid_model_kind", str(kind))
    latest = {}
    for event in scores:
        key = event["forecast_id"]
        if key in latest:
            raise ContractError("duplicate_settlement", key)
        latest[key] = event

    def settled(rows):
        for row in rows:
            event = latest.get(row["forecast_id"], {})
            status = event.get("status", "pending")
            yield {
                **row,
                "outcome": status,
                "label_revision": event.get("label_revision"),
                "target": event["target"]
                if status in ("resolved", "revised")
                else None,
            }

    reference = list(settled(forecasts))
    count = len(reference)
    return {
        "sample_count": count,
        "abstention_rate": sum(row["status"] == "abstain" for row in reference) / count
        if count
        else None,
        "outcomes": dict(Counter(row["outcome"] for row in reference)),
        "drift": feature_drift(
            training_stats, (row["feature_values"] for row in reference)
        ),
        "rolling": _rolling(reference, kind),
        "paired": paired_performance(reference, settled(challenger), kind=kind)
        if challenger is not None
        else None,
    }
