"""Group-preserving chronological fold assignment and point-in-time labels."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

import polars as pl

from satlab.core.contracts import ContractError, finite, unique_key
from satlab.core.store import key_string, timestamp


@dataclass(frozen=True)
class _Window:
    fold_id: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class _Label:
    revision: int
    available_at: datetime
    target: float | None
    provenance: str | None
    reason: str | None


def _records(data):
    return data.iter_rows(named=True) if isinstance(data, pl.DataFrame) else data


def _windows(windows) -> list[_Window]:
    result, seen = [], set()
    for index, row in enumerate(_records(windows)):
        if not isinstance(row, dict):
            raise ContractError("invalid_window", f"windows.{index}")
        fold_id = unique_key(key_string(row.get("fold_id"), "fold_id"), seen, "fold_id")
        start = timestamp(row.get("start"), f"{fold_id}.start")
        end = timestamp(row.get("end"), f"{fold_id}.end")
        if start >= end:
            raise ContractError("invalid_window", fold_id)
        if result and start < result[-1].end:
            raise ContractError("overlapping_windows", fold_id)
        result.append(_Window(fold_id, start, end))
    if not result:
        raise ContractError("empty_windows", "windows")
    return result


def _decisions(decisions) -> dict[str, list[dict]]:
    seen, groups = set(), defaultdict(list)
    for row in _records(decisions):
        if not isinstance(row, dict):
            raise ContractError("invalid_decision", "row_id")
        row_id = unique_key(key_string(row.get("row_id"), "row_id"), seen, "row_id")
        group = key_string(row.get("group_id"), f"{row_id}.group_id")
        at = timestamp(row.get("decision_at"), f"{row_id}.decision_at")
        context = {
            key: row[key] for key in ("task", "horizon", "provenance") if key in row
        }
        groups[group].append(
            {"row_id": row_id, "group_id": group, "decision_at": at, **context}
        )
    return groups


def _labels(labels, selected: set[str]) -> dict[str, list[_Label]]:
    indexed = defaultdict(list)
    seen = set()
    for row in _records(labels):
        if not isinstance(row, dict):
            raise ContractError("invalid_label", "row_id")
        row_id = key_string(row.get("row_id"), "row_id")
        if row_id not in selected:
            continue
        revision = row.get("revision", 0)
        if type(revision) is not int or not 0 <= revision < 2**64:
            raise ContractError("invalid_revision", row_id)
        identity = (row_id, revision)
        if identity in seen:
            raise ContractError("duplicate_label_revision", f"{row_id}/{revision}")
        seen.add(identity)
        available_at = timestamp(
            row.get("label_available_at"), f"{row_id}.label_available_at"
        )
        target = row.get("target")
        reason = row.get("reason")
        if target is None and reason is not None:
            reason = key_string(reason, f"{row_id}.reason")
        elif reason is not None or type(target) not in (int, float):
            raise ContractError("invalid_number", f"{row_id}.target")
        else:
            target = finite(target, f"{row_id}.target")
        provenance = row.get("provenance")
        if provenance is not None:
            provenance = key_string(provenance, f"{row_id}.label_provenance")
        indexed[row_id].append(
            _Label(revision, available_at, target, provenance, reason)
        )
    for revisions in indexed.values():
        revisions.sort(key=lambda label: label.revision, reverse=True)
    return indexed


def _visible(indexed, row_id: str, at: datetime, *, include_at: bool) -> _Label | None:
    return next(
        (
            label
            for label in indexed.get(row_id, ())
            if label.available_at < at or (include_at and label.available_at == at)
        ),
        None,
    )


def _assignment(row: dict, window: _Window, label: _Label | None) -> dict:
    return {
        **row,
        "fold_id": window.fold_id,
        "cutoff": window.start,
        "label_revision": label.revision if label is not None else None,
        "label_available_at": label.available_at if label is not None else None,
        "label_provenance": label.provenance if label is not None else None,
        "target": label.target if label is not None else None,
        "status": "resolved" if label is not None else "unresolved",
    }


def build_folds(decisions, labels, windows, score_as_of: str | datetime) -> dict:
    """Split selected decisions. Labels for other rows can remain in the input.

    Windows are ordered, half-open UTC intervals with a unique fold ID each.
    Every selected row of a group shares membership within a fold. Training
    uses labels strictly before the start. Evaluation retains unlabeled rows
    and selects labels through the inclusive scoring time.
    A visible null target with an explicit reason excludes its group and
    supersedes any earlier label revisions for that row.
    """
    schedule = _windows(windows)
    cutoff = timestamp(score_as_of, "score_as_of")
    groups = _decisions(decisions)
    selected = {row["row_id"] for rows in groups.values() for row in rows}
    indexed = _labels(labels, selected)
    scoring_labels = {
        key: _visible(indexed, key, cutoff, include_at=True) for key in selected
    }
    ordered_groups = [
        sorted(rows, key=lambda row: (row["decision_at"], row["row_id"]))
        for _, rows in sorted(groups.items())
    ]
    train, evaluation, exclusions = [], [], []
    for window in schedule:
        train_start, evaluation_start = len(train), len(evaluation)
        for rows in ordered_groups:
            first, last = rows[0]["decision_at"], rows[-1]["decision_at"]
            visible_labels = [None] * len(rows)
            if last < window.start:
                visible_labels = [
                    _visible(indexed, row["row_id"], window.start, include_at=False)
                    for row in rows
                ]
                reason = _exclusion_reason(visible_labels)
                if reason is None and all(
                    label is not None for label in visible_labels
                ):
                    train.extend(
                        _assignment(row, window, label)
                        for row, label in zip(rows, visible_labels, strict=True)
                    )
                    continue
                reason = reason or "label_unavailable"
            elif window.start <= first and last < window.end:
                visible_labels = [scoring_labels[row["row_id"]] for row in rows]
                reason = _exclusion_reason(visible_labels)
                if reason is None:
                    evaluation.extend(
                        _assignment(row, window, label)
                        for row, label in zip(rows, visible_labels, strict=True)
                    )
                    continue
            elif first < window.end:
                reason = "cross_boundary"
            else:
                reason = "outside_window"
            exclusions.extend(
                {
                    **row,
                    "fold_id": window.fold_id,
                    "cutoff": window.start,
                    "label_revision": label.revision if label is not None else None,
                    "reason": reason,
                }
                for row, label in zip(rows, visible_labels, strict=True)
            )
        if len(train) == train_start:
            raise ContractError("empty_training", window.fold_id, 3)
        if len(evaluation) == evaluation_start:
            raise ContractError("empty_evaluation", window.fold_id, 3)
    return {"train": train, "evaluation": evaluation, "exclusions": exclusions}


def _exclusion_reason(labels: list[_Label | None]) -> str | None:
    return next(
        (
            label.reason
            for label in labels
            if label is not None and label.reason is not None
        ),
        None,
    )
