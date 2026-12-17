"""Construct midnight decisions and independent, versioned sales labels."""

import json
from collections import defaultdict
from datetime import date, time

from satlab.core.artifacts import digest
from satlab.core.contracts import ContractError
from satlab.core.store import Snapshot, key_string
from satlab.domains.demand.source import (
    ONE_DAY,
    SALES_SOURCE,
    midnight,
    sales_date,
    sales_key,
    sales_units,
    subject_id,
)

TASK = "next_day_units"
HORIZON = 1440


def _decision(subject: str, day: date, provenance: str | None) -> dict:
    when = midnight(day)
    return {
        "row_id": digest(["demand", TASK, subject, HORIZON, when]),
        "group_id": day.isoformat(),
        "subject_id": subject,
        "decision_at": when,
        "horizon": HORIZON,
        "task": TASK,
        **({"provenance": provenance} if provenance is not None else {}),
    }


def demand_decision(store_id: str, product_id: str, target_day: date | str) -> dict:
    """Construct one decision key using the same rules as the batch builder."""
    return _decision(subject_id(store_id, product_id), sales_date(target_day), None)


def _identity(fact: dict) -> tuple[str, date]:
    key = fact["key"]
    try:
        subject, raw_day = json.loads(key)
        key_string(subject, "subject_id")
        day = sales_date(raw_day)
        if key != sales_key(subject, day) or fact["event_at"] != midnight(day):
            raise ValueError("invalid sale event")
        if not fact["tombstone"]:
            payload = fact["payload"]
            if subject != payload["subject_id"] or subject != subject_id(
                payload["store_id"], payload["product_id"]
            ):
                raise ValueError("invalid sale subject")
            sales_units(payload["units"], key)
    except (ValueError, TypeError, KeyError) as exc:
        raise ContractError("invalid_sales_fact", key, 4) from exc
    return subject, day


def _available_from(fact: dict, sales_day: date) -> date:
    # At midnight no product can enter the roster from its own target day's sale.
    known = fact["known_at"]
    visible_day = known.date() + ONE_DAY if known.time() != time.min else known.date()
    return max(sales_day + ONE_DAY, visible_day)


def build_decisions(snapshot: Snapshot, minutes: int = HORIZON) -> dict:
    if type(minutes) is not int or minutes != HORIZON:
        raise ContractError("invalid_horizon", "minutes")
    histories = defaultdict(list)
    introduced = {}
    days = []
    for fact in snapshot.facts:
        if fact["source"] != SALES_SOURCE:
            continue
        subject, day = _identity(fact)
        histories[subject, day].append(fact)
        days.append(day)
        if not fact["tombstone"]:
            try:
                entry = (
                    _available_from(fact, day),
                    fact["known_at"],
                    fact["fact_id"],
                    fact["provenance"],
                )
            except OverflowError as exc:
                raise ContractError("invalid_sales_day", day.isoformat()) from exc
            introduced[subject] = min(introduced.get(subject, entry), entry)
    if not days:
        raise ContractError("empty_demand", snapshot.snapshot_id, 3)

    decisions, labels = [], []
    unresolved = 0
    last_day = max(days)
    for subject, (first_day, _, _, provenance) in sorted(introduced.items()):
        for offset in range((last_day - first_day).days + 1):
            day = first_day + offset * ONE_DAY
            decision = _decision(subject, day, provenance)
            decisions.append(decision)
            facts = histories.get((subject, day), ())
            if not facts:
                unresolved += 1
            for fact in facts:
                label = {
                    "row_id": decision["row_id"],
                    "target": None
                    if fact["tombstone"]
                    else float(fact["payload"]["units"]),
                    "label_available_at": fact["known_at"],
                    "revision": fact["revision"],
                    "provenance": fact["provenance"],
                }
                if fact["tombstone"]:
                    label["reason"] = "withdrawn_sales"
                labels.append(label)
    return {
        "snapshot_id": snapshot.snapshot_id,
        "decisions": sorted(decisions, key=lambda row: row["row_id"]),
        "labels": sorted(labels, key=lambda row: (row["row_id"], row["revision"])),
        "exclusions": {"missing_sales": unresolved} if unresolved else {},
        "provenance": snapshot.manifest["provenance"],
    }
