"""Invented market histories and delayed full-game corrections for the offline demo."""

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from satlab.core.contracts import ContractError
from satlab.core.store import Snapshot, timestamp, write_snapshot
from satlab.domains.cfb.source import OUTCOME_SOURCE

# Fixed before training. No quote for the fourth game.
_ASKS = {"week-03-1": "0.34", "week-03-2": "0.80", "week-04-1": "0.61"}


def correct_demo_outcome(home: Path, snapshot: Snapshot, group_id: str) -> Snapshot:
    """Swap the reported winner two weeks later, leaving the archived plays intact."""
    originals = [
        fact
        for fact in snapshot.facts
        if fact["source"] == OUTCOME_SOURCE and fact["key"] == group_id
    ]
    if (
        len(originals) != 1
        or originals[0]["provenance"] != "synthetic"
        or originals[0]["tombstone"]
    ):
        raise ContractError("invalid_demo_outcome", group_id)
    original = originals[0]
    at = original["known_at"] + timedelta(days=14)
    scores = original["payload"]
    correction = {
        "source": OUTCOME_SOURCE,
        "key": group_id,
        "revision": original["revision"] + 1,
        "event_at": original["event_at"],
        "received_at": at,
        "ready_at": at,
        "provenance": "synthetic",
        "payload": {
            **scores,
            "home_score": scores["away_score"],
            "away_score": scores["home_score"],
        },
    }
    return write_snapshot(
        home,
        [*snapshot.facts, correction],
        parser_version=snapshot.manifest["parser_version"],
        parent_ids=[snapshot.snapshot_id],
    )


def _quotes(target, at):
    from satlab.markets.consensus import BookQuote
    from satlab.markets.paper import DepthQuote

    group = target.group_id
    if group not in _ASKS:
        return [], []
    books = []
    for minute, prices in [(0, ("1.80", "2.20")), (30, ("1.88", "2.12"))]:
        for index in range(3):
            venue = f"book-{index}"
            terms = replace(target, venue=venue, contract_id=f"{group}-{venue}")
            received = at + timedelta(minutes=minute, seconds=-index)
            books.append(
                BookQuote(
                    quote_id=f"{group}-{venue}-{minute}",
                    contract=terms,
                    source_at=received - timedelta(seconds=1),
                    received_at=received,
                    side_odds=Decimal(prices[0]),
                    opposite_odds=Decimal(prices[1]),
                )
            )
    depth = [
        DepthQuote(
            quote_id=f"{group}-ask-{index}",
            contract=target,
            source_at=at + timedelta(seconds=seconds - 1),
            received_at=at + timedelta(seconds=seconds),
            ask=Decimal(_ASKS[group]),
            depth=units,
        )
        for index, (seconds, units) in enumerate([(0, 5), (3, 3)])
    ]
    return books, depth


def paper_inputs(forecasts):
    """Keep all issued home win decisions, including those with no price observation."""
    from satlab.markets.contracts import Contract
    from satlab.markets.paper import PaperDecision

    result = []
    for row in sorted(forecasts, key=lambda r: (r["decision_at"], r["forecast_id"])):
        group = row["group_id"]
        if (
            row.get("provenance") != "synthetic"
            or row["task"] != "pregame_win"
            or row["subject_id"] != row["decision"]["home_id"]
            or row["status"] != "ok"
        ):
            raise ContractError("invalid_demo_forecast", group)
        at = timestamp(row["decision_at"], "decision_at")
        target = Contract(
            contract_id=f"{group}-home",
            group_id=group,
            side="home",
            settlement_authority="synthetic-finals",
            venue="paper",
            currency="USD",
            event_start=at + timedelta(minutes=row["horizon"]),
        )
        decision = PaperDecision(
            decision_id=row["forecast_id"],
            contract=target,
            decision_at=at,
            forecast=Decimal(str(row["prediction"])),
            forecast_at=timestamp(row["inference_at"], "inference_at"),
            forecast_key=row["forecast_id"],
            forecast_task=row["task"],
        )
        books, depth = _quotes(target, at)
        result.append(
            {"contract": target, "decision": decision, "books": books, "depth": depth}
        )
    return result
