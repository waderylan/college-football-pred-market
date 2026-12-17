"""Replay synthetic buy decisions against finite, observed displayed depth."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, localcontext
from itertools import groupby

from satlab.core.contracts import ContractError
from satlab.core.store import key_string, timestamp
from satlab.markets.contracts import (
    Contract,
    availability,
    decimal_text,
    decimal_value,
    fresh,
    probability,
    unique_records,
    validate_quote,
)


@dataclass(frozen=True)
class DepthQuote:
    quote_id: str
    contract: Contract
    source_at: datetime
    received_at: datetime
    ask: Decimal | None
    depth: int | None
    status: str = "open"

    def __post_init__(self):
        validate_quote(self)
        if self.ask is not None:
            object.__setattr__(
                self, "ask", probability(self.ask, f"{self.quote_id}.ask")
            )
        if self.depth is not None and (type(self.depth) is not int or self.depth < 0):
            raise ContractError("invalid_depth", self.quote_id)

    @property
    def signature(self) -> tuple:
        return self.contract, self.ask, self.depth, self.status


@dataclass(frozen=True)
class PaperDecision:
    decision_id: str
    contract: Contract
    decision_at: datetime
    forecast: Decimal
    forecast_at: datetime | None = None
    forecast_key: str | None = None
    forecast_task: str = "pregame_win"
    gate_reason: str | None = None

    def __post_init__(self):
        key_string(self.decision_id, "decision_id")
        if not isinstance(self.contract, Contract):
            raise ContractError("invalid_contract", self.decision_id)
        when = timestamp(self.decision_at, self.decision_id)
        object.__setattr__(self, "decision_at", when)
        trained = (
            when
            if self.forecast_at is None
            else timestamp(self.forecast_at, "forecast_at")
        )
        object.__setattr__(self, "forecast_at", trained)
        object.__setattr__(
            self, "forecast", probability(self.forecast, self.decision_id)
        )
        for field in ("forecast_key", "gate_reason"):
            value = getattr(self, field)
            if value is not None:
                key_string(value, field)


@dataclass(frozen=True)
class Settlement:
    contract: Contract
    revision: int
    outcome: str
    source_at: datetime
    received_at: datetime

    def __post_init__(self):
        if not isinstance(self.contract, Contract):
            raise ContractError("invalid_contract", "settlement")
        contract_id = self.contract.contract_id
        availability(self, contract_id)
        if (
            type(self.revision) is not int
            or self.revision < 0
            or self.outcome not in ("win", "loss", "void")
        ):
            raise ContractError("invalid_settlement", contract_id)
        if self.outcome != "void" and self.source_at < self.contract.event_start:
            raise ContractError("early_settlement", contract_id)


@dataclass(frozen=True)
class PaperPolicy:
    threshold: Decimal = Decimal("0.02")
    size: int = 5
    fee: Decimal = Decimal("0.01")
    latency_seconds: int = 2
    max_wait_seconds: int = 5
    game_cap: int = 5
    week_cap: int = 20

    def __post_init__(self):
        for field in ("threshold", "fee"):
            value = decimal_value(getattr(self, field), field)
            if not 0 <= value <= 1:
                raise ContractError("invalid_paper_policy", field)
            object.__setattr__(self, field, value)
        for field in (
            "size",
            "latency_seconds",
            "max_wait_seconds",
            "game_cap",
            "week_cap",
        ):
            value = getattr(self, field)
            minimum = 0 if field.endswith("_seconds") else 1
            if type(value) is not int or value < minimum:
                raise ContractError("invalid_paper_policy", field)


def _timeline(quotes):
    """Only advance displayed state for a new source timestamp or ambiguity."""
    grouped = defaultdict(list)
    for quote in quotes:
        grouped[quote.contract.execution_key].append(quote)
    timelines = {}
    for key, rows in grouped.items():
        ordered = sorted(rows, key=lambda quote: (quote.received_at, quote.quote_id))
        states = []
        source_at, active = None, {}
        for received, batch in groupby(ordered, key=lambda quote: quote.received_at):
            batch = list(batch)
            newest = max(item.source_at for item in batch)
            if source_at is not None and newest < source_at:
                continue
            before = set(active)
            if source_at is None or newest > source_at:
                source_at, active = newest, {}
                before = set()
            for quote in batch:
                if quote.source_at == source_at:
                    active.setdefault(quote.signature, quote)
            if active.keys() != before:
                quote = next(iter(active.values())) if len(active) == 1 else None
                states.append((received, quote))
        timelines[key] = states
    return timelines


def _state_reason(quote, contract, at):
    if quote is None:
        return "ambiguous_quote"
    if quote.contract != contract:
        return "contract_mismatch"
    if quote.status != "open":
        return quote.status
    if not fresh(quote, at):
        return "stale_quote"
    if quote.ask is None:
        return "unknown_ask"
    return None


def _has_edge(decision, ask, policy):
    return decision.forecast > ask + policy.fee + policy.threshold


def _decision_row(decision, policy):
    contract, at = decision.contract, decision.decision_at
    try:
        arrival = at + timedelta(seconds=policy.latency_seconds)
        deadline = min(
            arrival + timedelta(seconds=policy.max_wait_seconds), contract.event_start
        )
    except OverflowError as exc:
        raise ContractError("invalid_paper_policy", "execution_window") from exc
    return (
        {
            "decision_id": decision.decision_id,
            "contract_id": contract.contract_id,
            "group_id": contract.group_id,
            "venue": contract.venue,
            "currency": contract.currency,
            "side": contract.side,
            "forecast_key": decision.forecast_key,
            "forecast": decimal_text(decision.forecast),
            "forecast_at": decision.forecast_at.isoformat(),
            "decision_at": at.isoformat(),
            "arrival_at": arrival.isoformat(),
            "deadline_at": deadline.isoformat(),
            "decision_quote_id": None,
            "decision_ask": None,
            "depth_quote_id": None,
            "size_requested": policy.size,
            "fill_size": 0,
            "fill_at": None,
            "ask": None,
            "fee": "0",
            "cost": "0",
            "payout": None,
            "pnl": None,
            "settlement": None,
            "settlement_revision": None,
            "settled_at": None,
            "reason": None,
        },
        arrival,
        deadline,
    )


def _plan(decision, timeline, as_of, policy, settlements):
    row, arrival, deadline = _decision_row(decision, policy)
    contract, at = decision.contract, decision.decision_at
    if not contract.is_winner:
        return {**row, "reason": "unsupported_contract"}, None
    if decision.forecast_task != "pregame_win":
        return {**row, "reason": "incompatible_forecast"}, None
    if decision.forecast_at > at:
        return {**row, "reason": "forecast_unavailable"}, None
    if arrival >= contract.event_start:
        return {**row, "reason": "event_started"}, None
    if _void_at(settlements, at):
        return {**row, "reason": "contract_void"}, None
    if decision.gate_reason is not None:
        return {**row, "reason": decision.gate_reason}, None
    latest = next((state for state in reversed(timeline) if state[0] <= at), None)
    if latest is None:
        return {**row, "reason": "no_decision_quote"}, None
    observed = latest[1]
    reason = _state_reason(observed, contract, at)
    if reason:
        return {**row, "reason": reason}, None
    row.update(
        decision_quote_id=observed.quote_id, decision_ask=decimal_text(observed.ask)
    )
    if not _has_edge(decision, observed.ask, policy):
        return {**row, "reason": "insufficient_edge"}, None
    for received, quote in timeline:
        if (
            not arrival <= received <= min(deadline, as_of)
            or received >= contract.event_start
        ):
            continue
        reason = _state_reason(quote, contract, received)
        if reason:
            return {**row, "reason": reason}, None
        if quote.source_at < arrival:
            continue
        row.update(depth_quote_id=quote.quote_id, ask=decimal_text(quote.ask))
        if quote.ask > observed.ask or not _has_edge(decision, quote.ask, policy):
            return {**row, "reason": "price_moved"}, None
        if quote.depth is None:
            return {**row, "reason": "unknown_depth"}, None
        return row, quote
    if _void_at(settlements, min(as_of, deadline)):
        return {**row, "reason": "contract_void"}, None
    return {
        **row,
        "reason": "pending_execution" if as_of < deadline else "no_post_arrival_quote",
    }, None


def _settlements(records, as_of):
    history = defaultdict(list)
    visible = (item for item in records if item.received_at <= as_of)
    for item in unique_records(
        visible,
        lambda item: (item.contract, item.revision),
        "settlement_conflict",
    ):
        history[item.contract].append(item)
    return history


def _settlement_at(history, at):
    return max(
        (item for item in history if item.received_at <= at),
        key=lambda item: item.revision,
        default=None,
    )


def _void_at(history, at):
    settlement = _settlement_at(history, at)
    return settlement is not None and settlement.outcome == "void"


def _fill(row, quote, policy, exposure, settlements, as_of):
    contract = quote.contract
    if _void_at(settlements, quote.received_at):
        row["reason"] = "contract_void"
        return
    # Displayed depth has one identity even when the feed retransmits a packet.
    depth_key = contract.execution_key, quote.source_at
    game_key = contract.group_id
    iso = quote.received_at.isocalendar()
    week_key = iso.year, iso.week
    used_depth, game_usage, week_usage = exposure
    available = quote.depth - used_depth[depth_key]
    game_limit = policy.game_cap - game_usage[game_key]
    week_limit = policy.week_cap - week_usage[week_key]
    count = min(policy.size, available, game_limit, week_limit)
    if count <= 0:
        reason = (
            "game_cap"
            if not game_limit
            else "week_cap"
            if not week_limit
            else "no_depth"
        )
        row["reason"] = reason
        return
    used_depth[depth_key] += count
    game_usage[game_key] += count
    week_usage[week_key] += count

    fee = count * policy.fee
    cost = count * quote.ask + fee
    settlement = _settlement_at(settlements, as_of)
    payout = None
    if settlement is not None:
        # A void reverses the entire charge under the supported refund terms.
        payout = (
            Decimal(count)
            if settlement.outcome == "win"
            else cost
            if settlement.outcome == "void"
            else Decimal(0)
        )
    row.update(
        fill_at=quote.received_at.isoformat(),
        fill_size=count,
        fee=decimal_text(fee),
        cost=decimal_text(cost),
        payout=decimal_text(payout),
        pnl=decimal_text(payout - cost) if payout is not None else None,
        reason="partial_fill" if count < policy.size else None,
        settlement=settlement.outcome if settlement is not None else "pending",
        settlement_revision=settlement.revision if settlement is not None else None,
        settled_at=settlement.received_at.isoformat()
        if settlement is not None
        else None,
    )


def _totals(rows):
    totals = {}
    for row in rows:
        currency = row["currency"]
        value = totals.setdefault(
            currency,
            {
                "cost": Decimal(0),
                "fee": Decimal(0),
                "payout": Decimal(0),
                "net_pnl": Decimal(0),
            },
        )
        for field in ("cost", "fee", "payout"):
            if row[field] is not None:
                value[field] += Decimal(row[field])
        if row["pnl"] is not None:
            value["net_pnl"] += Decimal(row["pnl"])
    by_currency = {
        currency: {key: decimal_text(value) for key, value in values.items()}
        for currency, values in sorted(totals.items())
    }
    return {
        "decisions": len(rows),
        "filled": sum(row["fill_size"] > 0 for row in rows),
        "fill_size": sum(row["fill_size"] for row in rows),
        "settled": sum(row["pnl"] is not None for row in rows),
        "pending": sum(row["settlement"] == "pending" for row in rows),
        "reasons": dict(
            Counter(row["reason"] for row in rows if row["reason"] is not None)
        ),
        "by_currency": by_currency,
        **(next(iter(by_currency.values())) if len(by_currency) == 1 else {}),
    }


def replay_paper(
    decisions, depth, settlements, *, as_of, policy: PaperPolicy = PaperPolicy()
) -> dict:
    """Return a deterministic decision ledger and settlement view at one time."""
    as_of = timestamp(as_of, "as_of")
    visible_depth = (quote for quote in depth if quote.received_at <= as_of)
    timeline = _timeline(
        unique_records(
            visible_depth,
            lambda quote: (quote.contract.venue, quote.quote_id),
            "quote_conflict",
        )
    )
    visible_decisions = (
        decision for decision in decisions if decision.decision_at <= as_of
    )
    decisions = unique_records(
        visible_decisions, lambda decision: decision.decision_id, "decision_conflict"
    )
    latest_outcomes = _settlements(settlements, as_of)
    exposures = Counter(), Counter(), Counter()
    fills, rows = [], []
    with localcontext(prec=34):
        for decision in sorted(
            decisions, key=lambda item: (item.decision_at, item.decision_id)
        ):
            row, quote = _plan(
                decision,
                timeline.get(decision.contract.execution_key, ()),
                as_of,
                policy,
                latest_outcomes[decision.contract],
            )
            rows.append(row)
            if quote is not None:
                fills.append(
                    (
                        quote.received_at,
                        decision.decision_at,
                        decision.decision_id,
                        row,
                        quote,
                    )
                )
        for _, _, _, row, quote in sorted(fills, key=lambda item: item[:3]):
            _fill(row, quote, policy, exposures, latest_outcomes[quote.contract], as_of)
        totals = _totals(rows)
    return {"rows": rows, "totals": totals}
