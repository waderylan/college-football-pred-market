"""Build leave-target-out consensus from matching two-sided prices."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, localcontext
from statistics import median

from satlab.core.contracts import ContractError
from satlab.core.store import timestamp
from satlab.markets.contracts import (
    Contract,
    decimal_text,
    decimal_value,
    fresh,
    unique_records,
    validate_quote,
)

MIN_BOOKS = 3


@dataclass(frozen=True)
class BookQuote:
    quote_id: str
    contract: Contract
    source_at: datetime
    received_at: datetime
    side_odds: Decimal | None
    opposite_odds: Decimal | None
    status: str = "open"

    def __post_init__(self):
        validate_quote(self)
        for side in ("side_odds", "opposite_odds"):
            value = getattr(self, side)
            if value is not None:
                object.__setattr__(
                    self, side, decimal_value(value, f"{self.quote_id}.{side}")
                )

    @property
    def signature(self) -> tuple:
        return self.contract.terms, self.side_odds, self.opposite_odds, self.status


def _latest(rows):
    most_recent = max(quote.source_at for quote in rows)
    candidates = [quote for quote in rows if quote.source_at == most_recent]
    if len({quote.signature for quote in candidates}) != 1:
        return None
    return min(candidates, key=lambda quote: (quote.received_at, quote.quote_id))


def consensus(target: Contract, quotes, at) -> dict:
    at = timestamp(at, "at")
    if not target.is_winner:
        raise ContractError("unsupported_contract", target.contract_id)
    tracks = defaultdict(list)
    exclusions = Counter()
    visible = (
        quote
        for quote in quotes
        if quote.received_at <= at and quote.contract.group_id == target.group_id
    )
    for quote in unique_records(
        visible, lambda quote: (quote.contract.venue, quote.quote_id), "quote_conflict"
    ):
        venue = quote.contract.venue
        if venue == target.venue:
            exclusions["target_venue"] += 1
        else:
            tracks[quote.contract.execution_key].append(quote)
    prices = defaultdict(set)
    if at >= target.event_start:
        return {
            "probability": None,
            "books": [],
            "reason": "event_started",
            "exclusions": {},
        }
    with localcontext(prec=34):
        for (venue, _), rows in sorted(tracks.items()):
            quote = _latest(rows)
            if quote is None:
                exclusions["ambiguous_quote"] += 1
            elif quote.contract.terms != target.terms:
                exclusions["contract_mismatch"] += 1
            elif quote.status != "open":
                exclusions[quote.status] += 1
            elif not fresh(quote, at):
                exclusions["stale_quote"] += 1
            elif quote.side_odds is None or quote.opposite_odds is None:
                exclusions["missing_side"] += 1
            elif quote.side_odds <= 1 or quote.opposite_odds <= 1:
                exclusions["invalid_odds"] += 1
            else:
                # (1 / side) / ((1 / side) + (1 / opposite)) reduces to this ratio.
                prices[venue].add(
                    quote.opposite_odds / (quote.side_odds + quote.opposite_odds)
                )
        eligible = {}
        for venue, alternatives in sorted(prices.items()):
            if len(alternatives) == 1:
                eligible[venue] = next(iter(alternatives))
            else:
                exclusions["ambiguous_book"] += 1
        value = median(eligible.values()) if len(eligible) >= MIN_BOOKS else None
    return {
        "probability": decimal_text(value),
        "books": list(eligible),
        "reason": None if value is not None else "insufficient_books",
        "exclusions": dict(exclusions),
    }


def price_movement(target: Contract, quotes, at, *, minutes: int = 30) -> dict:
    """Evaluate research M01 only where both price checkpoints have coverage."""
    at = timestamp(at, "at")
    if type(minutes) is not int or minutes <= 0:
        raise ContractError("invalid_price_window", "minutes")
    try:
        earlier = at - timedelta(minutes=minutes)
    except OverflowError as exc:
        raise ContractError("invalid_price_window", "minutes") from exc
    quotes = list(quotes)
    previous, current = (
        consensus(target, quotes, earlier),
        consensus(target, quotes, at),
    )
    change = None
    if previous["probability"] is not None and current["probability"] is not None:
        with localcontext(prec=34):
            change = Decimal(current["probability"]) - Decimal(previous["probability"])
    return {
        "previous": previous,
        "current": current,
        "change": decimal_text(change),
        "reason": None if change is not None else "insufficient_coverage",
    }
