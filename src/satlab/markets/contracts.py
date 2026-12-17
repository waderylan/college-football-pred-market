"""Explicit winner-contract, quote, and availability semantics."""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation

from satlab.core.contracts import ContractError
from satlab.core.store import key_string, timestamp

SIDES = {"home", "away"}
QUOTE_STATUSES = {"open", "suspended", "closed"}
MAX_QUOTE_AGE = 120


def decimal_value(value, key: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ContractError("invalid_decimal", key)
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ContractError("invalid_decimal", key) from exc
    if not number.is_finite():
        raise ContractError("invalid_decimal", key)
    return number


def decimal_text(value: Decimal | None) -> str | None:
    if value is None:
        return None
    if not value:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def probability(value, key: str) -> Decimal:
    number = decimal_value(value, key)
    if not 0 <= number <= 1:
        raise ContractError("invalid_probability", key)
    return number


@dataclass(frozen=True)
class Contract:
    contract_id: str
    group_id: str
    side: str
    settlement_authority: str
    venue: str
    currency: str
    event_start: datetime
    period: str = field(default="full_game", kw_only=True)
    line: Decimal | None = field(default=None, kw_only=True)
    overtime_policy: str = field(default="include", kw_only=True)
    push_terms: str = field(default="none", kw_only=True)
    void_terms: str = field(default="refund", kw_only=True)

    def __post_init__(self):
        for name in (
            "contract_id",
            "group_id",
            "settlement_authority",
            "venue",
            "currency",
            "period",
            "overtime_policy",
            "push_terms",
            "void_terms",
        ):
            key_string(getattr(self, name), name)
        if self.side not in SIDES:
            raise ContractError("invalid_contract_side", self.contract_id)
        if (
            len(self.currency) != 3
            or not self.currency.isascii()
            or not self.currency.isalpha()
            or not self.currency.isupper()
        ):
            raise ContractError("invalid_currency", self.contract_id)
        object.__setattr__(
            self, "event_start", timestamp(self.event_start, self.contract_id)
        )
        if self.line is not None:
            object.__setattr__(
                self, "line", decimal_value(self.line, f"{self.contract_id}.line")
            )

    @property
    def terms(self) -> tuple:
        return (
            self.group_id,
            self.event_start,
            self.side,
            self.period,
            self.line,
            self.overtime_policy,
            self.push_terms,
            self.void_terms,
            self.settlement_authority,
            self.currency,
        )

    @property
    def execution_key(self) -> tuple[str, str]:
        return self.venue, self.contract_id

    @property
    def is_winner(self) -> bool:
        return (
            self.period == "full_game"
            and self.line is None
            and self.overtime_policy == "include"
            and self.push_terms == "none"
            and self.void_terms == "refund"
        )


def availability(record, key: str) -> None:
    source_at = timestamp(record.source_at, f"{key}.source_at")
    received_at = timestamp(record.received_at, f"{key}.received_at")
    if received_at < source_at:
        raise ContractError("invalid_quote_clock", key)
    object.__setattr__(record, "source_at", source_at)
    object.__setattr__(record, "received_at", received_at)


def validate_quote(quote) -> None:
    key_string(quote.quote_id, "quote_id")
    if not isinstance(quote.contract, Contract):
        raise ContractError("invalid_contract", quote.quote_id)
    if quote.status not in QUOTE_STATUSES:
        raise ContractError("invalid_quote_status", quote.quote_id)
    availability(quote, quote.quote_id)


def fresh(quote, at: datetime) -> bool:
    return (
        0 <= (at - quote.source_at).total_seconds() <= MAX_QUOTE_AGE
        and 0 <= (at - quote.received_at).total_seconds() <= MAX_QUOTE_AGE
    )


def unique_records(records, identity, code: str):
    seen = {}
    for record in records:
        key = identity(record)
        if seen.setdefault(key, record) != record:
            raise ContractError(code, str(key), 4)
    return list(seen.values())
