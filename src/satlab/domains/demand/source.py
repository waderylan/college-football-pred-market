"""Local daily sales observations and a deterministic synthetic ledger."""

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from random import Random
from urllib.parse import quote

from satlab.core.contracts import ContractError
from satlab.core.store import (
    Snapshot,
    canonical_json,
    key_string,
    timestamp,
    write_snapshot,
)

SALES_SOURCE = "demand.sales"
PARSER_VERSION = "demand.1"
FIRST_DAY = date(2025, 1, 6)
SALES_DAYS = 56
ONE_DAY = timedelta(days=1)


def sales_date(value: date | str) -> date:
    if type(value) is date:
        return value
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ContractError("invalid_sales_day", value) from exc
        if value == parsed.isoformat():
            return parsed
    raise ContractError("invalid_sales_day", "sales_day")


def midnight(day: date) -> datetime:
    return datetime.combine(day, time.min, tzinfo=UTC)


def subject_id(store_id: str, product_id: str) -> str:
    store_id = key_string(store_id, "store_id")
    product_id = key_string(product_id, "product_id")
    return f"{quote(store_id, safe='')}/{quote(product_id, safe='')}"


def sales_key(subject: str, day: date) -> str:
    return canonical_json([subject, day.isoformat()])


def sales_units(value, key: str) -> int:
    if type(value) is not int or not 0 <= value <= 2**53:
        raise ContractError("invalid_units", key)
    return value


def sales_fact(
    store_id: str,
    product_id: str,
    sales_day: date | str,
    units: int | None,
    received_at: str | datetime,
    *,
    revision: int = 0,
    ready_at: str | datetime | None = None,
    provenance: str = "observed",
) -> dict:
    """Record a total or explicit withdrawal, preserving the original receipt."""
    subject = subject_id(store_id, product_id)
    day = sales_date(sales_day)
    key = sales_key(subject, day)
    timestamp(received_at, f"{key}.received_at")
    payload = None
    if units is not None:
        payload = {
            "store_id": store_id,
            "product_id": product_id,
            "subject_id": subject,
            "units": sales_units(units, key),
        }
    return {
        "source": SALES_SOURCE,
        "key": key,
        "revision": revision,
        "event_at": midnight(day),
        "received_at": received_at,
        "ready_at": received_at if ready_at is None else ready_at,
        "provenance": provenance,
        "tombstone": units is None,
        "payload": payload,
    }


def generate_snapshot(home: Path, seed: int = 42) -> Snapshot:
    """Generate four store/product series with eight repeated weekly patterns."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ContractError("invalid_seed", "seed")
    rng = Random(seed)
    facts = []
    for store_id in ("store-1", "store-2"):
        for product_id in ("product-1", "product-2"):
            baseline = rng.randrange(9, 31)
            weekday_totals = [baseline + rng.randrange(-8, 16) for _ in range(7)]
            if (store_id, product_id) == ("store-1", "product-1"):
                weekday_totals[-1] = 0
            for offset in range(SALES_DAYS):
                day = FIRST_DAY + timedelta(days=offset)
                facts.append(
                    sales_fact(
                        store_id,
                        product_id,
                        day,
                        weekday_totals[day.weekday()],
                        midnight(day + ONE_DAY),
                        provenance="synthetic",
                    )
                )
    return write_snapshot(home, facts, parser_version=PARSER_VERSION)
