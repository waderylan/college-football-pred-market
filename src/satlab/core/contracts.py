from datetime import UTC, datetime
from math import isfinite


class ContractError(ValueError):
    def __init__(self, code: str, key: str, status: int = 2):
        super().__init__(code, key)
        self.code, self.key, self.status = code, key, status


def unique_key(value: str | None, seen: set[str], key: str) -> str:
    if not value or not value.strip():
        raise ContractError("invalid_key", key)
    if value in seen:
        raise ContractError("duplicate_id", value)
    seen.add(value)
    return value


def utc(value: str | None, key: str) -> datetime:
    try:
        when = datetime.fromisoformat(value or "")
        if when.tzinfo is not None:
            return when.astimezone(UTC)
    except (ValueError, OverflowError):
        pass
    raise ContractError("invalid_time", key)


def finite(value: str | float | None, key: str) -> float:
    try:
        result = float(value)
        if isfinite(result):
            return result
    except (TypeError, ValueError, OverflowError):
        pass
    raise ContractError("invalid_number", key)
