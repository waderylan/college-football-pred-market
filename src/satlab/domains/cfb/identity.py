from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

from satlab.core.contracts import ContractError
from satlab.core.store import key_string, timestamp

ALIAS_FIELDS = {"provider", "raw_id", "canonical_id", "effective_from", "effective_to"}


@dataclass(frozen=True)
class Alias:
    canonical_id: str
    start: datetime
    end: datetime | None


class AliasIndex:
    def __init__(self, rows):
        self._aliases = defaultdict(set)
        for row in rows:
            provider = key_string(row["provider"], "alias.provider")
            raw_id = key_string(row["raw_id"], "alias.raw_id")
            key = f"{provider}/{raw_id}"
            canonical_id = key_string(row["canonical_id"], f"{key}.canonical_id")
            start = timestamp(row["effective_from"], f"{key}.effective_from")
            end = (
                timestamp(row["effective_to"], f"{key}.effective_to")
                if row["effective_to"]
                else None
            )
            if end is not None and end <= start:
                raise ContractError("invalid_alias_interval", key)
            self._aliases[provider, raw_id].add(Alias(canonical_id, start, end))

    def resolve(self, provider: str, raw_id: str, at: datetime) -> str:
        matches = [
            alias
            for alias in self._aliases.get((provider, raw_id), ())
            if alias.start <= at and (alias.end is None or at < alias.end)
        ]
        if len(matches) != 1:
            code = "overlapping_alias" if matches else "unknown_alias"
            raise ContractError(code, f"{provider}/{raw_id}")
        return matches[0].canonical_id
