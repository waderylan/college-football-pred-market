from collections.abc import Iterable

import polars as pl

from satlab.core.contracts import ContractError, unique_key
from satlab.core.store import Snapshot, key_string, timestamp

REQUEST_SCHEMA = {
    "row_id": pl.String,
    "source": pl.String,
    "key": pl.String,
    "decision_at": pl.Datetime("us", "UTC"),
}
FACT_SCHEMA = {
    "source": pl.String,
    "key": pl.String,
    "revision": pl.UInt64,
    "fact_id": pl.String,
    "known_at": pl.Datetime("us", "UTC"),
}
KEYS = ["source", "key"]


def revision_updates(facts: Iterable[dict]) -> pl.DataFrame:
    """Return the visibility-ordered revisions that can change a replay."""
    ordered = pl.DataFrame(
        [{field: fact[field] for field in FACT_SCHEMA} for fact in facts],
        schema=FACT_SCHEMA,
    ).sort(["known_at", "revision", *KEYS])
    # A revision can affect the replay only if it sets a new high-water mark.
    # Ordering equal times by revision lets the last match win at that instant.
    return ordered.filter(pl.col("revision") == pl.col("revision").cum_max().over(KEYS))


def as_of(snapshot: Snapshot, requests: Iterable[dict]) -> list[dict]:
    seen = set()
    rows = []
    for request in requests:
        if not isinstance(request, dict):
            raise ContractError("invalid_request", "row_id")
        row_id = unique_key(key_string(request.get("row_id"), "row_id"), seen, "row_id")
        rows.append(
            {
                "row_id": row_id,
                "source": key_string(request.get("source"), f"{row_id}.source"),
                "key": key_string(request.get("key"), f"{row_id}.key"),
                "decision_at": timestamp(
                    request.get("decision_at"), f"{row_id}.decision_at"
                ),
            }
        )
    queries = pl.DataFrame(rows, schema=REQUEST_SCHEMA).with_row_index("request_index")
    updates = revision_updates(snapshot.facts)
    matches = (
        queries.sort("decision_at")
        .join_asof(
            updates,
            left_on="decision_at",
            right_on="known_at",
            by=KEYS,
            check_sortedness=False,
        )
        .sort("request_index")
        .select("fact_id", "known_at")
    )
    by_id = {fact["fact_id"]: fact for fact in snapshot.facts}
    result = []
    for request, (fact_id, known_at) in zip(rows, matches.iter_rows(), strict=True):
        fact = by_id.get(fact_id)
        reason = (
            "unavailable"
            if fact is None
            else "tombstone"
            if fact["tombstone"]
            else None
        )
        result.append(
            {
                **request,
                "reason": reason,
                "payload": fact["payload"] if reason is None else None,
                "fact_id": fact_id,
                "known_at": known_at,
            }
        )
    return result
