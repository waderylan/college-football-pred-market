import random
import shutil
from datetime import UTC, datetime, timedelta

import pytest

from satlab.core.contracts import ContractError

START = datetime(2025, 1, 1, 10, tzinfo=UTC)


def fact(source, key, revision, value, ready, published=None):
    return {
        "source": source,
        "key": key,
        "revision": revision,
        "event_at": (START + timedelta(days=1)).isoformat(),
        "received_at": (ready - timedelta(seconds=1)).isoformat(),
        "ready_at": ready.isoformat(),
        "published_at": published.isoformat() if published else None,
        "payload": None if value is None else {"value": value},
        "tombstone": value is None,
        "provenance": "synthetic",
    }


def request(row_id, source, key, when):
    return {
        "row_id": row_id,
        "source": source,
        "key": key,
        "decision_at": when.isoformat(),
    }


def results(rows):
    return [(row["payload"], row["reason"], row["known_at"]) for row in rows]


def test_revision_visibility(tmp_path):
    from satlab.core.replay import as_of
    from satlab.core.store import read_snapshot, write_snapshot

    correction = START + timedelta(minutes=6)
    deleted = START + timedelta(minutes=7)
    original = [
        fact("forecast", "x", 1, 7, START),
        fact("forecast", "x", 2, 11, correction, START + timedelta(minutes=1)),
        fact("other", "x", 100, 99, START),
    ]
    initial = write_snapshot(tmp_path, original)
    revised = write_snapshot(
        tmp_path,
        [*original, fact("forecast", "x", 3, None, deleted)],
        parent_ids=(initial.snapshot_id,),
    )
    cutoffs = [
        START - timedelta(microseconds=1),
        START,
        START + timedelta(minutes=5),
        correction,
        deleted,
        deleted + timedelta(minutes=1),
    ]
    queries = [request(str(i), "forecast", "x", t) for i, t in enumerate(cutoffs)]
    earlier = as_of(read_snapshot(tmp_path, initial.snapshot_id), queries)
    updated = as_of(read_snapshot(tmp_path, revised.snapshot_id), queries)
    expected = [
        (None, "unavailable", None),
        ({"value": 7}, None, START),
        ({"value": 7}, None, START),
        ({"value": 11}, None, correction),
        (None, "tombstone", deleted),
        (None, "tombstone", deleted),
    ]
    assert results(updated) == expected
    assert results(earlier) == [*expected[:4], expected[3], expected[3]]
    assert earlier[:4] == updated[:4]
    assert updated[0]["fact_id"] is None
    assert updated[1]["fact_id"] == updated[2]["fact_id"]
    assert updated[4]["fact_id"] == updated[5]["fact_id"]
    assert len({updated[i]["fact_id"] for i in (1, 3, 4)}) == 3


def test_snapshot_integrity(tmp_path):
    from satlab.core.replay import as_of
    from satlab.core.store import read_snapshot, write_snapshot

    key = "caf\u00e9"
    later = START + timedelta(minutes=1)
    first = dict(fact("source", key, 2, 7, START), ready_at="2025-01-01T10:00:00Z")
    second = dict(
        fact("source", key, 5, 11, later), ready_at="2025-01-01T13:01:00+03:00"
    )
    original = write_snapshot(tmp_path / "original", [first, second])
    query = [
        request("before", "source", key, START),
        request("after", "source", key, later),
    ]
    for relative, facts in [
        ("original", [first, second]),
        ("reordered", [second, first]),
        ("repeat", [second, first, second]),
    ]:
        home = tmp_path / relative
        imported = write_snapshot(home, facts)
        assert imported.snapshot_id == original.snapshot_id
        restored = read_snapshot(home, imported.snapshot_id)
        assert results(as_of(restored, query)) == [
            ({"value": 7}, None, START),
            ({"value": 11}, None, later),
        ]

    shutil.copytree(tmp_path / "original", tmp_path / "damaged")
    data = tmp_path / "damaged" / "snapshots" / original.snapshot_id / "facts.parquet"
    content = bytearray(data.read_bytes())
    content[len(content) // 2] ^= 1
    data.write_bytes(content)
    with pytest.raises(ContractError) as damaged:
        read_snapshot(tmp_path / "damaged", original.snapshot_id)
    assert damaged.value.code == "checksum_mismatch"

    with pytest.raises(ContractError) as conflict:
        write_snapshot(
            tmp_path / "original", [first, dict(first, payload={"value": 8})]
        )
    assert conflict.value.code == "revision_conflict"
    restored = read_snapshot(tmp_path / "original", original.snapshot_id)
    assert as_of(restored, query)[0]["payload"] == {"value": 7}
    assert [row["raw_times"]["ready_at"] for row in restored.facts] == [
        "2025-01-01T10:00:00Z",
        "2025-01-01T13:01:00+03:00",
    ]
    copied = write_snapshot(tmp_path / "roundtrip", restored.facts)
    assert copied.snapshot_id == original.snapshot_id


def reference(facts, query):
    decision = datetime.fromisoformat(query["decision_at"])
    latest = None
    for item in facts:
        if (item["source"], item["key"]) != (query["source"], query["key"]):
            continue
        known = datetime.fromisoformat(item["ready_at"])
        if item["published_at"] is not None:
            known = max(known, datetime.fromisoformat(item["published_at"]))
        if known <= decision and (latest is None or item["revision"] > latest[0]):
            latest = (item["revision"], known, item["payload"], item["tombstone"])
    return latest


def test_replay_matches_reference(tmp_path):
    from satlab.core.replay import as_of
    from satlab.core.store import read_snapshot, write_snapshot

    rng = random.Random(42)
    facts = []
    requests = []
    for index in range(120):
        source = ["station-a", "station-b", "station-c"][index % 3]
        key = f"site-{index // 3}"
        middle = START + timedelta(seconds=rng.randrange(12, 25))
        early = middle - timedelta(seconds=5)
        late = middle + timedelta(seconds=5)
        blocked = late + timedelta(microseconds=1)
        facts.extend(
            [
                fact(source, key, 0, index * 10, early),
                fact(source, key, 1, index * 10 + 1, late),
                fact(source, key, 3, index * 10 + 3, middle),
                fact(
                    source,
                    key,
                    7,
                    None if index % 4 == 0 else index * 10 + 7,
                    early,
                    blocked,
                ),
                fact("other", key, 99 + index, -index, middle),
            ]
        )
        for slot, when in enumerate([START, early, middle, late, blocked]):
            requests.append(request(f"{index}-{slot}", source, key, when))
        requests.append(request(f"{index}-unknown", source, "unknown", blocked))
    rng.shuffle(facts)
    rng.shuffle(requests)

    written = write_snapshot(tmp_path, facts)
    snapshot = read_snapshot(tmp_path, written.snapshot_id)
    fact_ids = {
        (item["source"], item["key"], item["revision"]): item["fact_id"]
        for item in snapshot.facts
    }
    assert len(set(fact_ids.values())) == len(facts)
    expected = []
    for query in requests:
        result = reference(facts, query)
        if result is None:
            expected.append((None, "unavailable", None, None))
            continue
        revision, known, payload, tombstone = result
        fact_id = fact_ids[query["source"], query["key"], revision]
        expected.append((payload, "tombstone" if tombstone else None, known, fact_id))

    actual = as_of(snapshot, requests)
    assert [(r["row_id"], r["source"], r["key"], r["decision_at"]) for r in actual] == [
        (q["row_id"], q["source"], q["key"], datetime.fromisoformat(q["decision_at"]))
        for q in requests
    ]
    assert [
        (r["payload"], r["reason"], r["known_at"], r["fact_id"]) for r in actual
    ] == expected
