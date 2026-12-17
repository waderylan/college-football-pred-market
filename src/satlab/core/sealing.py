"""Immutable capture exports with verified files and a layout-independent digest."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from satlab.core.journal import Journal
from satlab.core.store import canonical_json


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _logical(rows):
    return _digest(canonical_json(rows).encode())


def _hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _encode(journal, through):
    if not journal.path.is_file():
        raise ValueError("No recording to seal")
    with journal._connect() as db:
        db.execute("BEGIN")
        session = dict(db.execute("SELECT * FROM sessions").fetchone())
        high = db.execute("SELECT coalesce(max(seq),0) FROM events").fetchone()[0]
        if through is not None and (
            type(through) is not int or not 0 < through <= high
        ):
            raise ValueError("Recording prefix is out of bounds")
        high = high if through is None else through
        if high == 0:
            raise ValueError("Recording has no observations")
        rows = [
            dict(row)
            for row in db.execute(
                """SELECT events.*, provenance, parser_version FROM events JOIN packets
                   USING(packet_id) WHERE seq <= ? ORDER BY seq""",
                (high,),
            )
        ]
        # A prefix includes the full packet that supplied each committed event.
        # Metadata-only packets through the last included receipt preserve gaps.
        packet_limit = (
            db.execute(
                """SELECT max(packets.rowid) FROM packets JOIN events USING(packet_id)
                   WHERE events.seq <= ?""",
                (high,),
            ).fetchone()[0]
            if through is not None
            else db.execute("SELECT max(rowid) FROM packets").fetchone()[0]
        )
        packets = [
            dict(row)
            for row in db.execute(
                "SELECT * FROM packets WHERE rowid <= ? ORDER BY ready_at,rowid",
                (packet_limit,),
            )
        ]
        gaps = [
            dict(row)
            for row in db.execute(
                """SELECT issues.* FROM issues JOIN packets USING(packet_id)
                   WHERE packets.rowid <= ? ORDER BY issue_id""",
                (packet_limit,),
            )
        ]
        bodies = {
            digest: bytes(body)
            for digest, body in db.execute(
                """SELECT digest,body FROM raw_contents WHERE digest IN
                   (SELECT raw_digest FROM packets WHERE rowid <= ?)""",
                (packet_limit,),
            )
        }
    for row in rows:
        row["payload"] = json.loads(row["payload"])
        row["upstream_seq"] = json.loads(row["upstream_seq"])
        row["tombstone"] = bool(row["tombstone"])
    path = journal.path.with_name("forecasts.sqlite")
    forecasts = []
    if path.is_file() and not path.is_symlink():
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='forecasts'"
            ).fetchone()
            if exists:
                forecasts = [
                    json.loads(body) | {"game_id": game}
                    for game, body in db.execute(
                        "SELECT game_id,body FROM forecasts WHERE decision_seq <= ? ORDER BY key",
                        (high,),
                    )
                ]
    return (
        {"events": rows, "packets": packets, "issues": gaps, "forecasts": forecasts},
        bodies,
        session,
    )


def seal(home, recording, through=None):
    journal = Journal(home, recording)
    data, bodies, session = _encode(journal, through)
    events = data["events"]
    meta = {
        "schema": 1,
        "recording": recording,
        "config_digest": session["config_digest"],
        "reducer": "cfb-v1",
        "time_basis": "known_at,seq",
        "first_seq": events[0]["seq"],
        "last_seq": events[-1]["seq"],
        "parser_versions": sorted({p["parser_version"] for p in data["packets"]}),
        "provenance": sorted({p["provenance"] for p in data["packets"]}),
        "content_sha256": _logical(data),
        "raw_sha256": sorted(bodies),
        "counts": {key: len(value) for key, value in data.items()},
    }
    key = _logical(meta)
    root = journal.directory / "snapshots"
    if root.is_symlink():
        raise ValueError("Invalid snapshot root")
    root.mkdir(exist_ok=True)
    target = root / key
    if target.exists():
        return load(home, recording, key)[0]
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        files = {}
        for name, values in data.items():
            partitions = {}
            for index, row in enumerate(values):
                part = (
                    (row["kind"], row["known_at"][:10])
                    if name == "events"
                    else (name, "all")
                )
                partitions.setdefault(part, []).append(
                    {"ordinal": index, "record": canonical_json(row)}
                )
            paths = []
            for index, (_, items) in enumerate(sorted(partitions.items())):
                # Partition labels live in the manifest-independent row data.
                rel = f"{name}-{index:05d}.parquet"
                pl.DataFrame(items).write_parquet(stage / rel)
                paths.append(rel)
            files[name] = paths
        raw_file = "raw.parquet" if bodies else None
        if raw_file:
            for digest, body in bodies.items():
                if _digest(body) != digest:
                    raise ValueError("Raw payload digest mismatch")
            pl.DataFrame(
                {"digest": sorted(bodies), "body": [bodies[k] for k in sorted(bodies)]}
            ).write_parquet(stage / raw_file)
        paths = [name for names in files.values() for name in names]
        if raw_file:
            paths.append(raw_file)
        manifest = meta | {
            "snapshot": key,
            "partitions": files,
            "files": {name: _hash(stage / name) for name in paths},
        }
        (stage / "manifest.json").write_text(canonical_json(manifest), encoding="utf8")
        try:
            stage.rename(target)
        except OSError:
            if not target.is_dir():
                raise
    return load(home, recording, key)[0]


def load(home, recording, snapshot):
    journal = Journal(home, recording)
    if not isinstance(snapshot, str) or not re.fullmatch("[0-9a-f]{64}", snapshot):
        raise ValueError("Invalid recording snapshot ID")
    root = journal.directory / "snapshots"
    folder = root / snapshot
    if (
        root.is_symlink()
        or folder.is_symlink()
        or (folder / "manifest.json").is_symlink()
    ):
        raise ValueError("Invalid snapshot path")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    meta = {
        k: v
        for k, v in manifest.items()
        if k not in ("snapshot", "partitions", "files")
    }
    if (
        manifest["snapshot"] != snapshot
        or _logical(meta) != snapshot
        or meta["schema"] != 1
    ):
        raise ValueError("Snapshot manifest checksum mismatch")
    expected = set(manifest["files"])
    declared = {p for group in manifest["partitions"].values() for p in group}
    if meta["raw_sha256"]:
        declared.add("raw.parquet")
    if expected != declared:
        raise ValueError("Snapshot file inventory mismatch")
    for name, sha in manifest["files"].items():
        if not re.fullmatch(r"(?:[a-z]+-\d{5}|raw)\.parquet", name):
            raise ValueError("Invalid snapshot file name")
        path = folder / name
        if path.is_symlink() or _hash(path) != sha:
            raise ValueError("Snapshot file checksum mismatch")
    if meta["raw_sha256"]:
        raw = pl.read_parquet(folder / "raw.parquet").rows()
        if sorted(d for d, _ in raw) != meta["raw_sha256"] or any(
            _digest(body) != d for d, body in raw
        ):
            raise ValueError("Raw payload checksum mismatch")
    data = {}
    for group, names in manifest["partitions"].items():
        items = []
        for name in names:
            items.extend(pl.read_parquet(folder / name).iter_rows())
        data[group] = [json.loads(body) for _, body in sorted(items)]
    if _logical(data) != meta["content_sha256"]:
        raise ValueError("Snapshot logical checksum mismatch")
    return manifest, data


def verify(home, recording, snapshot):
    """Reconstruct the event sequence and report reproducible prefix hashes."""
    from satlab.core.timeline import Timeline, reduce_revisions

    manifest, data = load(home, recording, snapshot)
    replay = Timeline(tuple(data["events"]), reduce_revisions, {})
    trace = hashlib.sha256()
    for event in replay.events:
        if not replay.step():
            raise ValueError(f"Replay stopped at sequence {event['seq']}")
        current = replay.state[(event["source"], event["kind"], event["entity_key"])]
        trace.update(canonical_json([event["seq"], current["digest"]]).encode())
        trace.update(b"\n")
    return manifest | {"verified": True, "replay_sha256": trace.hexdigest()}
