"""Local, append-only observation journal for a single recording."""

import errno
import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Callable, Iterable
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from satlab.core.contracts import ContractError
from satlab.core.store import canonical_json, key_string, timestamp

if os.name == "nt":
    import msvcrt
else:
    import fcntl

SCHEMA_VERSION = 1
_RECORDING_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_RESERVED_ID = re.compile(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", re.IGNORECASE)
_Time = datetime | str

_SCHEMA = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    config TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    state TEXT NOT NULL,
    stop_requested INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE raw_contents (
    digest TEXT PRIMARY KEY,
    body BLOB NOT NULL
);
CREATE TABLE packets (
    packet_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    request_id TEXT NOT NULL,
    connection_id TEXT,
    received_at TEXT NOT NULL,
    ready_at TEXT NOT NULL,
    status TEXT NOT NULL,
    digest TEXT NOT NULL,
    byte_count INTEGER NOT NULL,
    raw_digest TEXT REFERENCES raw_contents(digest),
    parser_version TEXT NOT NULL,
    provenance TEXT NOT NULL,
    rights TEXT NOT NULL
);
CREATE INDEX packets_source_receipt ON packets(source, received_at);
CREATE TABLE events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    packet_id TEXT NOT NULL REFERENCES packets(packet_id),
    source TEXT NOT NULL,
    kind TEXT NOT NULL,
    entity_key TEXT NOT NULL,
    game_id TEXT,
    contract_id TEXT,
    revision INTEGER NOT NULL,
    upstream_seq TEXT,
    event_at TEXT,
    published_at TEXT,
    received_at TEXT NOT NULL,
    ready_at TEXT NOT NULL,
    known_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    digest TEXT NOT NULL,
    tombstone INTEGER NOT NULL,
    UNIQUE(source, kind, entity_key, revision)
);
CREATE INDEX events_game ON events(game_id, known_at, seq);
CREATE INDEX events_contract ON events(contract_id, known_at, seq);
CREATE INDEX events_kind ON events(kind, source, entity_key, revision);
CREATE INDEX events_visibility ON events(known_at, seq);
CREATE TABLE cursors (
    source TEXT PRIMARY KEY,
    packet_id TEXT NOT NULL REFERENCES packets(packet_id),
    value TEXT NOT NULL
);
CREATE TABLE issues (
    issue_id INTEGER PRIMARY KEY,
    packet_id TEXT NOT NULL REFERENCES packets(packet_id),
    reason TEXT NOT NULL,
    detail TEXT NOT NULL,
    game_id TEXT,
    contract_id TEXT
);
CREATE INDEX issues_packet ON issues(packet_id);
"""


@dataclass(frozen=True)
class Packet:
    source: str
    request_id: str
    received_at: _Time
    ready_at: _Time
    status: str = "ok"
    raw: bytes | None = None
    retain_raw: bool = False
    connection_id: str | None = None
    parser_version: str = "1"
    provenance: str = "observed"
    rights: dict | str | None = None


@dataclass(frozen=True)
class Event:
    kind: str
    entity_key: str
    payload: object
    game_id: str | None = None
    contract_id: str | None = None
    event_at: _Time | None = None
    published_at: _Time | None = None
    upstream_seq: int | str | None = None
    tombstone: bool = False
    known_at: _Time | None = None


@dataclass(frozen=True)
class Issue:
    reason: str
    detail: object = None
    game_id: str | None = None
    contract_id: str | None = None


class WriterBusy(ContractError):
    def __init__(self, recording_id: str):
        super().__init__("writer_busy", recording_id, 4)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _iso(value: _Time, field: str) -> str:
    return timestamp(value, field).isoformat(timespec="microseconds")


def _optional_time(value: _Time | None, field: str) -> str | None:
    return None if value is None else _iso(value, field)


def _optional_key(value: str | None, field: str) -> str | None:
    return None if value is None else key_string(value, field)


def _event_row(event: Event, received: str, ready: str, provenance: str) -> dict:
    published = _optional_time(event.published_at, "published_at")
    supplied = _optional_time(event.known_at, "known_at")
    if type(event.tombstone) is not bool:
        raise ContractError("invalid_tombstone", event.entity_key)
    if event.upstream_seq is not None and type(event.upstream_seq) not in (int, str):
        raise ContractError("invalid_upstream_seq", event.entity_key)
    content = {
        "game_id": _optional_key(event.game_id, "game_id"),
        "contract_id": _optional_key(event.contract_id, "contract_id"),
        "event_at": _optional_time(event.event_at, "event_at"),
        "published_at": published,
        "payload": canonical_json(event.payload),
        "tombstone": int(event.tombstone),
    }
    return {
        "kind": key_string(event.kind, "kind"),
        "entity_key": key_string(event.entity_key, "entity_key"),
        "upstream_seq": canonical_json(event.upstream_seq),
        "received_at": received,
        "ready_at": ready,
        "known_at": max(ready, published or ready, supplied or ready),
        "digest": _sha(canonical_json([content, provenance]).encode()),
        **content,
    }


def _decode_event(row: sqlite3.Row | dict) -> dict:
    event = dict(row)
    for field in ("payload", "upstream_seq"):
        event[field] = json.loads(event[field])
    event["tombstone"] = bool(event["tombstone"])
    return event


class Journal:
    def __init__(self, home: Path | str, recording_id: str):
        if (
            not isinstance(recording_id, str)
            or not _RECORDING_ID.fullmatch(recording_id)
            or _RESERVED_ID.fullmatch(recording_id)
        ):
            raise ContractError("invalid_recording_id", str(recording_id))
        self.id = recording_id
        self.home = Path(home).resolve()
        self.directory = self.home / "recordings" / recording_id
        self.path = self.directory / "journal.sqlite3"
        self._lease_path = self.directory / "writer.lock"
        self._check_paths()

    def _check_paths(self) -> None:
        for path in (
            self.directory,
            self.path,
            self._lease_path,
            self.path.with_name(self.path.name + "-wal"),
            self.path.with_name(self.path.name + "-shm"),
        ):
            if path.is_symlink() or path.resolve() != path:
                raise ContractError("invalid_recording_path", self.id, 4)

    @contextmanager
    def _lease(self):
        with self._lease_path.open("a+b") as handle:
            handle.seek(0)
            try:
                if os.name == "nt":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                raise WriterBusy(self.id) from exc
            yield

    @contextmanager
    def _connect(self, *, create: bool = False, writable: bool = False):
        self._check_paths()
        mode = "rwc" if create else "rw" if writable else "ro"
        with closing(
            sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True)
        ) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if create and version == 0:
                if db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                    raise ContractError("unsupported_schema_version", self.id, 4)
                db.execute("PRAGMA journal_mode = WAL")
                db.executescript(
                    f"BEGIN IMMEDIATE; {_SCHEMA} PRAGMA user_version = {SCHEMA_VERSION}; COMMIT;"
                )
                version = SCHEMA_VERSION
            if version != SCHEMA_VERSION:
                raise ContractError("unsupported_schema_version", self.id, 4)
            session = db.execute("SELECT id FROM sessions").fetchone()
            if session is not None and session["id"] != self.id:
                raise ContractError("recording_id_conflict", self.id, 4)
            yield db

    @contextmanager
    def writer(self, config: dict | None = None):
        self._check_paths()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._check_paths()
        with self._lease(), self._connect(create=True, writable=True) as db:
            encoded = canonical_json(config if config is not None else {})
            digest = _sha(encoded.encode())
            with db:
                previous = db.execute("SELECT * FROM sessions").fetchone()
                if previous is None:
                    db.execute(
                        "INSERT INTO sessions VALUES (?, ?, ?, 'running', 0)",
                        (self.id, encoded, digest),
                    )
                else:
                    if config is not None and digest != previous["config_digest"]:
                        raise ContractError("recording_config_conflict", self.id, 4)
                    db.execute(
                        "UPDATE sessions SET state = 'running', stop_requested = 0"
                    )
            try:
                yield JournalWriter(db)
            except BaseException:
                with suppress(sqlite3.Error), db:
                    db.execute("UPDATE sessions SET state = 'interrupted'")
                raise
            else:
                with db:
                    db.execute("UPDATE sessions SET state = 'stopped'")

    def request_stop(self) -> dict:
        if self.path.exists():
            with self._connect(writable=True) as db, db:
                db.execute(
                    "UPDATE sessions SET stop_requested = 1 WHERE state = 'running'"
                )
        return self.status()

    def status(self) -> dict:
        result = {
            "id": self.id,
            "state": "missing",
            "running": False,
            "stop_requested": False,
            "config_digest": None,
            "packet_count": 0,
            "event_count": 0,
            "last_seq": 0,
            "bytes": 0,
            "latest_receipt": None,
            "reason_counts": {},
            "cursors": {},
            "sources": {},
        }
        if not self.path.exists():
            return result
        with self._connect() as db:
            db.execute("BEGIN")
            session = db.execute("SELECT * FROM sessions").fetchone()
            if session is None:
                return result
            event_count, last_seq = db.execute(
                "SELECT count(*), coalesce(max(seq), 0) FROM events"
            ).fetchone()
            result.update(
                state=session["state"],
                stop_requested=bool(session["stop_requested"]),
                config_digest=session["config_digest"],
                event_count=event_count,
                last_seq=last_seq,
                reason_counts=dict(
                    db.execute(
                        "SELECT reason, count(*) FROM issues GROUP BY reason"
                    ).fetchall()
                ),
                cursors={
                    source: json.loads(value)
                    for source, value in db.execute("SELECT source, value FROM cursors")
                },
            )
            for source, count, size, receipt, status in db.execute("""
                SELECT source, packet_count, byte_count, received_at, status FROM (
                    SELECT source, received_at, status,
                        count(*) OVER (PARTITION BY source) AS packet_count,
                        sum(byte_count) OVER (PARTITION BY source) AS byte_count,
                        row_number() OVER (PARTITION BY source ORDER BY received_at DESC, rowid DESC) AS rank
                    FROM packets
                ) WHERE rank = 1
                """):
                result["sources"][source] = {
                    "packet_count": count,
                    "byte_count": size,
                    "latest_receipt": receipt,
                    "status": status,
                }
            for source, reason, count in db.execute("""
                SELECT packets.source, issues.reason, count(*)
                FROM issues JOIN packets USING(packet_id) GROUP BY packets.source, issues.reason
                """):
                result["sources"][source].setdefault("reason_counts", {})[reason] = (
                    count
                )
            result["packet_count"] = sum(
                source["packet_count"] for source in result["sources"].values()
            )
            result["bytes"] = sum(
                source["byte_count"] for source in result["sources"].values()
            )
            result["latest_receipt"] = max(
                (source["latest_receipt"] for source in result["sources"].values()),
                default=None,
            )
        if result["state"] == "running":
            try:
                with self._lease(), self._connect() as db:
                    state = db.execute("SELECT state FROM sessions").fetchone()[0]
                    result["state"] = "interrupted" if state == "running" else state
            except WriterBusy:
                result["running"] = True
                if result["stop_requested"]:
                    result["state"] = "stopping"
        return result

    def packet_health(self, source: str, request_id: str, *, at: _Time) -> dict | None:
        """Find receipt health for a specific polling request, including unchanged packets."""
        if not self.path.exists():
            return None
        with self._connect() as db:
            row = db.execute(
                """SELECT status, received_at, ready_at FROM packets
                   WHERE source = ? AND request_id = ? AND ready_at <= ?
                   ORDER BY received_at DESC, rowid DESC LIMIT 1""",
                (source, request_id, _iso(at, "packet health")),
            ).fetchone()
        return dict(row) if row else None

    def events(
        self,
        *,
        as_of: tuple[_Time, int] | None = None,
        game_id: str | None = None,
        contract_id: str | None = None,
        kinds: tuple[str, ...] | None = None,
    ) -> list[dict]:
        """Read observation history within an optional committed visibility boundary."""
        return self._events(as_of, game_id, contract_id, kinds, latest=False)

    def latest(
        self,
        *,
        as_of: tuple[_Time, int] | None = None,
        game_id: str | None = None,
        contract_id: str | None = None,
        kinds: tuple[str, ...] | None = None,
    ) -> list[dict]:
        """Project the latest eligible revision per identity, hiding tombstones."""
        return self._events(as_of, game_id, contract_id, kinds, latest=True)

    def _events(
        self, as_of, game_id, contract_id, kinds, *, latest: bool
    ) -> list[dict]:
        if not self.path.exists():
            return []
        eligible_predicates = []
        parameters = []
        if as_of is not None:
            known_at, seq = as_of
            if type(seq) is not int or not 0 <= seq < 2**63:
                raise ContractError("invalid_sequence", self.id)
            # The sequence also excludes later commits with backdated timestamps.
            eligible_predicates.extend(("known_at <= ?", "seq <= ?"))
            parameters.extend((_iso(known_at, "known_at"), seq))
        if kinds is not None:
            if not kinds:
                return []
            eligible_predicates.append(f"kind IN ({', '.join('?' for _ in kinds)})")
            parameters.extend(kinds)
        visibility = " AND ".join(eligible_predicates) or "1"
        eligible = f"SELECT * FROM events WHERE {visibility}"
        predicates = []
        if latest:
            eligible = f"""
                SELECT *, row_number() OVER (
                    PARTITION BY source, kind, entity_key ORDER BY revision DESC
                ) AS rank FROM ({eligible})
                """
            predicates.extend(("rank = 1", "tombstone = 0"))
        for column, value in (("game_id", game_id), ("contract_id", contract_id)):
            if value is not None:
                predicates.append(f"{column} = ?")
                parameters.append(value)
        where = " AND ".join(predicates) or "1"
        with self._connect() as db:
            rows = db.execute(
                f"""SELECT eligible.*, provenance, parser_version FROM ({eligible}) AS eligible
                    JOIN packets USING(packet_id) WHERE {where} ORDER BY eligible.known_at, eligible.seq""",
                parameters,
            )
            result = [_decode_event(row) for row in rows]
        for event in result:
            event.pop("rank", None)
        return result


class JournalWriter:
    def __init__(self, db: sqlite3.Connection):
        self._db = db

    def should_stop(self) -> bool:
        return bool(
            self._db.execute("SELECT stop_requested FROM sessions").fetchone()[0]
        )

    def cursor(self, source: str):
        row = self._db.execute(
            "SELECT value FROM cursors WHERE source = ?", (source,)
        ).fetchone()
        return json.loads(row["value"]) if row is not None else None

    def record(
        self,
        packet: Packet,
        events: Iterable[Event] = (),
        issues: Iterable[Issue] = (),
        cursor=None,
        *,
        before_cursor: Callable[[], None] | None = None,
    ) -> list[dict]:
        source = key_string(packet.source, "source")
        request_id = key_string(packet.request_id, "request_id")
        connection_id = _optional_key(packet.connection_id, "connection_id")
        received = _iso(packet.received_at, "received_at")
        ready = _iso(packet.ready_at, "ready_at")
        if ready < received:
            raise ContractError("invalid_availability", request_id)
        if packet.provenance not in ("observed", "reconstructed", "synthetic"):
            raise ContractError("invalid_provenance", request_id)
        packet_id = _sha(
            canonical_json([source, connection_id, request_id, received]).encode()
        )
        rows = [
            _event_row(event, received, ready, packet.provenance) for event in events
        ]
        issue_rows = [
            (
                packet_id,
                key_string(issue.reason, "reason"),
                canonical_json(issue.detail),
                _optional_key(issue.game_id, "game_id"),
                _optional_key(issue.contract_id, "contract_id"),
            )
            for issue in issues
        ]
        content = packet.raw
        digest = _sha(
            content
            if content is not None
            else canonical_json([[row["digest"] for row in rows], issue_rows]).encode()
        )
        retained = digest if packet.retain_raw and content is not None else None
        status = key_string(packet.status, "status")
        parser = key_string(packet.parser_version, "parser_version")
        db = self._db
        with db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT digest FROM packets WHERE packet_id = ?", (packet_id,)
            ).fetchone()
            if previous is not None:
                if previous["digest"] != digest:
                    raise ContractError("packet_conflict", request_id, 4)
                return []
            if retained is not None:
                db.execute(
                    "INSERT OR IGNORE INTO raw_contents VALUES (?, ?)",
                    (retained, content),
                )
            db.execute(
                "INSERT INTO packets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    packet_id,
                    source,
                    request_id,
                    connection_id,
                    received,
                    ready,
                    status,
                    digest,
                    len(content) if content is not None else 0,
                    retained,
                    parser,
                    packet.provenance,
                    canonical_json(packet.rights),
                ),
            )
            appended = self._append_events(
                packet_id, source, rows, packet.provenance, parser
            )
            db.executemany(
                "INSERT INTO issues(packet_id, reason, detail, game_id, contract_id) VALUES (?, ?, ?, ?, ?)",
                issue_rows,
            )
            if before_cursor is not None:
                before_cursor()
            if cursor is not None:
                db.execute(
                    """
                    INSERT INTO cursors VALUES (?, ?, ?)
                    ON CONFLICT(source) DO UPDATE SET packet_id = excluded.packet_id, value = excluded.value
                    """,
                    (source, packet_id, canonical_json(cursor)),
                )
        return appended

    def _append_events(self, packet_id, source, rows, provenance, parser) -> list[dict]:
        appended = []
        for row in rows:
            previous = self._db.execute(
                """SELECT revision, digest FROM events
                   WHERE source = ? AND kind = ? AND entity_key = ?
                   ORDER BY revision DESC LIMIT 1""",
                (source, row["kind"], row["entity_key"]),
            ).fetchone()
            if previous is not None and previous["digest"] == row["digest"]:
                continue
            event = {
                **row,
                "packet_id": packet_id,
                "source": source,
                "revision": previous["revision"] + 1 if previous is not None else 1,
            }
            cursor = self._db.execute(
                """
                INSERT INTO events(
                    packet_id, source, kind, entity_key, game_id, contract_id,
                    revision, upstream_seq, event_at, published_at, received_at,
                    ready_at, known_at, payload, digest, tombstone
                ) VALUES (
                    :packet_id, :source, :kind, :entity_key, :game_id, :contract_id,
                    :revision, :upstream_seq, :event_at, :published_at, :received_at,
                    :ready_at, :known_at, :payload, :digest, :tombstone
                )
                """,
                event,
            )
            appended.append(
                _decode_event(
                    {
                        **event,
                        "seq": cursor.lastrowid,
                        "provenance": provenance,
                        "parser_version": parser,
                    }
                )
            )
        return appended
