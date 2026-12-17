import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from satlab.core.contracts import ContractError, unique_key, utc

SCHEMA_VERSION = 1
ID_PATTERN = re.compile(r"[0-9a-f]{64}")
TIME_FIELDS = (
    "event_at",
    "published_at",
    "received_at",
    "ready_at",
    "assumed_available_at",
)
FRAME_SCHEMA = {
    "source": pl.String,
    "key": pl.String,
    "revision": pl.UInt64,
    **dict.fromkeys(TIME_FIELDS, pl.Datetime("us", "UTC")),
    "payload": pl.String,
    "provenance": pl.String,
    "tombstone": pl.Boolean,
    "raw_times": pl.String,
}


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: str
    manifest: dict
    facts: tuple[dict, ...]


def canonical_json(value) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
        default=_time_string,
    )


def _time_string(value) -> str:
    if isinstance(value, datetime):
        return value.isoformat(timespec="microseconds")
    raise TypeError(type(value).__name__)


def _digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _snapshot_id(value) -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ContractError("invalid_snapshot_id", str(value))
    return value


def _directory(home: Path, snapshot_id: str) -> Path:
    root = Path(home) / "snapshots"
    directory = root / _snapshot_id(snapshot_id)
    if directory.resolve() != root.resolve() / snapshot_id or directory.is_symlink():
        raise ContractError("invalid_snapshot_path", snapshot_id, 4)
    return directory


def key_string(value, field: str) -> str:
    if not isinstance(value, str):
        raise ContractError("invalid_key", field)
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise ContractError("invalid_key", field) from exc
    return unique_key(value, set(), field)


def timestamp(value, field: str) -> datetime:
    if isinstance(value, datetime):
        value = value.isoformat()
    if not isinstance(value, str):
        raise ContractError("invalid_time", field)
    return utc(value, field)


def _normalize(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ContractError("invalid_fact", "fact")
    source = key_string(raw.get("source"), "source")
    key = key_string(raw.get("key"), "key")
    identity = f"{source}/{key}"
    revision = raw.get("revision")
    if type(revision) is not int or not 0 <= revision < 2**64:
        raise ContractError("invalid_revision", identity)
    identity += f"/{revision}"
    provenance = raw.get("provenance")
    if provenance not in ("observed", "reconstructed", "synthetic"):
        raise ContractError("invalid_provenance", identity)
    required = {"event_at"}
    if provenance == "reconstructed":
        required.add("assumed_available_at")
    else:
        required.update(("ready_at", "received_at"))
        if raw.get("assumed_available_at") is not None:
            raise ContractError("unexpected_assumed_availability", identity)
    times = {}
    originals = {}
    raw_times = raw.get("raw_times", {})
    if not isinstance(raw_times, dict) or raw_times.keys() - set(TIME_FIELDS):
        raise ContractError("invalid_raw_times", identity)
    for field in TIME_FIELDS:
        value = raw.get(field)
        field_key = f"{identity}.{field}"
        if value is None and field not in required:
            times[field] = None
        else:
            times[field] = timestamp(value, field_key)
            originals[field] = (
                value.isoformat() if isinstance(value, datetime) else value
            )
        if field in raw_times:
            original = raw_times[field]
            if (
                not isinstance(original, str)
                or timestamp(original, field_key) != times[field]
            ):
                raise ContractError("invalid_raw_times", field_key)
            originals[field] = original
    ready, received = times["ready_at"], times["received_at"]
    if (ready is None) != (received is None) or (
        ready is not None and ready < received
    ):
        raise ContractError("invalid_availability", identity)
    tombstone = raw.get("tombstone", "payload" in raw and raw["payload"] is None)
    if type(tombstone) is not bool or ("payload" not in raw and not tombstone):
        raise ContractError("invalid_payload", identity)
    try:
        payload = canonical_json(raw.get("payload"))
        payload.encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ContractError("invalid_payload", identity) from exc
    return {
        "source": source,
        "key": key,
        "revision": revision,
        **times,
        "payload": payload,
        "provenance": provenance,
        "tombstone": tombstone,
        "raw_times": canonical_json(originals),
    }


def _rows(facts: Iterable[dict]) -> list[dict]:
    rows = {}
    for raw in facts:
        row = _normalize(raw)
        identity = (row["source"], row["key"], row["revision"])
        previous = rows.setdefault(identity, row)
        if previous != row:
            raise ContractError("revision_conflict", "/".join(map(str, identity)), 4)
    return [rows[identity] for identity in sorted(rows)]


def _content_id(rows: list[dict], parser_version: str) -> str:
    return _digest(
        {
            "schema_version": SCHEMA_VERSION,
            "parser_version": parser_version,
            "rows": rows,
        }
    )


def _provenance(rows: list[dict]) -> dict[str, int]:
    counts = {}
    for row in rows:
        kind = row["provenance"]
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def write_snapshot(
    home: Path,
    facts: Iterable[dict],
    *,
    parser_version: str = "1",
    parent_ids: Iterable[str] = (),
) -> Snapshot:
    parser_version = key_string(parser_version, "parser_version")
    parents = sorted({_snapshot_id(parent) for parent in parent_ids})
    rows = _rows(facts)
    snapshot_id = _content_id(rows, parser_version)
    if snapshot_id in parents:
        raise ContractError("invalid_parent_id", snapshot_id)
    directory = _directory(home, snapshot_id)
    try:
        if directory.exists():
            existing = read_snapshot(home, snapshot_id)
            if existing.manifest["parent_ids"] != parents:
                raise ContractError("parent_conflict", snapshot_id, 4)
            return existing
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as staging:
            staged = Path(staging)
            data = staged / "facts.parquet"
            pl.DataFrame(rows, schema=FRAME_SCHEMA).write_parquet(data)
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "parser_version": parser_version,
                "content_id": snapshot_id,
                "row_count": len(rows),
                "byte_checksum": _checksum(data),
                "provenance": _provenance(rows),
                "parent_ids": parents,
            }
            (staged / "manifest.json").write_text(
                canonical_json(manifest), encoding="utf-8"
            )
            result = _read_directory(staged, snapshot_id)
            staged.rename(directory)
            return result
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise ContractError("write_failed", snapshot_id, 4) from exc


def read_snapshot(home: Path, snapshot_id: str) -> Snapshot:
    return _read_directory(_directory(home, snapshot_id), snapshot_id)


def _read_directory(directory: Path, snapshot_id: str) -> Snapshot:
    manifest_file = directory / "manifest.json"
    data = directory / "facts.parquet"
    try:
        if manifest_file.is_symlink() or data.is_symlink():
            raise ContractError("invalid_snapshot_path", snapshot_id, 4)
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if (
            type(manifest["schema_version"]) is not int
            or manifest["schema_version"] != SCHEMA_VERSION
        ):
            raise ContractError("unsupported_schema_version", snapshot_id, 4)
        parser_version = key_string(manifest["parser_version"], "parser_version")
        parents = manifest["parent_ids"]
        if not isinstance(parents, list) or parents != sorted(
            {_snapshot_id(p) for p in parents}
        ):
            raise ValueError("invalid parents")
        if snapshot_id in parents or manifest["content_id"] != snapshot_id:
            raise ValueError("invalid identity")
        if manifest["byte_checksum"] != _checksum(data):
            raise ContractError("checksum_mismatch", snapshot_id, 4)
        frame = pl.read_parquet(data)
        if frame.schema != FRAME_SCHEMA or type(manifest["row_count"]) is not int:
            raise ValueError("invalid data schema")
        rows = frame.to_dicts()
        facts = tuple(_decode(row) for row in rows)
        if (
            rows != _rows(facts)
            or len(rows) != manifest["row_count"]
            or manifest["provenance"] != _provenance(rows)
            or _content_id(rows, parser_version) != snapshot_id
        ):
            raise ValueError("invalid snapshot content")
    except ContractError as exc:
        if exc.status == 4:
            raise
        raise ContractError("invalid_snapshot", snapshot_id, 4) from exc
    except (OSError, ValueError, TypeError, KeyError, pl.exceptions.PolarsError) as exc:
        raise ContractError("invalid_snapshot", snapshot_id, 4) from exc
    return Snapshot(snapshot_id, manifest, facts)


def _decode(row: dict) -> dict:
    return {
        **row,
        "raw_times": json.loads(row["raw_times"]),
        "payload": json.loads(row["payload"]),
        "fact_id": _digest(row),
        "known_at": max(
            row[field]
            for field in ("ready_at", "published_at", "assumed_available_at")
            if row[field] is not None
        ),
    }
