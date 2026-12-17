"""Immutable feature partitions backed by the snapshot ledger."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from satlab.core.contracts import ContractError
from satlab.core.store import ID_PATTERN, read_snapshot, write_snapshot

PARSER_VERSION = "features.1"


def _marker(home: Path, feature_id: str) -> Path:
    if not isinstance(feature_id, str) or not ID_PATTERN.fullmatch(feature_id):
        raise ContractError("invalid_feature_id", str(feature_id))
    return Path(home) / "feature-cache" / f"{feature_id}.json"


def read_partition(
    home: Path, feature_id: str, parent_id: str, provenance: dict
) -> list[dict] | None:
    marker = _marker(home, feature_id)
    if not marker.exists() and not marker.is_symlink():
        return None
    try:
        if marker.is_symlink():
            raise ValueError("partition marker is a symlink")
        partition_id = json.loads(marker.read_text(encoding="utf-8"))["snapshot_id"]
        partition = read_snapshot(home, partition_id)
        if partition.manifest["parser_version"] != PARSER_VERSION or partition.manifest[
            "parent_ids"
        ] != [parent_id]:
            raise ValueError("invalid partition manifest")
        metadata = [
            fact for fact in partition.facts if fact["source"] == "feature.partition"
        ]
        if len(metadata) != 1 or metadata[0]["payload"] != {
            "feature_id": feature_id,
            "provenance": provenance,
        }:
            raise ValueError("invalid feature identity")
        rows = [
            fact["payload"]
            for fact in partition.facts
            if fact["source"] == "feature.rows"
        ]
        if len(rows) + 1 != len(partition.facts) or any(
            not isinstance(row, dict) for row in rows
        ):
            raise ValueError("unexpected feature records")
    except ContractError as exc:
        if exc.status == 4:
            raise
        raise ContractError("invalid_feature_partition", feature_id, 4) from exc
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ContractError("invalid_feature_partition", feature_id, 4) from exc
    return rows


def write_partition(
    home: Path, feature_id: str, parent_id: str, provenance: dict, rows: list[dict]
) -> None:
    """Publish the lookup marker after the Parquet snapshot has been validated."""
    marker = _marker(home, feature_id)
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        facts = [
            {
                "source": "feature.rows",
                "key": row["row_id"],
                "revision": 0,
                "event_at": row["decision_at"],
                "received_at": row["decision_at"],
                "ready_at": row["decision_at"],
                "payload": row,
                "provenance": "synthetic",
            }
            for row in rows
        ]
        facts.append(
            {
                "source": "feature.partition",
                "key": feature_id,
                "revision": 0,
                "event_at": "1970-01-01T00:00:00Z",
                "received_at": "1970-01-01T00:00:00Z",
                "ready_at": "1970-01-01T00:00:00Z",
                "payload": {"feature_id": feature_id, "provenance": provenance},
                "provenance": "synthetic",
            }
        )
        snapshot = write_snapshot(
            home, facts, parser_version=PARSER_VERSION, parent_ids=(parent_id,)
        )
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=marker.parent, delete=False
        ) as stream:
            staged = Path(stream.name)
            try:
                json.dump({"snapshot_id": snapshot.snapshot_id}, stream)
            except OSError:
                stream.close()
                staged.unlink(missing_ok=True)
                raise
        try:
            staged.rename(marker)
        except OSError:
            if not marker.exists() or json.loads(
                marker.read_text(encoding="utf-8")
            ) != {"snapshot_id": snapshot.snapshot_id}:
                raise
        finally:
            staged.unlink(missing_ok=True)
    except (OSError, ValueError) as exc:
        if isinstance(exc, ContractError):
            raise
        raise ContractError("feature_write_failed", feature_id, 4) from exc
