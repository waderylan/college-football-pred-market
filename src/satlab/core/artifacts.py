"""Publish and verify complete, immutable experiment runs."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from satlab.core.contracts import ContractError
from satlab.core.store import ID_PATTERN, canonical_json

RUN_SCHEMA_VERSION = 1
ARTIFACTS = {
    "config.json",
    "folds.parquet",
    "predictions.parquet",
    "scores.json",
    "exclusions.parquet",
    "fitted.json",
}
UTC_DATETIME = pl.Datetime("us", "UTC")
_ASSIGNMENT = {
    "row_id": pl.String,
    "group_id": pl.String,
    "fold_id": pl.String,
    "task": pl.String,
    "horizon": pl.Int64,
    "decision_at": UTC_DATETIME,
    "cutoff": UTC_DATETIME,
    "label_revision": pl.UInt64,
    "provenance": pl.String,
    "label_provenance": pl.String,
}
FOLD_SCHEMA = {
    **_ASSIGNMENT,
    "table": pl.String,
    "label_available_at": UTC_DATETIME,
    "target": pl.Float64,
    "status": pl.String,
}
PREDICTION_SCHEMA = {
    **_ASSIGNMENT,
    "model_id": pl.String,
    "prediction": pl.Float64,
    "status": pl.String,
    "run_id": pl.String,
}
EXCLUSION_SCHEMA = {
    **_ASSIGNMENT,
    "stage": pl.String,
    "reason": pl.String,
    "count": pl.UInt64,
}


def digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def text_digest(path: Path) -> str:
    """Fingerprint source code identically across Git newline conventions."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _destination(home: Path, run_id: str) -> Path:
    if not isinstance(run_id, str) or not ID_PATTERN.fullmatch(run_id):
        raise ContractError("invalid_run_id", str(run_id))
    root = Path(home) / "runs"
    directory = root / run_id
    if (
        directory.resolve() != Path(home).resolve() / "runs" / run_id
        or directory.is_symlink()
    ):
        raise ContractError("invalid_run_path", run_id, 4)
    return directory


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("invalid artifact mapping")
    return value


def _read(directory: Path, run_id: str) -> tuple[dict, dict]:
    try:
        marker = directory / "manifest.json"
        if marker.is_symlink():
            raise ValueError("invalid run manifest path")
        manifest = _json(marker)
        if (
            type(manifest["schema_version"]) is not int
            or manifest["schema_version"] != RUN_SCHEMA_VERSION
            or manifest["status"] != "complete"
            or manifest["run_id"] != run_id
            or digest(manifest["identity"]) != run_id
            or any(
                manifest.get(key) != value
                for key, value in manifest["identity"].items()
            )
        ):
            raise ValueError("invalid run identity")
        checksums = manifest["artifact_checksums"]
        if not isinstance(checksums, dict) or checksums.keys() != ARTIFACTS:
            raise ValueError("invalid artifact list")
        for name, expected in checksums.items():
            path = directory / name
            if path.is_symlink():
                raise ValueError("invalid artifact path")
            if checksum(path) != expected:
                raise ContractError("artifact_checksum_mismatch", name, 4)
        scores = _json(directory / "scores.json")
    except ContractError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ContractError("invalid_run", run_id, 4) from exc
    return manifest, scores


def read_run(home: Path, run_id: str) -> tuple[dict, dict]:
    """Read a complete run manifest and checked scores."""
    return _read(_destination(home, run_id), run_id)


def find_run(home: Path, run_id: str) -> tuple[dict, dict] | None:
    directory = _destination(home, run_id)
    return _read(directory, run_id) if directory.exists() else None


def write_run(
    home: Path,
    manifest: dict,
    *,
    config: dict,
    folds: list[dict],
    predictions: list[dict],
    scores: dict,
    exclusions: list[dict],
    fitted: dict,
) -> tuple[dict, dict]:
    run_id = manifest["run_id"]
    directory = _destination(home, run_id)
    try:
        if directory.exists():
            return _read(directory, run_id)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".tmp-", dir=directory.parent) as temporary:
            stage = Path(temporary)
            for name, payload in (
                ("config.json", config),
                ("scores.json", scores),
                ("fitted.json", fitted),
            ):
                (stage / name).write_text(canonical_json(payload), encoding="utf-8")
            for name, rows, schema in (
                ("folds.parquet", folds, FOLD_SCHEMA),
                ("predictions.parquet", predictions, PREDICTION_SCHEMA),
                ("exclusions.parquet", exclusions, EXCLUSION_SCHEMA),
            ):
                pl.DataFrame(rows, schema=schema, strict=True).write_parquet(
                    stage / name
                )
            complete = {
                **manifest,
                "schema_version": RUN_SCHEMA_VERSION,
                "status": "complete",
                "artifact_checksums": {
                    name: checksum(stage / name) for name in sorted(ARTIFACTS)
                },
            }
            (stage / "manifest.json").write_text(
                canonical_json(complete), encoding="utf-8"
            )
            result = _read(stage, run_id)
            try:
                stage.rename(directory)
            except OSError:
                if directory.exists():
                    existing = _read(directory, run_id)
                    if existing != result:
                        raise ContractError("run_conflict", run_id, 4) from None
                    return existing
                raise
            return result
    except ContractError:
        raise
    except (OSError, ValueError, TypeError, pl.exceptions.PolarsError) as exc:
        raise ContractError("run_write_failed", run_id, 4) from exc
