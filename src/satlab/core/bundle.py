"""Export and independently score a checksummed synthetic experiment bundle."""

import hashlib
import json
import stat
from collections import defaultdict
from collections.abc import Callable
from io import BytesIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, BadZipFile, ZipFile
from zlib import error as ZipDecodeError

import polars as pl
from pydantic import ValidationError

from satlab.core.artifacts import FOLD_SCHEMA, digest, read_run
from satlab.core.config import ExperimentConfig
from satlab.core.contracts import ContractError
from satlab.core.feature_cache import read_partition
from satlab.core.runner import _digests, _fit_models, _scorecard
from satlab.core.store import (
    ID_PATTERN,
    canonical_json,
    key_string,
    read_snapshot,
    timestamp,
)

BUNDLE_VERSION = 1
_FILES = {"config.json", "features.parquet", "folds.parquet"}
_MEMBERS = _FILES | {"manifest.json"}
_DTYPES = {"float": pl.Float64, "int": pl.Int64}
_ESTIMATORS = {
    "mean": ("regression", None),
    "ridge": ("regression", "alpha"),
    "catboost": ("regression", None),
    "prevalence": ("binary", None),
    "logistic": ("binary", "C"),
}
_MAX_EXPANDED = 512 * 1024 * 1024


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strict_json(data: bytes) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(value)

    result = json.loads(data, object_pairs_hook=pairs, parse_constant=invalid_constant)
    if not isinstance(result, dict):
        raise TypeError("expected JSON object")
    return result


def _synthetic(provenance) -> bool:
    return (
        isinstance(provenance, dict)
        and provenance.keys() == {"synthetic"}
        and type(provenance["synthetic"]) is int
        and provenance["synthetic"] > 0
    )


def _safe_members(archive: ZipFile) -> None:
    seen = set()
    size = 0
    for member in archive.infolist():
        name = member.filename
        mode = stat.S_IFMT(member.external_attr >> 16)
        if (
            name not in _MEMBERS
            or name in seen
            or mode not in (0, stat.S_IFREG)
            or member.flag_bits & 1
            or member.external_attr & 0x400
            or member.orig_filename != name
        ):
            raise ContractError("unsafe_bundle_entry", name, 4)
        seen.add(name)
        size += member.file_size
    if seen != _MEMBERS or size > _MAX_EXPANDED:
        raise ContractError("invalid_bundle_members", "bundle", 4)


def _member(archive: ZipFile, name: str) -> bytes:
    try:
        return archive.read(name)
    except (
        BadZipFile,
        EOFError,
        RuntimeError,
        NotImplementedError,
        ZipDecodeError,
    ) as exc:
        raise ContractError("bundle_checksum_mismatch", name, 4) from exc


def _archive(path: Path) -> tuple[dict, dict[str, bytes]]:
    try:
        if path.is_symlink():
            raise ContractError("unsafe_bundle_entry", "bundle", 4)
        with ZipFile(path) as archive:
            _safe_members(archive)
            manifest = _strict_json(_member(archive, "manifest.json"))
            checksums = manifest.get("artifact_checksums")
            if not isinstance(checksums, dict) or checksums.keys() != _FILES:
                raise ContractError("invalid_bundle_manifest", "artifact_checksums", 4)
            payloads = {}
            for name in sorted(_FILES):
                data = _member(archive, name)
                if _sha(data) != checksums[name]:
                    raise ContractError("bundle_checksum_mismatch", name, 4)
                payloads[name] = data
            return manifest, payloads
    except ContractError:
        raise
    except (BadZipFile, OSError, TypeError, ValueError) as exc:
        raise ContractError("invalid_bundle", "bundle", 4) from exc


def _verify_manifest(manifest: dict, verify_checkout: bool) -> None:
    if (
        type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != BUNDLE_VERSION
    ):
        raise ContractError("unsupported_bundle_version", "schema_version", 4)
    if not _synthetic(manifest.get("data_provenance")):
        raise ContractError("restricted_bundle", "provenance")
    claimed = manifest["bundle_id"]
    contents = {key: value for key, value in manifest.items() if key != "bundle_id"}
    identity = manifest["run_identity"]
    if (
        digest(contents) != claimed
        or digest(identity) != manifest["run_id"]
        or identity["snapshot_id"] != manifest["snapshot_id"]
        or identity["source_sha256"] != manifest["source_sha256"]
        or identity["lock_sha256"] != manifest["lock_sha256"]
        or not ID_PATTERN.fullmatch(manifest["snapshot_id"])
    ):
        raise ContractError("invalid_bundle_manifest", "identity", 4)
    if verify_checkout:
        actual = _digests(None)
        for key in ("source_sha256", "lock_sha256"):
            if manifest[key] != actual[key]:
                raise ContractError("bundle_code_mismatch", key, 4)


def _config(payload: dict, manifest: dict) -> ExperimentConfig:
    context = payload.get("run_context")
    effective = {key: value for key, value in payload.items() if key != "run_context"}
    config = ExperimentConfig.model_validate(effective)
    if (
        digest(effective) != manifest["run_identity"]["experiment_id"]
        or not isinstance(context, dict)
        or context
        != {
            "snapshot_id": manifest["snapshot_id"],
            "data_provenance": manifest["data_provenance"],
            "decision_policy": {
                "task": config.task,
                "minutes_before": config.minutes_before,
            },
            "fold_windows": config.fold_windows(),
        }
    ):
        raise ContractError("invalid_bundle_config", "identity", 4)
    model_ids = set()
    used_columns = set()
    supported_metrics = {"mae"} if config.metric == "mae" else {"brier", "log_loss"}
    if (
        config.metric not in supported_metrics
        or set(config.diagnostics) - supported_metrics
    ):
        raise ContractError("invalid_bundle_config", "metric", 4)
    family = "regression" if config.metric == "mae" else "binary"
    for model in config.models:
        expected, allowed_parameter = _ESTIMATORS.get(model.estimator, ("", None))
        active = {name for name in ("alpha", "C") if getattr(model, name) is not None}
        if (
            model.id in model_ids
            or expected != family
            or model.columns is None
            or len(model.columns) != len(set(model.columns))
            or active - {allowed_parameter}
            or (
                model.estimator in ("ridge", "logistic", "catboost")
                and not model.columns
            )
        ):
            raise ContractError("invalid_bundle_config", model.id, 4)
        used_columns.update(model.columns)
        model_ids.add(model.id)
    if (
        used_columns != manifest["feature_schema"].keys()
        or config.baseline not in model_ids
    ):
        raise ContractError("invalid_bundle_config", "features/baseline", 4)
    return config


def _folds(data: bytes, config: ExperimentConfig) -> dict[str, list[dict]]:
    frame = pl.read_parquet(BytesIO(data))
    if frame.schema != FOLD_SCHEMA:
        raise ContractError("invalid_bundle_folds", "schema", 4)
    windows = {
        row["fold_id"]: (timestamp(row["start"], "start"), timestamp(row["end"], "end"))
        for row in config.fold_windows()
    }
    score_as_of = timestamp(config.score_as_of, "score_as_of")
    folds = {"train": [], "evaluation": []}
    seen, evaluated = set(), set()
    membership = defaultdict(set)
    for packed in frame.iter_rows(named=True):
        table = packed.pop("table")
        fold_id = packed["fold_id"]
        row_id = key_string(packed["row_id"], "row_id")
        group = key_string(packed["group_id"], "group_id")
        position = (fold_id, row_id)
        if table not in folds or fold_id not in windows or position in seen:
            raise ContractError("invalid_bundle_folds", row_id, 4)
        seen.add(position)
        membership[fold_id, group].add(table)
        start, end = windows[fold_id]
        at, when, target = (
            packed["decision_at"],
            packed["label_available_at"],
            packed["target"],
        )
        resolved = target is not None
        if (
            at is None
            or packed["cutoff"] != start
            or packed["task"] not in (None, config.task)
            or packed["horizon"] not in (None, config.minutes_before)
            or packed["label_provenance"] not in (None, "synthetic")
            or packed["provenance"] not in (None, "synthetic")
            or (when is not None) != resolved
            or (packed["label_revision"] is not None) != resolved
            or packed["status"] != ("resolved" if resolved else "unresolved")
            or (
                resolved
                and (
                    not isfinite(target)
                    or (config.metric != "mae" and target not in (0.0, 1.0))
                )
            )
        ):
            raise ContractError("invalid_bundle_folds", row_id, 4)
        if table == "train":
            valid = resolved and at < start and when < start
        else:
            valid = (
                start <= at < end
                and (when is None or when <= score_as_of)
                and row_id not in evaluated
            )
            evaluated.add(row_id)
        if not valid:
            raise ContractError("invalid_bundle_folds", row_id, 4)
        folds[table].append(packed)
    if any(len(tables) != 1 for tables in membership.values()) or any(
        {row["fold_id"] for row in rows} != windows.keys() for rows in folds.values()
    ):
        raise ContractError("invalid_bundle_folds", "coverage", 4)
    return {
        table: sorted(rows, key=lambda row: (row["fold_id"], row["row_id"]))
        for table, rows in folds.items()
    }


def _feature_schema(types: dict) -> dict:
    result = {"row_id": pl.String}
    if not isinstance(types, dict) or "row_id" in types:
        raise ContractError("invalid_bundle_features", "schema", 4)
    for name, dtype in sorted(types.items()):
        key_string(name, "feature")
        if dtype not in _DTYPES:
            raise ContractError("invalid_bundle_features", name, 4)
        result[name] = _DTYPES[dtype]
    return result


def _features(data: bytes, types: dict, folds: dict) -> dict:
    frame = pl.read_parquet(BytesIO(data))
    if frame.schema != _feature_schema(types):
        raise ContractError("invalid_bundle_features", "schema", 4)
    result = {}
    for row in frame.iter_rows(named=True):
        key = key_string(row.pop("row_id"), "row_id")
        if key in result or any(
            value is not None and not isfinite(value) for value in row.values()
        ):
            raise ContractError("invalid_bundle_features", key, 4)
        result[key] = row
    expected = {row["row_id"] for items in folds.values() for row in items}
    if result.keys() != expected:
        raise ContractError("invalid_bundle_features", "row_ids", 4)
    return result


def load_bundle(path: Path, *, verify_checkout: bool = True) -> dict:
    """Validate every member before parsing tables or running any estimator."""
    manifest, payloads = _archive(Path(path))
    try:
        _verify_manifest(manifest, verify_checkout)
        config = _strict_json(payloads["config.json"])
        resolved = _config(config, manifest)
        folds = _folds(payloads["folds.parquet"], resolved)
        features = _features(
            payloads["features.parquet"], manifest["feature_schema"], folds
        )
        if len(features) != manifest["row_count"]:
            raise ContractError("invalid_bundle_manifest", "row_count", 4)
    except ContractError as exc:
        if exc.status == 4 or exc.code == "restricted_bundle":
            raise
        raise ContractError("invalid_bundle", exc.key, 4) from exc
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        ValidationError,
        pl.exceptions.PolarsError,
    ) as exc:
        raise ContractError("invalid_bundle", "payload", 4) from exc
    return {
        "manifest": manifest,
        "config": config,
        "features": features,
        "folds": folds,
    }


def _project(home, manifest, config, fold_bytes):
    columns = sorted(
        {column for model in config["models"] for column in model["columns"]}
    )
    types = {column: manifest["feature_schema"][column] for column in columns}
    snapshot = read_snapshot(home, manifest["snapshot_id"])
    provenance = snapshot.manifest["provenance"]
    if not _synthetic(provenance) or provenance != manifest["data_provenance"]:
        raise ContractError("restricted_bundle", manifest["run_id"])
    rows = read_partition(
        home, manifest["feature_id"], snapshot.snapshot_id, provenance
    )
    if rows is None:
        raise ContractError("missing_feature_partition", manifest["feature_id"], 4)
    frame = pl.read_parquet(BytesIO(fold_bytes))
    for field in ("provenance", "label_provenance"):
        if set(frame[field].drop_nulls().unique()) - {"synthetic"}:
            raise ContractError("restricted_bundle", manifest["run_id"])
    keyed = {row["row_id"]: row["values"] for row in rows}
    selected = sorted(set(frame["row_id"].to_list()))
    if not set(selected) <= keyed.keys():
        raise ContractError("invalid_feature_partition", manifest["feature_id"], 4)
    projected = []
    for key in selected:
        row = {"row_id": key}
        for column, dtype in types.items():
            value = keyed[key][column]
            if value is not None and (
                type(value).__name__ != dtype or not isfinite(value)
            ):
                raise ContractError("invalid_feature_partition", column, 4)
            row[column] = value
        projected.append(row)
    data = BytesIO()
    pl.DataFrame(projected, schema=_feature_schema(types)).write_parquet(data)
    return data.getvalue(), types, len(selected)


def export_bundle(home: Path, run_id: str, destination: Path) -> dict:
    """Publish a new bundle from a complete synthetic run."""
    home, destination = Path(home), Path(destination)
    manifest, _ = read_run(home, run_id)
    if not _synthetic(manifest.get("data_provenance")):
        raise ContractError("restricted_bundle", run_id)
    if destination.exists() or destination.is_symlink():
        raise ContractError("bundle_exists", "out")
    root = home / "runs" / run_id
    try:
        config_bytes = (root / "config.json").read_bytes()
        fold_bytes = (root / "folds.parquet").read_bytes()
        for name, data in (
            ("config.json", config_bytes),
            ("folds.parquet", fold_bytes),
        ):
            if _sha(data) != manifest["artifact_checksums"][name]:
                raise ContractError("artifact_checksum_mismatch", name, 4)
        config = _strict_json(config_bytes)
        if "study" in config:
            raise ContractError("unsupported_bundle_run", run_id)
        features, types, row_count = _project(home, manifest, config, fold_bytes)
        payloads = {
            "config.json": config_bytes,
            "folds.parquet": fold_bytes,
            "features.parquet": features,
        }
        bundle = {
            "schema_version": BUNDLE_VERSION,
            "run_id": run_id,
            "run_identity": manifest["identity"],
            "snapshot_id": manifest["snapshot_id"],
            "source_sha256": manifest["source_sha256"],
            "lock_sha256": manifest["lock_sha256"],
            "data_provenance": manifest["data_provenance"],
            "feature_schema": types,
            "feature_versions": manifest.get("feature_versions"),
            "feature_implementation": manifest.get("feature_implementation"),
            "row_count": row_count,
            "artifact_checksums": {name: _sha(data) for name, data in payloads.items()},
        }
        bundle["bundle_id"] = digest(bundle)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as directory:
            staged = Path(directory) / "bundle.zip"
            with ZipFile(staged, "w", compression=ZIP_STORED) as archive:
                for name, data in sorted(payloads.items()):
                    archive.writestr(name, data)
                archive.writestr("manifest.json", canonical_json(bundle))
            # A bundle exported from an older checkout can travel to its matching checkout.
            load_bundle(staged, verify_checkout=False)
            if destination.exists() or destination.is_symlink():
                raise ContractError("bundle_exists", "out")
            staged.rename(destination)
    except ContractError:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        pl.exceptions.PolarsError,
    ) as exc:
        raise ContractError("bundle_write_failed", run_id, 4) from exc
    return {
        "bundle_id": bundle["bundle_id"],
        "run_id": run_id,
        "snapshot_id": bundle["snapshot_id"],
        "row_count": row_count,
    }


def score_bundle(path: Path, *, estimator_factory: Callable) -> dict:
    """Refit portable M06 settings on verified inputs and score their forecasts."""
    loaded = load_bundle(path)
    manifest, config, features, folds = (
        loaded[key] for key in ("manifest", "config", "features", "folds")
    )
    predictions, _ = _fit_models(
        config, folds, features, estimator_factory, manifest["run_id"]
    )
    predictions.sort(key=lambda row: (row["model_id"], row["fold_id"], row["row_id"]))
    scores = _scorecard(config, folds["evaluation"], predictions)
    return {
        "bundle_id": manifest["bundle_id"],
        "run_id": manifest["run_id"],
        "snapshot_id": manifest["snapshot_id"],
        "predictions": predictions,
        "primary": scores["primary"],
        "metric": scores["metric"],
        "counts": {
            "training": len(folds["train"]),
            "evaluation": len(folds["evaluation"]),
            "predictions": len(predictions),
        },
    }
