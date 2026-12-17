"""Local immutable fitted models and explicit alias history."""

import hashlib
import json
import sqlite3
from base64 import b64decode
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isclose
from pathlib import Path
from statistics import mean, pstdev
from tempfile import TemporaryDirectory

import polars as pl

from satlab.core.artifacts import digest, read_run
from satlab.core.contracts import ContractError
from satlab.core.feature_cache import read_partition
from satlab.core.model import (
    MODEL_VERSION,
    FeatureMatrix,
    FittedModel,
    Preprocessing,
    model_columns,
    model_number,
)
from satlab.core.store import ID_PATTERN, canonical_json, key_string, timestamp

SCHEMA_VERSION = 1
_STATE_FILES = {
    "catboost": {"state.json", "model.cbm"},
    "mlp": {"model.npz"},
}


@dataclass(frozen=True)
class RegisteredModel:
    version_id: str
    manifest: dict
    fitted: object

    @property
    def training_cutoff(self) -> datetime:
        return timestamp(self.manifest["training_cutoff"], "training_cutoff")


def _json(data: bytes) -> dict:
    value = json.loads(data)
    if not isinstance(value, dict):
        raise TypeError("expected JSON object")
    return value


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _encode(value) -> bytes:
    return canonical_json(value).encode("utf-8")


def _path(home: Path, version_id: str) -> Path:
    if not isinstance(version_id, str) or not ID_PATTERN.fullmatch(version_id):
        raise ContractError("invalid_model_version", str(version_id))
    root = Path(home).resolve() / "models"
    path = Path(home) / "models" / version_id
    if path.is_symlink() or path.resolve() != root / version_id:
        raise ContractError("invalid_model_path", version_id, 4)
    return path


def _checked_path(directory: Path, name: str) -> Path:
    path = directory / name
    if path.is_symlink() or path.resolve() != directory.resolve() / name:
        raise ContractError("invalid_model_path", name, 4)
    return path


def _native_fit(estimator, files, manifest):
    with TemporaryDirectory(prefix="satlab-model-") as directory:
        if estimator == "mlp":
            from satlab.models.mlp import load_model

            path = Path(directory) / "model.npz"
            path.write_bytes(files["model.npz"])
            fitted = load_model(path)
            if (
                fitted.snapshot_id != manifest["snapshot_id"]
                or fitted.epoch != manifest["epochs"]
            ):
                raise ContractError("invalid_model_state", estimator, 4)
            return fitted
        from catboost import CatBoostError, CatBoostRegressor

        from satlab.models.catboost import FittedCatBoost

        state = _json(files["state.json"])
        columns = model_columns(state["columns"])
        if (
            type(state["version"]) is not int
            or state["version"] != MODEL_VERSION
            or state["native_format"] != "cbm"
            or state["kind"] != "regression"
            or state["estimator"] != estimator
            or state["seed"] != manifest["seed"]
            or state["fit_status"] != "fitted"
            or state["fallback"] is not None
        ):
            raise ContractError("invalid_model_state", estimator, 4)
        prep = Preprocessing.from_dict(state["preprocessing"], columns)
        path = Path(directory) / "model.cbm"
        path.write_bytes(files["model.cbm"])
        try:
            model = CatBoostRegressor(allow_writing_files=False)
            model.load_model(str(path), format="cbm")
        except CatBoostError as exc:
            raise ContractError("invalid_model_state", estimator, 4) from exc
        if len(model.feature_names_) != len(columns) + len(prep.indicator_columns):
            raise ContractError("invalid_model_state", estimator, 4)
        return FittedCatBoost(columns, state["seed"], prep, model)


def _validate_manifest(
    manifest: dict, version_id: str, at
) -> tuple[str, tuple[str, ...]]:
    identity = {key: value for key, value in manifest.items() if key != "version_id"}
    if (
        manifest["version_id"] != version_id
        or digest(identity) != version_id
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != SCHEMA_VERSION
    ):
        raise ContractError("invalid_model_manifest", version_id, 4)
    for field in ("task", "domain", "metric", "precision"):
        key_string(manifest[field], field)
    for field in ("snapshot_id", "run_id", "source_sha256", "lock_sha256"):
        if not ID_PATTERN.fullmatch(manifest[field]):
            raise ContractError("invalid_model_manifest", field, 4)
    cutoff = timestamp(manifest["training_cutoff"], "training_cutoff")
    if at is not None and cutoff > timestamp(at, "at"):
        raise ContractError("future_trained_model", version_id)
    columns = model_columns(manifest["columns"])
    kind = manifest["kind"]
    estimator = manifest["estimator"]
    allowed = {
        "mean": "regression",
        "ridge": "regression",
        "prevalence": "binary",
        "logistic": "binary",
        "catboost": "regression",
        "mlp": "regression",
    }
    versions = manifest["feature_versions"]
    implementation = manifest["feature_implementation"]
    if (
        not isinstance(versions, dict)
        or not isinstance(implementation, dict)
        or not set(manifest["features"]) <= versions.keys()
    ):
        raise ContractError("invalid_model_manifest", "feature_versions", 4)
    if (
        estimator not in allowed
        or allowed[estimator] != kind
        or manifest["precision"] not in {"float64", "float32", "fp32"}
        or type(manifest["horizon"]) is not int
        or manifest["horizon"] < 1
        or not isinstance(manifest["environment"], dict)
        or manifest["feature_schema"].keys() != set(columns)
        or set(manifest["feature_schema"].values()) - {"float", "int"}
        or manifest["training_stats"].keys() != set(columns)
        or manifest["training_sample_count"] < 1
        or manifest["training_sample_count"] != len(manifest["training_row_ids"])
    ):
        raise ContractError("invalid_model_manifest", version_id, 4)
    for name, stats in manifest["training_stats"].items():
        size = manifest["training_sample_count"]
        count = stats["count"]
        if (
            type(count) is not int
            or not 0 <= count <= size
            or stats["missing_fraction"] != (size - count) / size
            or (stats["mean"] is None) != (count == 0)
            or (stats["std"] is None) != (count == 0)
        ):
            raise ContractError("invalid_model_manifest", name, 4)
        if count:
            model_number(stats["mean"], name)
            if model_number(stats["std"], name) < 0:
                raise ContractError("invalid_model_manifest", name, 4)
    return estimator, columns


def _read(directory: Path, version_id: str, at=None) -> RegisteredModel:
    try:
        manifest = _json(_checked_path(directory, "manifest.json").read_bytes())
        estimator, columns = _validate_manifest(manifest, version_id, at)
        checksums = manifest["artifact_checksums"]
        allowed = _STATE_FILES.get(estimator, {"state.json"})
        if not isinstance(checksums, dict) or checksums.keys() != allowed:
            raise ContractError("invalid_model_manifest", "artifacts", 4)
        files = {}
        for name in sorted(allowed):
            data = _checked_path(directory, name).read_bytes()
            if _sha(data) != checksums[name]:
                raise ContractError("model_checksum_mismatch", name, 4)
            files[name] = data
        if estimator in _STATE_FILES:
            fitted = _native_fit(estimator, files, manifest)
        else:
            fitted = FittedModel.from_dict(_json(files["state.json"]))
            if (fitted.estimator, fitted.kind, fitted.seed) != (
                estimator,
                manifest["kind"],
                manifest["seed"],
            ):
                raise ContractError("invalid_model_state", estimator, 4)
        if fitted.columns != columns:
            raise ContractError("feature_order_mismatch", version_id, 4)
    except ContractError as exc:
        if exc.status == 4 or exc.code == "future_trained_model":
            raise
        raise ContractError("invalid_model_state", exc.key, 4) from exc
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        AttributeError,
    ) as exc:
        raise ContractError("invalid_model_version", version_id, 4) from exc
    return RegisteredModel(version_id, manifest, fitted)


def load_version(home: Path, version_id: str, *, at=None) -> RegisteredModel:
    """Load checked state and enforce the prediction time when supplied."""
    path = _path(home, version_id)
    if not path.is_dir():
        raise ContractError("unknown_model_version", version_id, 3)
    return _read(path, version_id, timestamp(at, "at") if at is not None else None)


def _persist(home: Path, metadata: dict, files: dict[str, bytes]) -> RegisteredModel:
    manifest = {
        **metadata,
        "schema_version": SCHEMA_VERSION,
        "artifact_checksums": {name: _sha(data) for name, data in files.items()},
    }
    version_id = digest(manifest)
    manifest["version_id"] = version_id
    directory = _path(home, version_id)
    try:
        if directory.exists():
            return _read(directory, version_id)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as temporary:
            staged = Path(temporary)
            for name, data in files.items():
                (staged / name).write_bytes(data)
            (staged / "manifest.json").write_bytes(_encode(manifest))
            result = _read(staged, version_id)
            try:
                staged.rename(directory)
            except OSError:
                if not directory.exists():
                    raise
                return _read(directory, version_id)
            return result
    except OSError as exc:
        raise ContractError("model_write_failed", version_id, 4) from exc


@contextmanager
def _aliases(home: Path, *, write: bool = False):
    home = Path(home)
    path = home / "registry.sqlite3"
    try:
        if path.is_symlink():
            raise ContractError("invalid_model_path", "registry", 4)
        if not write and not path.is_file():
            yield None
            return
        if write:
            home.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.row_factory = sqlite3.Row
            if write:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS alias_events (
                        event_id INTEGER PRIMARY KEY,
                        alias TEXT NOT NULL,
                        version_id TEXT NOT NULL,
                        prior_version_id TEXT,
                        restore_to INTEGER,
                        action TEXT NOT NULL,
                        recorded_at TEXT NOT NULL
                    )
                    """
                )
            yield db
    except (OSError, sqlite3.Error) as exc:
        raise ContractError("registry_storage", "aliases", 4) from exc


def _head(db, alias):
    if db is None:
        return None
    return db.execute(
        "SELECT * FROM alias_events WHERE alias = ? ORDER BY event_id DESC LIMIT 1",
        (alias,),
    ).fetchone()


def _record(db, alias, version_id, current, restore_to, action):
    prior = current["version_id"] if current is not None else None
    db.execute(
        """
        INSERT INTO alias_events (alias, version_id, prior_version_id, restore_to, action, recorded_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (alias, version_id, prior, restore_to, action, datetime.now(UTC).isoformat()),
    )
    return {"alias": alias, "version_id": version_id, "prior_version_id": prior}


def _promote(home, alias, model):
    with _aliases(home, write=True) as db:
        current = _head(db, alias)
        if current is not None and current["version_id"] == model.version_id:
            return {
                "alias": alias,
                "version_id": model.version_id,
                "prior_version_id": current["prior_version_id"],
            }
        parent = current["event_id"] if current is not None else None
        return _record(db, alias, model.version_id, current, parent, "register")


def resolve_alias(home: Path, alias: str, *, at=None) -> RegisteredModel:
    alias = key_string(alias, "alias")
    with _aliases(home) as db:
        event = _head(db, alias)
    if event is None:
        raise ContractError("unknown_alias", alias, 3)
    return load_version(home, event["version_id"], at=at)


def rollback_alias(home: Path, alias: str) -> dict:
    """Restore the preceding explicit mapping, retaining both events."""
    alias = key_string(alias, "alias")
    with _aliases(home, write=True) as db:
        current = _head(db, alias)
        if current is None:
            raise ContractError("unknown_alias", alias, 3)
        if current["restore_to"] is None:
            raise ContractError("no_alias_history", alias, 3)
        previous = db.execute(
            "SELECT * FROM alias_events WHERE alias = ? AND event_id = ?",
            (alias, current["restore_to"]),
        ).fetchone()
        if previous is None:
            raise ContractError("registry_storage", alias, 4)
        load_version(home, previous["version_id"])
        return _record(
            db,
            alias,
            previous["version_id"],
            current,
            previous["restore_to"],
            "rollback",
        )


def _training_metadata(training, features, columns):
    if not training:
        raise ContractError("unknown_model_fold", "training", 3)
    row_ids = sorted(row["row_id"] for row in training)
    cutoff = training[0]["cutoff"]
    if len(set(row_ids)) != len(row_ids) or any(
        row["cutoff"] != cutoff
        or row["decision_at"] >= cutoff
        or row["label_available_at"] is None
        or row["label_available_at"] >= cutoff
        or row["target"] is None
        for row in training
    ):
        raise ContractError("invalid_model_training", "fold", 4)
    stats = {}
    for column in columns:
        values = [features[key][column] for key in row_ids]
        nonmissing = [
            model_number(value, column) for value in values if value is not None
        ]
        stats[column] = {
            "mean": mean(nonmissing) if nonmissing else None,
            "std": pstdev(nonmissing) if nonmissing else None,
            "missing_fraction": (len(values) - len(nonmissing)) / len(values),
            "count": len(nonmissing),
        }
    return {
        "training_cutoff": cutoff,
        "training_stats": stats,
        "training_row_ids": row_ids,
        "training_sample_count": len(row_ids),
        "training_group_ids": sorted({row["group_id"] for row in training}),
    }


def register_model(
    home: Path, run_id: str, model_id: str, fold_id: str, alias: str
) -> dict:
    """Register one completed run fit and explicitly point an alias at it."""
    home = Path(home)
    alias = key_string(alias, "alias")
    model_id, fold_id = key_string(model_id, "model_id"), key_string(fold_id, "fold_id")
    run, _ = read_run(home, run_id)
    directory = home / "runs" / run_id
    try:
        config = _json((directory / "config.json").read_bytes())
        model_fits = _json((directory / "fitted.json").read_bytes())["models"]
        if model_id not in model_fits:
            raise ContractError("unknown_fitted_model", model_id, 3)
        if fold_id not in model_fits[model_id]:
            raise ContractError("unknown_model_fold", fold_id, 3)
        state = model_fits[model_id][fold_id]
        columns = model_columns(state["columns"])
        training = (
            pl.read_parquet(directory / "folds.parquet")
            .filter((pl.col("table") == "train") & (pl.col("fold_id") == fold_id))
            .to_dicts()
        )
        partition = read_partition(
            home, run["feature_id"], run["snapshot_id"], run["data_provenance"]
        )
        if partition is None:
            raise ContractError("missing_feature_partition", run["feature_id"], 4)
        features = {row["row_id"]: row["values"] for row in partition}
        summary = _training_metadata(training, features, columns)
        if summary["training_row_ids"] != run["training_ids"][fold_id]:
            raise ContractError("invalid_model_training", fold_id, 4)
        metadata = {
            **summary,
            "run_id": run_id,
            "model_id": model_id,
            "fold_id": fold_id,
            "snapshot_id": run["snapshot_id"],
            "source_sha256": run["source_sha256"],
            "lock_sha256": run["lock_sha256"],
            "feature_id": run["feature_id"],
            "domain": config["domain"],
            "task": config["task"],
            "metric": config["metric"],
            "horizon": config["minutes_before"],
            "features": config["features"],
            "columns": columns,
            "feature_schema": {
                column: run["feature_schema"][column] for column in columns
            },
            "feature_versions": run.get("feature_versions"),
            "feature_implementation": run.get("feature_implementation"),
            "environment": run["environment"],
            "precision": run["environment"]["precision"],
            "estimator": state["estimator"],
            "kind": state["kind"],
            "seed": state["seed"],
        }
        files = {}
        if state["estimator"] == "catboost":
            state = state.copy()
            files["model.cbm"] = b64decode(state.pop("native_base64"), validate=True)
        files["state.json"] = _encode(state)
        registered = _persist(home, metadata, files)
    except ContractError:
        raise
    except (
        OSError,
        TypeError,
        ValueError,
        KeyError,
        OverflowError,
        pl.exceptions.PolarsError,
    ) as exc:
        raise ContractError("invalid_model_source", run_id, 4) from exc
    return {
        **_promote(home, alias, registered),
        "run_id": run_id,
        "model_id": model_id,
        "fold_id": fold_id,
    }


def register_neural(
    home: Path,
    bundle_path: Path,
    result_path: Path,
    fold_id: str,
    alias: str,
    *,
    run_id: str | None = None,
) -> dict:
    """Register a completed M09 fold after a checked NumPy scoring replay."""
    from satlab.core.bundle import load_bundle

    alias = key_string(alias, "alias")
    fold_id = key_string(fold_id, "fold_id")
    result_path = Path(result_path)
    bundle = load_bundle(bundle_path, verify_checkout=False)
    manifest, config, features, folds = (
        bundle[key] for key in ("manifest", "config", "features", "folds")
    )
    fold_ids = sorted({row["fold_id"] for row in folds["evaluation"]})
    if fold_id not in fold_ids:
        raise ContractError("unknown_model_fold", fold_id, 3)
    if run_id is not None and manifest["run_id"] != run_id:
        raise ContractError("invalid_portable_result", "run_id", 4)
    try:
        if result_path.is_symlink():
            raise ContractError("invalid_model_path", "result", 4)
        result = _json(_checked_path(result_path, "result.json").read_bytes())
        columns = model_columns(result["columns"])
        if (
            type(result["version"]) is not int
            or result["version"] != 1
            or result["bundle_digest"] != digest(manifest)
            or result["snapshot_id"] != manifest["snapshot_id"]
            or columns != tuple(sorted(manifest["feature_schema"]))
            or result["folds"].keys() != set(fold_ids)
            or config["metric"] != "mae"
        ):
            raise ContractError("invalid_portable_result", fold_id, 4)
        record = result["folds"][fold_id]
        name = f"fold-{fold_ids.index(fold_id):03}.npz"
        weights = _checked_path(result_path, name).read_bytes()
        if _sha(weights) != record["sha256"]:
            raise ContractError("model_checksum_mismatch", name, 4)
        files = {"model.npz": weights}
        epochs = record["epochs"]
        if type(epochs) is not int or epochs < 1:
            raise ContractError("invalid_portable_result", "epochs", 4)
        fitted = _native_fit(
            "mlp", files, {"snapshot_id": manifest["snapshot_id"], "epochs": epochs}
        )
        evaluation = [row for row in folds["evaluation"] if row["fold_id"] == fold_id]
        expected = record["predictions"]
        ids = [row["row_id"] for row in evaluation]
        if fitted.columns != columns or [row["row_id"] for row in expected] != ids:
            raise ContractError("invalid_portable_result", "feature_order/row_ids", 4)
        matrix = FeatureMatrix(
            columns, [tuple(features[key][column] for column in columns) for key in ids]
        )
        if any(
            not isclose(
                value,
                model_number(row["prediction"], "prediction"),
                rel_tol=1e-5,
                abs_tol=1e-5,
            )
            for value, row in zip(fitted.predict(matrix), expected, strict=True)
        ):
            raise ContractError("portable_prediction_mismatch", fold_id, 4)
        training = [row for row in folds["train"] if row["fold_id"] == fold_id]
        runtime = record["runtime"]
        stable = (
            "device",
            "precision",
            "python",
            "numpy",
            "torch",
            "cuda_runtime",
            "gpu_name",
            "driver",
        )
        if runtime["seed"] != config["seed"] or runtime["precision"] != "fp32":
            raise ContractError("invalid_portable_result", "runtime", 4)
        metadata = {
            **_training_metadata(training, features, columns),
            "run_id": manifest["run_id"],
            "model_id": "mlp",
            "fold_id": fold_id,
            "snapshot_id": manifest["snapshot_id"],
            "source_sha256": manifest["source_sha256"],
            "lock_sha256": manifest["lock_sha256"],
            "feature_id": manifest["run_identity"]["feature_id"],
            "domain": config["domain"],
            "task": config["task"],
            "metric": config["metric"],
            "horizon": config["minutes_before"],
            "features": config["features"],
            "columns": columns,
            "feature_schema": manifest["feature_schema"],
            "feature_versions": manifest.get("feature_versions"),
            "feature_implementation": manifest.get("feature_implementation"),
            "environment": {key: runtime[key] for key in stable},
            "precision": runtime["precision"],
            "seed": config["seed"],
            "estimator": "mlp",
            "kind": "regression",
            "epochs": epochs,
            "bundle_id": manifest["bundle_id"],
        }
        registered = _persist(home, metadata, files)
    except ContractError:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        AttributeError,
    ) as exc:
        raise ContractError("invalid_portable_result", fold_id, 4) from exc
    return {
        **_promote(home, alias, registered),
        "run_id": manifest["run_id"],
        "model_id": "mlp",
        "fold_id": fold_id,
    }
