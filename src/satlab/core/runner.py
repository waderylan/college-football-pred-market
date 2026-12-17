"""Execute a registered experiment against one immutable data snapshot."""

from collections import defaultdict
from collections.abc import Callable, Mapping
from importlib.metadata import version
from numbers import Real
from pathlib import Path
from platform import python_version

from threadpoolctl import threadpool_limits

from satlab.core.artifacts import digest, find_run, text_digest, write_run
from satlab.core.contracts import ContractError, finite
from satlab.core.features import FeatureSpec, _graph, _implementation, build_features
from satlab.core.metrics import evaluate
from satlab.core.model import FeatureMatrix
from satlab.core.splits import build_folds
from satlab.core.store import Snapshot


def _digests(lock_path: Path | None) -> dict:
    package = Path(__file__).resolve().parents[1]
    lock = lock_path if lock_path is not None else package.parents[1] / "uv.lock"
    try:
        return {
            "source_sha256": digest(
                {
                    path.relative_to(package).as_posix(): text_digest(path)
                    for path in sorted(package.rglob("*.py"))
                }
            ),
            "lock_sha256": text_digest(lock),
        }
    except OSError as exc:
        raise ContractError("lineage_read_failed", "source/lock", 4) from exc


def _environment() -> dict:
    return {
        "device": "cpu",
        "precision": "float64",
        "threads": 1,
        "python": python_version(),
        "libraries": {
            name: version(name)
            for name in ("catboost", "numpy", "polars", "scikit-learn")
        },
    }


def _configuration(config, registry):
    outputs = {
        name: dtype.__name__
        for spec in _graph(config.features, registry)
        for name, dtype in spec.outputs.items()
    }
    effective = config.model_dump(mode="json")
    for model in effective["models"]:
        columns = model.get("columns")
        if columns is None:
            columns = sorted(outputs)
        unknown = set(columns) - outputs.keys()
        if unknown:
            raise ContractError("unknown_feature_column", min(unknown))
        model["columns"] = columns
    return effective, outputs


def _by_fold(rows: list[dict]) -> dict[str, list[dict]]:
    result = defaultdict(list)
    for row in sorted(rows, key=lambda item: (item["fold_id"], item["row_id"])):
        result[row["fold_id"]].append(row)
    return result


def _matrix(rows, features, columns):
    return FeatureMatrix(
        tuple(columns),
        [tuple(features[row["row_id"]][column] for column in columns) for row in rows],
    )


def _checked_predictions(raw, expected, model_id):
    try:
        predictions = list(raw)
    except TypeError as exc:
        raise ContractError("invalid_predictions", model_id) from exc
    if len(predictions) != len(expected):
        raise ContractError("prediction_length", model_id)
    result = []
    for row, value in zip(expected, predictions, strict=True):
        key = f"{model_id}/{row['row_id']}"
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ContractError("invalid_prediction", key)
        result.append(finite(value, key))
    return result


def _model_parameters(model):
    return {key: model[key] for key in ("alpha", "C") if model.get(key) is not None}


def _fit_fold(model, training, test, features, estimator_factory, seed, run_id):
    model_id, columns = model["id"], model["columns"]
    fit = estimator_factory(
        model["estimator"],
        _matrix(training, features, columns),
        [row["target"] for row in training],
        seed=seed,
        **_model_parameters(model),
    )
    values = _checked_predictions(
        fit.predict(_matrix(test, features, columns)), test, model_id
    )
    predictions = []
    for row, value in zip(test, values, strict=True):
        metadata = {
            key: row[key]
            for key in (
                "row_id",
                "group_id",
                "fold_id",
                "task",
                "horizon",
                "decision_at",
                "cutoff",
                "label_revision",
                "provenance",
                "label_provenance",
            )
            if key in row
        }
        predictions.append(
            {
                **metadata,
                "model_id": model_id,
                "prediction": value,
                "status": "ok" if row["target"] is not None else "unresolved",
                "run_id": run_id,
            }
        )
    return predictions, fit.to_dict()


def _fit_models(config, folds, features, estimator_factory, run_id):
    train, evaluation = _by_fold(folds["train"]), _by_fold(folds["evaluation"])
    predictions, fitted = [], {}
    with threadpool_limits(limits=1):
        for model in config["models"]:
            model_id = model["id"]
            fitted[model_id] = {}
            for fold_id, test in evaluation.items():
                rows, state = _fit_fold(
                    model,
                    train[fold_id],
                    test,
                    features,
                    estimator_factory,
                    config["seed"],
                    run_id,
                )
                fitted[model_id][fold_id] = state
                predictions.extend(rows)
    return predictions, fitted


def _score(labels, predictions, metric, baseline):
    own = {baseline: evaluate(labels, predictions[baseline], metric=metric)["baseline"]}
    paired = {}
    for model_id, rows in predictions.items():
        if model_id == baseline:
            continue
        report = evaluate(labels, predictions[baseline], metric=metric, challenger=rows)
        own[model_id], paired[model_id] = report["challenger"], report["paired"]
    return {
        "primary": {key: value["loss"] for key, value in own.items()},
        "models": own,
        "paired": paired,
    }


def _scorecard(config, evaluation, predictions):
    by_model = defaultdict(list)
    for row in predictions:
        by_model[row["model_id"]].append(row)
    metric, baseline = config["metric"], config["baseline"]
    result = _score(evaluation, by_model, metric, baseline)
    diagnostics = {
        name: {
            model_id: evaluate(evaluation, rows, metric=name)["baseline"]["loss"]
            for model_id, rows in by_model.items()
        }
        for name in config.get("diagnostics", ())
    }

    by_provenance = defaultdict(list)
    for label in evaluation:
        provenance = label.get("label_provenance")
        if provenance is None:
            provenance = "unresolved" if label["target"] is None else "unspecified"
        by_provenance[provenance].append(label)
    lineage = {}
    if len(by_provenance) > 1:
        for provenance, labels in sorted(by_provenance.items()):
            keys = {label["row_id"] for label in labels}
            lineage[provenance] = _score(
                labels,
                {
                    model_id: [row for row in rows if row["row_id"] in keys]
                    for model_id, rows in by_model.items()
                },
                metric,
                baseline,
            )
    return {
        "metric": metric,
        "baseline": baseline,
        **result,
        "diagnostics": diagnostics,
        "by_label_provenance": lineage,
        "label_provenance_counts": {
            provenance: len(labels)
            for provenance, labels in sorted(by_provenance.items())
        },
    }


def _result(manifest, scores):
    return {
        "run_id": manifest["run_id"],
        "experiment_id": manifest["experiment_id"],
        "metric": scores["metric"],
        "primary": scores["primary"],
        "paired": scores["paired"],
        "counts": scores["counts"],
        "provenance": manifest["data_provenance"],
        **({"study": scores["study"]} if "study" in scores else {}),
    }


def run_experiment(
    home: Path,
    snapshot: Snapshot,
    config,
    *,
    dataset_builder: Callable,
    feature_registry: Mapping[str, FeatureSpec],
    estimator_factory: Callable,
    lock_path: Path | None = None,
) -> dict:
    """Resolve features and folds, fit each model independently, then publish."""
    effective, feature_schema = _configuration(config, feature_registry)
    return _run_prepared(
        home,
        snapshot,
        config,
        effective,
        feature_schema,
        dataset_builder,
        feature_registry,
        estimator_factory,
        lock_path,
    )


def _run_prepared(
    home,
    snapshot,
    config,
    effective,
    feature_schema,
    dataset_builder,
    feature_registry,
    estimator_factory,
    lock_path,
    *,
    study_fit=None,
):
    digests = _digests(lock_path)
    provenance = snapshot.manifest["provenance"]
    experiment_id = digest(effective)
    cohort = dataset_builder(snapshot, config.minutes_before)
    decisions, labels = list(cohort["decisions"]), list(cohort["labels"])
    features = build_features(
        decisions,
        snapshot,
        config.features,
        registry=feature_registry,
        cache_home=home,
        domain=config.domain,
    )
    feature_rows = {row["row_id"]: row["values"] for row in features["rows"]}
    folds = build_folds(decisions, labels, config.fold_windows(), config.score_as_of)
    environment = _environment()
    fold_labels = sorted(
        folds["evaluation"], key=lambda row: (row["fold_id"], row["row_id"])
    )
    identity = {
        "experiment_id": experiment_id,
        "snapshot_id": snapshot.snapshot_id,
        "feature_id": features["feature_id"],
        "folds_id": digest(folds),
        "evaluation_labels_id": digest(fold_labels),
        "environment": environment,
        **digests,
    }
    run_id = digest(identity)
    existing = find_run(home, run_id)
    if existing is not None:
        return _result(*existing)

    if study_fit is None:
        predictions, fitted = _fit_models(
            effective, folds, feature_rows, estimator_factory, run_id
        )
        study_report = None
    else:
        predictions, fitted, study_report = study_fit(
            folds, labels, feature_rows, run_id
        )
    predictions.sort(key=lambda row: (row["model_id"], row["fold_id"], row["row_id"]))
    scores = _scorecard(effective, folds["evaluation"], predictions)
    if study_report is not None:
        scores["study"] = study_report
    fold_rows = [
        {**row, "table": table}
        for table in ("train", "evaluation")
        for row in sorted(
            folds[table], key=lambda item: (item["fold_id"], item["row_id"])
        )
    ]
    exclusions = [
        {"stage": "dataset", "reason": reason, "count": count}
        for reason, count in sorted(cohort.get("exclusions", {}).items())
    ]
    exclusions.extend(
        {**row, "stage": "split", "count": 1}
        for row in sorted(
            folds["exclusions"], key=lambda item: (item["fold_id"], item["row_id"])
        )
    )
    scores["counts"] = {
        "training": len(folds["train"]),
        "evaluation": len(folds["evaluation"]),
        "predictions": len(predictions),
        "exclusions": sum(row["count"] for row in exclusions),
    }
    manifest = {
        **identity,
        "run_id": run_id,
        "identity": identity,
        "seed": effective["seed"],
        "data_provenance": provenance,
        "feature_schema": feature_schema,
        "feature_versions": {
            spec.name: spec.version
            for spec in _graph(config.features, feature_registry)
        },
        "feature_implementation": _implementation(
            _graph(config.features, feature_registry), None
        ),
        "training_ids": {
            fold_id: [row["row_id"] for row in rows]
            for fold_id, rows in _by_fold(folds["train"]).items()
        },
        "model_versions": {
            model_id: next(iter(fitted_folds.values()))["version"]
            for model_id, fitted_folds in fitted.items()
        },
    }
    resolved = {
        **effective,
        "run_context": {
            "snapshot_id": snapshot.snapshot_id,
            "data_provenance": provenance,
            "decision_policy": {
                "task": effective["task"],
                "minutes_before": config.minutes_before,
            },
            "fold_windows": config.fold_windows(),
        },
    }
    complete = write_run(
        home,
        manifest,
        config=resolved,
        folds=fold_rows,
        predictions=predictions,
        scores=scores,
        exclusions=exclusions,
        fitted={"models": fitted},
    )
    return _result(*complete)
