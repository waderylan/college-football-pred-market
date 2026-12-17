"""Chronological nested search, fixed-parameter ablations, and a week placebo."""

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import product
from math import isfinite, prod
from numbers import Real
from random import Random

from threadpoolctl import threadpool_limits

from satlab.core.artifacts import digest
from satlab.core.contracts import ContractError
from satlab.core.features import _graph
from satlab.core.metrics import evaluate
from satlab.core.runner import (
    _by_fold,
    _configuration,
    _fit_fold,
    _model_parameters,
    _run_prepared,
)
from satlab.core.splits import build_folds
from satlab.core.store import key_string
from satlab.core.tracking import Tracker


@dataclass(frozen=True)
class StudySpec:
    challenger: str
    remove_groups: tuple[str, ...]
    grid: Mapping[str, Sequence[float]]
    max_trials: int
    placebo_seed: int = 42


def _study_config(spec, config, registry):
    key_string(spec.challenger, "challenger")
    models = {model["id"]: model for model in config["models"]}
    if spec.challenger not in models or spec.challenger == config["baseline"]:
        raise ContractError("invalid_challenger", spec.challenger)
    challenger = models[spec.challenger]
    if type(spec.max_trials) is not int or spec.max_trials < 1:
        raise ContractError("invalid_trial_budget", "max_trials")
    if type(spec.placebo_seed) is not int or spec.placebo_seed < 0:
        raise ContractError("invalid_placebo_seed", "placebo_seed")
    parameter = {"ridge": "alpha", "logistic": "C"}.get(challenger["estimator"])
    for name in spec.grid:
        if name != parameter:
            raise ContractError("invalid_study_parameter", name)
    if prod(len(values) for values in spec.grid.values()) > spec.max_trials:
        raise ContractError("study_budget_exceeded", "max_trials")
    grid = {}
    for name, values in sorted(spec.grid.items()):
        if (
            not values
            or any(
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
                or value <= 0
                for value in values
            )
            or len(set(values)) != len(values)
        ):
            raise ContractError("invalid_study_grid", name)
        grid[name] = sorted(map(float, values))

    groups = [key_string(group, "remove_groups") for group in spec.remove_groups]
    if not groups or len(groups) != len(set(groups)):
        raise ContractError("invalid_remove_groups", "remove_groups")
    definitions = _graph(config["features"], registry)
    available = {definition.name for definition in definitions}
    removed_columns = {}
    for group in groups:
        if group not in available:
            raise ContractError("unknown_ablation_group", group)
        removed = {group}
        columns = set()
        for definition in definitions:
            if definition.name in removed or removed.intersection(
                definition.inputs.upstream
            ):
                removed.add(definition.name)
                columns.update(definition.outputs)
        affected = [column for column in challenger["columns"] if column in columns]
        if not affected or len(affected) == len(challenger["columns"]):
            raise ContractError("invalid_ablation_columns", group)
        removed_columns[group] = affected
    variants = [f"{spec.challenger}/without/{group}" for group in groups]
    placebo = f"{spec.challenger}/placebo/{groups[0]}"
    conflicts = models.keys() & {*variants, placebo}
    if conflicts:
        raise ContractError("duplicate_model_id", min(conflicts))
    return {
        "challenger": spec.challenger,
        "remove_groups": groups,
        "grid": grid,
        "max_trials": spec.max_trials,
        "placebo_seed": spec.placebo_seed,
        "inner_block": "utc_week",
        "removed_columns": removed_columns,
        "ablation_ids": dict(zip(groups, variants, strict=True)),
        "placebo_id": placebo,
    }


def _week(at: datetime) -> datetime:
    return at.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(
        days=at.weekday()
    )


def _inner(training, labels, outer_cutoff):
    by_group = defaultdict(set)
    for row in training:
        by_group[row["group_id"]].add(_week(row["decision_at"]))
    eligible = {next(iter(weeks)) for weeks in by_group.values() if len(weeks) == 1}
    if not eligible:
        return None, None
    start = max(eligible)
    try:
        stop = min(start + timedelta(days=7), outer_cutoff)
    except OverflowError:
        stop = outer_cutoff
    window = {"fold_id": "inner", "start": start, "end": stop}
    try:
        folds = build_folds(
            training, labels, [window], outer_cutoff - timedelta(microseconds=1)
        )
    except ContractError as exc:
        if exc.code not in ("empty_training", "empty_evaluation"):
            raise
        return None, start
    if not any(row["target"] is not None for row in folds["evaluation"]):
        return None, start
    return folds, start


def _simplicity(parameters):
    # Stronger regularization is the simpler model at the same measured loss.
    return -parameters.get("alpha", 0), parameters.get("C", 0)


def _shuffle(features, training, evaluation, columns, seed, fold_id):
    result = {}
    for partition, rows in (("train", training), ("evaluation", evaluation)):
        weeks = defaultdict(list)
        for row in rows:
            weeks[_week(row["decision_at"])].append(row["row_id"])
        for week, week_rows in sorted(weeks.items()):
            ids = sorted(week_rows)
            shuffled = ids.copy()
            Random(int(digest([seed, fold_id, partition, week]), 16)).shuffle(shuffled)
            if len(ids) > 1 and shuffled == ids:
                shuffled = shuffled[1:] + shuffled[:1]
            for key, donor in zip(ids, shuffled, strict=True):
                result[key] = {
                    **features[key],
                    **{column: features[donor][column] for column in columns},
                }
    return result


def _effect(labels, full, variant, metric):
    reports = evaluate(labels, full, metric=metric, challenger=variant)
    paired = reports["paired"]
    matched = paired["matched_ids"]
    original = {row["row_id"]: row for row in full}
    altered = {row["row_id"]: row for row in variant}
    full_losses = reports["baseline"]["row_losses"]
    altered_losses = reports["challenger"]["row_losses"]
    interval = paired["interval"]
    return {
        "delta": -paired["improvement"] if paired["improvement"] is not None else None,
        "interval": [-interval[1], -interval[0]] if interval is not None else None,
        "interval_status": paired["interval_status"],
        "matched_ids": matched,
        "coverage": paired["coverage"],
        "full_loss": paired["baseline_loss"],
        "ablated_loss": paired["challenger_loss"],
        "rows": [
            {
                "row_id": key,
                "group_id": original[key]["group_id"],
                "fold_id": original[key]["fold_id"],
                "full_prediction": original[key]["prediction"],
                "ablated_prediction": altered[key]["prediction"],
                "full_loss": full_losses[key],
                "ablated_loss": altered_losses[key],
            }
            for key in matched
        ],
    }


@dataclass(frozen=True)
class _Pipeline:
    config: dict
    estimator_factory: Callable
    tracker: Tracker
    experiment_id: str
    attempt_id: str

    def _tracked(self, kind, fold_id, model, training, validation, features, run_id):
        context = {
            "kind": kind,
            "fold_id": fold_id,
            "model_id": model["id"],
            "parameters": _model_parameters(model),
            "parent_attempt_id": self.attempt_id,
        }
        with self.tracker.attempt(self.experiment_id, context=context) as attempt:
            predictions, state = _fit_fold(
                model,
                training,
                validation,
                features,
                self.estimator_factory,
                self.config["seed"],
                run_id,
            )
            result = {"fit_status": state.get("fit_status", "fitted")}
            if kind == "inner_trial":
                result["loss"] = evaluate(
                    validation, predictions, metric=self.config["metric"]
                )["baseline"]["loss"]
            attempt.succeed(result=result)
        return predictions, state, result

    def _search(self, fold_id, model, training, outer_cutoff, labels, features, run_id):
        study = self.config["study"]
        inner, cutoff = _inner(training, labels, outer_cutoff)
        default = _model_parameters(model)
        if model["estimator"] == "ridge":
            default.setdefault("alpha", 1.0)
        elif model["estimator"] == "logistic":
            default.setdefault("C", 1.0)
        report = {
            "chosen_parameters": default,
            "status": "insufficient_inner_history",
            "inner_cutoff": cutoff,
            "inner_train_ids": [],
            "inner_validation_ids": [],
            "inner_exclusions": {},
            "trials": [],
        }
        if inner is None:
            return report
        training = sorted(inner["train"], key=lambda row: row["row_id"])
        validation = sorted(inner["evaluation"], key=lambda row: row["row_id"])
        report.update(
            inner_train_ids=[row["row_id"] for row in training],
            inner_validation_ids=[row["row_id"] for row in validation],
            inner_exclusions=dict(
                Counter(row["reason"] for row in inner["exclusions"])
            ),
        )
        successes = []
        for values in product(*study["grid"].values()):
            parameters = {**default, **dict(zip(study["grid"], values, strict=True))}
            candidate = {**model, **parameters}
            trial = {"parameters": parameters, "status": "succeeded", "loss": None}
            try:
                _, _, result = self._tracked(
                    "inner_trial",
                    fold_id,
                    candidate,
                    training,
                    validation,
                    features,
                    run_id,
                )
            except (ValueError, RuntimeError) as exc:
                if isinstance(exc, ContractError) and exc.status == 4:
                    raise
                trial.update(
                    status="failed",
                    error=exc.code
                    if isinstance(exc, ContractError)
                    else type(exc).__name__,
                )
            else:
                trial["loss"] = result["loss"]
                successes.append(trial)
            report["trials"].append(trial)
        if successes:
            winner = min(
                successes,
                key=lambda trial: (trial["loss"], _simplicity(trial["parameters"])),
            )
            report.update(status="tuned", chosen_parameters=winner["parameters"])
        else:
            report["status"] = "all_trials_failed"
        return report

    def __call__(self, folds, labels, features, run_id):
        study = self.config["study"]
        challenger = study["challenger"]
        models = {model["id"]: model for model in self.config["models"]}
        outer_train = _by_fold(folds["train"])
        predictions = defaultdict(list)
        fitted = defaultdict(dict)
        reports = {}
        placebo_group = study["remove_groups"][0]
        with threadpool_limits(limits=1):
            for fold_id, validation in _by_fold(folds["evaluation"]).items():
                training = outer_train[fold_id]
                report = self._search(
                    fold_id,
                    models[challenger],
                    training,
                    validation[0]["cutoff"],
                    labels,
                    features,
                    run_id,
                )
                reports[fold_id] = report
                full = {**models[challenger], **report["chosen_parameters"]}
                variants = [
                    {
                        **full,
                        "id": study["ablation_ids"][group],
                        "columns": [
                            column
                            for column in full["columns"]
                            if column not in removed
                        ],
                    }
                    for group, removed in study["removed_columns"].items()
                ]
                placebo = {**full, "id": study["placebo_id"]}
                shuffled = _shuffle(
                    features,
                    training,
                    validation,
                    study["removed_columns"][placebo_group],
                    study["placebo_seed"],
                    fold_id,
                )
                for model in [
                    *{**models, challenger: full}.values(),
                    *variants,
                    placebo,
                ]:
                    model_id = model["id"]
                    model_features = shuffled if model_id == placebo["id"] else features
                    rows, state, _ = self._tracked(
                        "outer_fit",
                        fold_id,
                        model,
                        training,
                        validation,
                        model_features,
                        run_id,
                    )
                    predictions[model_id].extend(rows)
                    fitted[model_id][fold_id] = state

        metric = self.config["metric"]
        evaluation = folds["evaluation"]
        ablations = {
            group: _effect(
                evaluation, predictions[challenger], predictions[variant], metric
            )
            for group, variant in study["ablation_ids"].items()
        }
        placebo_result = _effect(
            evaluation,
            predictions[challenger],
            predictions[study["placebo_id"]],
            metric,
        )
        report = {
            "challenger": challenger,
            "folds": reports,
            "ablations": ablations,
            "placebo": {"group": placebo_group, **placebo_result},
        }
        return (
            [row for rows in predictions.values() for row in rows],
            dict(fitted),
            report,
        )


def run_study(
    home,
    snapshot,
    config,
    *,
    study: StudySpec,
    dataset_builder,
    feature_registry,
    estimator_factory,
    tracker=None,
    lock_path=None,
):
    """Run one M06 experiment with nested selection and fixed-parameter controls."""
    effective, schema = _configuration(config, feature_registry)
    effective["study"] = _study_config(study, effective, feature_registry)
    experiment_id = digest(effective)
    tracker = Tracker(home) if tracker is None else tracker
    context = {"kind": "study", "snapshot_id": snapshot.snapshot_id}
    with tracker.attempt(experiment_id, context=context) as attempt:
        pipeline = _Pipeline(
            effective, estimator_factory, tracker, experiment_id, attempt.attempt_id
        )
        result = _run_prepared(
            home,
            snapshot,
            config,
            effective,
            schema,
            dataset_builder,
            feature_registry,
            estimator_factory,
            lock_path,
            study_fit=pipeline,
        )
        attempt.succeed(run_id=result["run_id"], result={"counts": result["counts"]})
        return {**result, "attempt_id": attempt.attempt_id}
