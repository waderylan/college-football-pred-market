import json
from functools import partial
from pathlib import Path

from satlab.core.config import ExperimentConfig, load_config, load_study_config
from satlab.core.contracts import ContractError
from satlab.core.features import build_features
from satlab.core.store import canonical_json, read_snapshot, timestamp, write_snapshot

_CFB_TASKS = {
    "pregame_margin": ({"mae"}, {"mean", "ridge", "catboost"}),
    "pregame_win": ({"log_loss", "brier"}, {"prevalence", "logistic"}),
}
_LEARNED_PARAMETERS = {"ridge": "alpha", "logistic": "C"}


def _cfb_components(task):
    if task not in _CFB_TASKS:
        raise ContractError("unknown_task", task)
    from satlab.domains.cfb.decisions import HORIZONS, build_decisions
    from satlab.domains.cfb.features import FEATURE_SPECS

    return (
        partial(build_decisions, task=task),
        FEATURE_SPECS,
        HORIZONS,
        _CFB_TASKS[task],
    )


def _demand_components(task):
    from satlab.domains.demand.decisions import HORIZON, TASK, build_decisions
    from satlab.domains.demand.features import FEATURE_SPECS

    if task != TASK:
        raise ContractError("unknown_task", task)
    return build_decisions, FEATURE_SPECS, (HORIZON,), ({"mae"}, {"mean", "ridge"})


_DOMAINS = {"cfb": _cfb_components, "demand": _demand_components}


def run_config(home: Path, path: Path, snapshot_id: str) -> dict:
    config = load_config(path)
    dataset_builder, registry = _bind_experiment(config)

    from satlab.core.runner import run_experiment
    from satlab.models.estimators import fit_model

    snapshot = read_snapshot(home, snapshot_id)
    return run_experiment(
        home,
        snapshot,
        config,
        dataset_builder=dataset_builder,
        feature_registry=registry,
        estimator_factory=fit_model,
    )


def demo_demand(home: Path, seed: int) -> dict:
    from satlab.domains.demand.source import generate_snapshot

    config = Path(__file__).resolve().parents[2] / "configs" / "demand.yaml"
    snapshot = generate_snapshot(home, seed=seed)
    return {
        "snapshot_id": snapshot.snapshot_id,
        **run_config(home, config, snapshot.snapshot_id),
    }


def study_config(home: Path, path: Path, snapshot_id: str) -> dict:
    profile = load_study_config(path)
    config = load_config(path.parent / profile.base)
    dataset_builder, registry = _bind_experiment(config)

    from satlab.core.studies import StudySpec, run_study
    from satlab.models.estimators import fit_model

    study = StudySpec(
        challenger=profile.challenger,
        remove_groups=tuple(profile.remove_groups),
        grid=profile.grid,
        max_trials=profile.max_trials,
        placebo_seed=profile.placebo_seed,
    )
    snapshot = read_snapshot(home, snapshot_id)
    return run_study(
        home,
        snapshot,
        config,
        study=study,
        dataset_builder=dataset_builder,
        feature_registry=registry,
        estimator_factory=fit_model,
    )


def _bind_experiment(config: ExperimentConfig):
    loader = _DOMAINS.get(config.domain)
    if loader is None:
        raise ContractError("unknown_domain", config.domain)
    dataset_builder, registry, horizons, policies = loader(config.task)

    if config.minutes_before not in horizons:
        raise ContractError("invalid_horizon", "minutes_before")
    allowed_metrics, allowed_estimators = policies
    for metric in (config.metric, *config.diagnostics):
        if metric not in allowed_metrics:
            raise ContractError("incompatible_metric", metric)
    if (
        len(set(config.diagnostics)) != len(config.diagnostics)
        or config.metric in config.diagnostics
    ):
        raise ContractError("duplicate_metric", "diagnostics")

    columns = set()
    seen_features = set()
    for name in config.features:
        if name not in registry:
            raise ContractError("unknown_feature", name)
        if name in seen_features:
            raise ContractError("duplicate_feature", name)
        seen_features.add(name)
        columns.update(registry[name].outputs)

    seen_models = set()
    for model in config.models:
        if model.id in seen_models:
            raise ContractError("duplicate_model_id", model.id)
        seen_models.add(model.id)
        if model.estimator not in allowed_estimators:
            raise ContractError("incompatible_estimator", model.estimator)
        parameter = _LEARNED_PARAMETERS.get(model.estimator)
        for field in sorted(
            model.model_fields_set.intersection(_LEARNED_PARAMETERS.values())
        ):
            if field != parameter or getattr(model, field) is None:
                raise ContractError("invalid_parameter", f"{model.id}.{field}")
        if parameter is not None and getattr(model, parameter) is None:
            setattr(model, parameter, 1.0)
        learned = model.estimator not in ("mean", "prevalence")
        if model.columns is None:
            model.columns = sorted(columns) if learned else []
        for column in model.columns:
            if column not in columns:
                raise ContractError("invalid_feature_column", column)
        if len(set(model.columns)) != len(model.columns):
            raise ContractError("duplicate_feature_column", model.id)
        if bool(model.columns) != learned:
            raise ContractError("invalid_model_columns", model.id)
    if config.baseline not in seen_models:
        raise ContractError("unknown_baseline", config.baseline)
    return dataset_builder, registry


def materialize_task_features(
    home: Path, snapshot_id: str, task: str, names: list[str], minutes: int
) -> dict:
    if task != "pregame_margin":
        raise ContractError("unknown_task", task)

    from satlab.domains.cfb.decisions import pregame_decisions
    from satlab.domains.cfb.features import FEATURE_SPECS

    snapshot = read_snapshot(home, snapshot_id)
    result = build_features(
        pregame_decisions(snapshot, minutes),
        snapshot,
        names,
        registry=FEATURE_SPECS,
        cache_home=home,
        domain="cfb",
    )
    return {
        "snapshot_id": snapshot_id,
        "feature_id": result["feature_id"],
        "cache_hit": result["cache_hit"],
        "coverage": result["coverage"],
        "provenance": result["provenance"],
    }


def materialize_cfb_folds(home: Path, snapshot_id: str, path: Path) -> dict:
    from satlab.core.splits import build_folds
    from satlab.domains.cfb.decisions import build_decisions

    minutes, score_as_of, windows = _read_windows(path)
    snapshot = read_snapshot(home, snapshot_id)
    cohort = build_decisions(snapshot, minutes)
    folds = build_folds(cohort["decisions"], cohort["labels"], windows, score_as_of)
    metadata = {
        "snapshot_id": snapshot.snapshot_id,
        "score_as_of": score_as_of,
        "minutes": minutes,
        "windows": [
            {
                "fold_id": window["fold_id"],
                "start": timestamp(window["start"], "start"),
                "end": timestamp(window["end"], "end"),
            }
            for window in windows
        ],
        "provenance": snapshot.manifest["provenance"],
    }
    facts = [_fold_fact("split.metadata", "config", score_as_of, metadata)]
    facts.extend(
        _fold_fact(
            f"split.{table}",
            canonical_json([row["fold_id"], row["row_id"]]),
            row["cutoff"],
            row,
        )
        for table, rows in folds.items()
        for row in rows
    )
    artifact = write_snapshot(
        home, facts, parser_version="split.1", parent_ids=[snapshot_id]
    )
    return {"split_id": artifact.snapshot_id, **metadata, **folds}


def simulate_cfb(
    home: Path, snapshot_id: str, draws: int, seed: int, windows_path: Path | None
) -> dict:
    from satlab.domains.cfb.simulation_experiment import run_simulation

    default = Path(__file__).resolve().parents[2] / "configs" / "windows.json"
    minutes, score_as_of, windows = _read_windows(windows_path or default)
    return run_simulation(
        home,
        read_snapshot(home, snapshot_id),
        draws=draws,
        seed=seed,
        minutes=minutes,
        windows=windows,
        score_as_of=score_as_of,
    )


def _read_windows(path: Path):
    try:
        configuration = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ContractError("read_failed", "windows", 4) from exc
    except (UnicodeError, ValueError) as exc:
        raise ContractError("invalid_json", "windows") from exc
    if not isinstance(configuration, dict) or not isinstance(
        configuration.get("windows"), list
    ):
        raise ContractError("invalid_windows", "windows")
    minutes = configuration.get("minutes", 90)
    if type(minutes) is not int:
        raise ContractError("invalid_horizon", "minutes")
    score_as_of = timestamp(configuration.get("score_as_of"), "score_as_of")
    return minutes, score_as_of, configuration["windows"]


def _fold_fact(source, key, when, payload):
    return {
        "source": source,
        "key": key,
        "revision": 0,
        "event_at": when,
        "ready_at": when,
        "received_at": when,
        "provenance": "synthetic",
        "payload": payload,
    }
