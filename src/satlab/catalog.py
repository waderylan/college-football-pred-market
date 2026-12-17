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


def predict_shadow(home: Path, alias: str, snapshot_id: str, at: str) -> dict:
    from satlab.core.registry import resolve_alias
    from satlab.core.shadow import issue_forecasts

    at = timestamp(at, "at")
    model = resolve_alias(home, alias, at=at)
    domain, task = model.manifest["domain"], model.manifest["task"]
    loader = _DOMAINS.get(domain)
    if loader is None:
        raise ContractError("unknown_domain", domain)
    builder, registry, _, _ = loader(task)
    if domain == "cfb":
        from satlab.domains.cfb.decisions import pregame_decisions

        decisions = partial(pregame_decisions, task=task)
    else:

        def decisions(snapshot, minutes):
            return builder(snapshot, minutes)["decisions"]

    return issue_forecasts(
        home,
        model,
        read_snapshot(home, snapshot_id),
        at,
        alias=alias,
        decision_builder=decisions,
        feature_registry=registry,
    )


def score_shadow(home: Path, as_of: str, snapshot_id: str | None) -> dict:
    from satlab.core.shadow import score_forecasts

    at = timestamp(as_of, "as_of")
    domain = None
    if snapshot_id is not None:
        snapshot = read_snapshot(home, snapshot_id)
        domain = snapshot.manifest["parser_version"].partition(".")[0]
        if domain not in _DOMAINS:
            raise ContractError("invalid_label_snapshot", snapshot_id)
    return score_forecasts(
        home,
        at,
        label_provider=_shadow_labels,
        snapshot_id=snapshot_id,
        snapshot_domain=domain,
    )


def _shadow_labels(snapshot, domain, task, horizon, forecasts, at):
    if domain == "cfb":
        from satlab.domains.cfb.decisions import shadow_labels

        return shadow_labels(snapshot, task, forecasts, at)
    if domain == "demand":
        from satlab.domains.demand.decisions import build_decisions

        selected = {row["row_id"]: [] for row in forecasts}
        for label in build_decisions(snapshot, horizon)["labels"]:
            if label["row_id"] in selected:
                selected[label["row_id"]].append(label)
        return selected
    raise ContractError("unknown_domain", domain)


def monitor_shadow(home: Path, alias: str, challenger: str | None = None) -> dict:
    from satlab.core.monitor import monitor_report
    from satlab.core.registry import resolve_alias
    from satlab.core.shadow import read_forecasts, read_scores

    model = resolve_alias(home, alias)
    contender = None
    if challenger is not None:
        challenger_model = resolve_alias(home, challenger)
        for field in ("domain", "task", "horizon"):
            if model.manifest[field] != challenger_model.manifest[field]:
                raise ContractError("incompatible_challenger", field)
        contender = read_forecasts(home, challenger_model.version_id)
    kind = (
        "binary" if model.manifest["metric"] in ("brier", "log_loss") else "regression"
    )
    report = monitor_report(
        model.manifest["training_stats"],
        read_forecasts(home, model.version_id),
        read_scores(home),
        kind=kind,
        challenger=contender,
    )
    return {
        "alias": alias,
        "version_id": model.version_id,
        "challenger": challenger,
        **report,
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
