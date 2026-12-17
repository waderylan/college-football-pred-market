"""Allowlisted custom models evaluated on the registered Batch 1 holdouts."""

import re
from math import isfinite
from pathlib import Path

import numpy as np
import polars as pl

from satlab.core import zoo
from satlab.core.contracts import ContractError
from satlab.domains.cfb import batch, cohorts, possessions, research, scoring
from satlab.models import portable

_KEYS = {"name", "task", "algorithm", "features", "season", "pool", "seed"}
_FIXED = {"carry", "empirical", "mean"}
_BOUNDS = {
    "alpha": (0.00001, 10000.0, False),
    "iterations": (1, 200, True),
    "depth": (2, 8, True),
    "learning_rate": (0.01, 0.3, False),
}
_SEASONS = (*research.EVALUATION, research.STRESS)


def options() -> dict:
    """Return public selections derived from registered task definitions."""
    classes = {
        "drive": list(possessions.DRIVE_CLASSES.values()),
        "passer": ["other", "primary"],
    }
    return {
        task: {
            "features": sorted({col for _, cols in variants.values() for col in cols}),
            "algorithms": sorted({algorithm for algorithm, _ in variants.values()}),
            "classes": classes.get(task, []),
        }
        for task, variants in batch.variants().items()
    }


def _require(condition, key):
    if not condition:
        raise ContractError("invalid_custom_spec", key)


def validate(spec: dict) -> dict:
    """Validate a JSON-compatible specification without touching data or fitting."""
    _require(isinstance(spec, dict), "spec")
    _require(_KEYS <= spec.keys() <= _KEYS | {"parameters"}, "fields")
    name = spec["name"].strip() if isinstance(spec["name"], str) else ""
    _require(
        isinstance(spec["name"], str)
        and len(spec["name"]) <= 50
        and bool(re.fullmatch(r"[A-Za-z0-9 ._-]{1,50}", name)),
        "name",
    )
    available = options()
    task = spec["task"]
    _require(isinstance(task, str) and task in available, "task")
    algorithm = spec["algorithm"]
    _require(algorithm in available[task]["algorithms"], "algorithm")
    columns = spec["features"]
    _require(
        isinstance(columns, list) and all(isinstance(c, str) for c in columns),
        "features",
    )
    _require(
        len(columns) == len(set(columns))
        and set(columns) <= set(available[task]["features"]),
        "features",
    )
    if algorithm in _FIXED:
        _require((algorithm, columns) in batch.variants()[task].values(), "features")
    else:
        _require(bool(columns), "features")
    season, seed = spec["season"], spec["seed"]
    _require(type(season) is int and season in _SEASONS, "season")
    _require(spec["pool"] in ("full", "recent"), "pool")
    _require(type(seed) is int and 0 <= seed <= (2**31 - 1), "seed")
    parameters = spec.get("parameters", {})
    allowed = (
        {"iterations", "depth", "learning_rate"}
        if algorithm == "catboost"
        else {"alpha"}
        if algorithm in {"ridge", "logistic", "poisson"}
        else set()
    )
    _require(
        isinstance(parameters, dict) and parameters.keys() <= allowed, "parameters"
    )
    for key, value in parameters.items():
        low, high, integral = _BOUNDS[key]
        _require(
            type(value) in ((int,) if integral else (int, float))
            and low <= value <= high
            and isfinite(value),
            key,
        )
    return dict(spec, name=name, features=list(columns), parameters=dict(parameters))


def _report(task, model, test):
    return scoring.score(task, test, portable.predict(model, test), model)


def _importance(task, model, test, primary, point, seed):
    generator = np.random.default_rng(seed)
    permutation = generator.permutation(test.height)
    values = []
    for name in model["columns"]:
        altered = test.with_columns(test[name].gather(permutation))
        losses, _, _ = _report(task, model, altered)
        loss = losses.group_by("game_id").agg(pl.col(primary).mean())[primary].mean()
        values.append({"name": name, "value": float(loss - point)})
    return sorted(values, key=lambda item: (-item["value"], item["name"]))


def train(output: Path, tables: Path, spec: dict, destination: Path) -> dict:
    """Fit one custom model and its registered control, then publish portable states."""
    spec = validate(spec)
    if not destination.is_dir() or any(destination.iterdir()):
        raise ContractError("invalid_custom_destination", "destination")
    header = zoo.read_catalog(output / "zoo")
    if header["snapshot"] != tables.parent.name:
        raise ContractError("custom_snapshot_mismatch", "snapshot")
    task, season, pool = (spec[key] for key in ("task", "season", "pool"))
    membership = pl.read_parquet(tables / "football/folds.parquet")
    cutoff = (
        pl.scan_parquet(output / "margin.parquet")
        .filter(pl.col("season") == season)
        .select(pl.col("decision_at").min())
        .collect()
        .item()
    )
    earlier, held = cohorts.split(
        pl.read_parquet(output / f"{task}.parquet"), membership, season, pool, cutoff
    )
    primary = batch.TASKS[task]["primary"]
    runs, models = batch.evaluate(
        task, season, pool, earlier, held, cutoff, destination, custom=spec
    )
    for run in runs:
        del run["draws"]
    custom, baseline = runs
    custom["name"] = spec["name"]
    importance = _importance(
        task,
        models[custom["id"]],
        held,
        primary,
        custom["metrics"][primary],
        spec["seed"],
    )
    catalog = {
        **{
            key: value
            for key, value in header.items()
            if key not in {"runs", "summary", "archive_sha256"}
        },
        "seed": spec["seed"],
        "spec": spec,
        "runs": runs,
        "summary": [],
        "importance": importance,
    }
    zoo.publish(destination, catalog, models)
    return {"run": custom, "baseline": baseline, "importance": importance}
