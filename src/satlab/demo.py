"""The complete offline research and paper decision demo."""

import subprocess
import sys
from dataclasses import asdict, is_dataclass, replace
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import polars as pl

from satlab.catalog import (
    demo_demand,
    predict_shadow,
    run_config,
    score_shadow,
    simulate_cfb,
    study_config,
)
from satlab.core.artifacts import digest, text_digest
from satlab.core.bundle import export_bundle, score_bundle
from satlab.core.contracts import ContractError
from satlab.core.registry import register_model
from satlab.core.replay import as_of
from satlab.core.runner import _digests
from satlab.core.store import canonical_json, read_snapshot, timestamp
from satlab.domains.cfb.demo_inputs import correct_demo_outcome, paper_inputs
from satlab.domains.cfb.source import OUTCOME_SOURCE, import_cfb
from satlab.models.estimators import fit_model

_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS = _ROOT / "configs"
_CORRECTED_GAME = "week-03-1"
_FORECAST_MODEL = "logistic"


def _football_snapshot(home: Path) -> dict:
    with TemporaryDirectory(prefix="season-", dir=home) as temporary:
        out = Path(temporary)
        run = subprocess.run(
            [
                sys.executable,
                str(_ROOT / "fixtures" / "cfb" / "generate.py"),
                "--out",
                str(out),
            ],
            capture_output=True,
            check=False,
        )
        if run.returncode:
            raise ContractError("demo_fixture_failed", "football", 4)
        return import_cfb(
            home,
            plays=out / "plays.parquet",
            schedule=out / "schedule.csv",
            outcomes=out / "outcomes.csv",
            aliases=out / "aliases.csv",
        )


def _model_forecasts(home, snapshot, run_id):
    root = home / "runs" / run_id
    expected = (
        pl.read_parquet(root / "predictions.parquet")
        .filter(pl.col("model_id") == _FORECAST_MODEL)
        .sort("fold_id", "decision_at", "row_id")
        .to_dicts()
    )
    times = sorted({(row["fold_id"], row["decision_at"]) for row in expected})
    versions = {}
    forecasts = []
    for fold_id, at in times:
        alias = f"demo-win-{fold_id}"
        if fold_id not in versions:
            versions[fold_id] = register_model(
                home, run_id, _FORECAST_MODEL, fold_id, alias
            )["version_id"]
        forecasts.extend(
            predict_shadow(home, alias, snapshot.snapshot_id, at)["forecasts"]
        )

    by_key = {(row["fold_id"], row["row_id"]): row for row in forecasts}
    if len(by_key) != len(forecasts) or set(by_key) != {
        (row["fold_id"], row["row_id"]) for row in expected
    }:
        raise ContractError("demo_prediction_mismatch", "keys", 4)
    for row in expected:
        forecast = by_key[row["fold_id"], row["row_id"]]
        if abs(forecast["prediction"] - row["prediction"]) > 1e-10:
            raise ContractError("demo_prediction_mismatch", row["row_id"], 4)
    return sorted(forecasts, key=lambda row: (row["decision_at"], row["forecast_id"]))


def _outcome_history(home, snapshot, corrected, forecasts):
    groups = {row["group_id"] for row in forecasts}
    initial_times = [
        fact["known_at"]
        for fact in snapshot.facts
        if fact["source"] == OUTCOME_SOURCE and fact["key"] in groups
    ]
    latest = max(
        fact["known_at"]
        for fact in corrected.facts
        if fact["source"] == OUTCOME_SOURCE and fact["key"] == _CORRECTED_GAME
    )
    immediately_before = latest - timedelta(microseconds=1)
    replay = as_of(
        corrected,
        [
            {
                "row_id": name,
                "source": OUTCOME_SOURCE,
                "key": _CORRECTED_GAME,
                "decision_at": at,
            }
            for name, at in (("before", immediately_before), ("after", latest))
        ],
    )
    settlement = {
        "pending": score_shadow(
            home, min(initial_times) - timedelta(microseconds=1), snapshot.snapshot_id
        ),
        "original": score_shadow(home, max(initial_times), snapshot.snapshot_id),
        "revised": score_shadow(home, latest, corrected.snapshot_id),
    }
    return {row["row_id"]: row for row in replay}, settlement


def _paper(forecasts, score_vintages):
    from satlab.markets.consensus import consensus, price_movement
    from satlab.markets.paper import PaperPolicy, Settlement, replay_paper

    inputs = paper_inputs(forecasts)
    contracts = {item["decision"].decision_id: item["contract"] for item in inputs}
    decisions, depth, books, quotes = [], [], [], []
    for item in inputs:
        decision, contract = item["decision"], item["contract"]
        quoted = consensus(contract, item["books"], decision.decision_at)
        quotes.append(
            {
                "decision_id": decision.decision_id,
                "group_id": contract.group_id,
                "consensus": quoted,
                "price_movement_30m": price_movement(
                    contract,
                    item["books"],
                    decision.decision_at + timedelta(minutes=30),
                ),
            }
        )
        decisions.append(replace(decision, gate_reason=quoted["reason"]))
        depth.extend(item["depth"])
        books.extend(item["books"])

    settlements = {}
    for vintage in score_vintages.values():
        for row in vintage["scores"]:
            if row["status"] not in ("resolved", "revised"):
                continue
            key = row["forecast_id"], row["label_revision"]
            at = timestamp(row["label_available_at"], "label_available_at")
            settlements[key] = Settlement(
                contract=contracts[row["forecast_id"]],
                revision=row["label_revision"],
                outcome="win" if row["target"] == 1 else "loss",
                source_at=at,
                received_at=at,
            )
    policy = PaperPolicy()
    reports = {
        name: replay_paper(
            decisions,
            depth,
            list(settlements.values()),
            as_of=timestamp(vintage["as_of"], "as_of"),
            policy=policy,
        )
        for name, vintage in score_vintages.items()
    }
    return _portable(
        {
            "period": "full_game",
            "contracts": list(contracts.values()),
            "decisions": decisions,
            "depth_quotes": depth,
            "book_quotes": books,
            "settlements": list(settlements.values()),
            "policy": policy,
            "coverage": quotes,
            "reports": reports,
        }
    )


def _portable(value):
    if is_dataclass(value):
        return _portable(asdict(value))
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable(item) for item in value]
    return value


def _prediction_records(rows):
    ordered = sorted(
        rows, key=lambda row: (row["model_id"], row["fold_id"], row["row_id"])
    )
    return [
        {
            name: row[name]
            for name in (
                "model_id",
                "fold_id",
                "row_id",
                "group_id",
                "prediction",
                "status",
            )
        }
        for row in ordered
    ]


def _portable_bundle(home, run_id, records):
    path = home / "bundles" / f"{run_id}.zip"
    if not path.exists():
        try:
            export_bundle(home, run_id, path)
        except ContractError as exc:
            if exc.code != "bundle_exists":
                raise
    report = score_bundle(path, estimator_factory=fit_model)
    restored = _prediction_records(report["predictions"])
    if report["run_id"] != run_id or len(records) != len(restored):
        raise ContractError("demo_bundle_mismatch", run_id, 4)
    for before, after in zip(records, restored, strict=True):
        keys = ("model_id", "fold_id", "row_id", "group_id", "status")
        if (
            any(before[key] != after[key] for key in keys)
            or abs(before["prediction"] - after["prediction"]) > 1e-10
        ):
            raise ContractError("demo_bundle_mismatch", before["row_id"], 4)
    return path, report["bundle_id"]


def _paper_artifact(home: Path, report: dict) -> Path:
    folder = home / "paper"
    folder.mkdir(exist_ok=True)
    path = folder / f"{digest(report)}.json"
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=folder, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(canonical_json(report))
        except OSError:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def demo_all(home: Path, seed: int = 42) -> dict:
    """Run in a stable demo namespace, away from user-selected aliases and forecasts."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ContractError("invalid_seed", "seed")
    home = Path(home)
    try:
        return _demo_all(home, seed)
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise ContractError("demo_storage", "home", 4) from exc


def _demo_all(home: Path, seed: int) -> dict:
    inputs = (
        "cfb_margin.yaml",
        "cfb_win.yaml",
        "form_study.yaml",
        "demand.yaml",
        "windows.json",
    )
    edition = digest(
        {
            **_digests(None),
            "configs": {name: text_digest(_CONFIGS / name) for name in inputs},
            "fixture": text_digest(_ROOT / "fixtures" / "cfb" / "generate.py"),
        }
    )
    key = f"{seed}-{edition[:16]}"
    local = home / "demo" / key
    if local.resolve() != home.resolve() / "demo" / key:
        raise ContractError("invalid_demo_path", "home", 4)
    local.mkdir(parents=True, exist_ok=True)
    imported = _football_snapshot(local)
    snapshot = read_snapshot(local, imported["snapshot_id"])
    corrected = correct_demo_outcome(local, snapshot, _CORRECTED_GAME)
    runs = {
        "football_margin": run_config(
            local, _CONFIGS / "cfb_margin.yaml", snapshot.snapshot_id
        ),
        "football_win": run_config(
            local, _CONFIGS / "cfb_win.yaml", snapshot.snapshot_id
        ),
        "football_study": study_config(
            local, _CONFIGS / "form_study.yaml", snapshot.snapshot_id
        ),
        "demand": demo_demand(local, seed),
    }
    forecasts = _model_forecasts(local, snapshot, runs["football_win"]["run_id"])
    replay, settlement = _outcome_history(local, snapshot, corrected, forecasts)
    paper = _paper(forecasts, settlement)
    ledger_path = _paper_artifact(local, paper)
    regulation = simulate_cfb(local, snapshot.snapshot_id, 32, seed, None)

    paths, digests = {}, {}
    for name, result in runs.items():
        run_id = result["run_id"]
        prediction_path = local / "runs" / run_id / "predictions.parquet"
        records = _prediction_records(pl.read_parquet(prediction_path).to_dicts())
        paths[f"{name}_predictions"] = prediction_path
        paths[f"{name}_exclusions"] = prediction_path.with_name("exclusions.parquet")
        digests[f"{name}_predictions"] = digest(records)
        if name in ("football_win", "demand"):
            bundle, bundle_id = _portable_bundle(local, run_id, records)
            prefix = "football" if name == "football_win" else "demand"
            paths[f"{prefix}_bundle"] = bundle
            digests[f"{prefix}_bundle"] = bundle_id
    paths["paper_ledger"] = ledger_path
    paths["regulation_draws"] = local / regulation["draws_artifact"]
    digests["paper_ledger"] = ledger_path.stem

    return {
        "seed": seed,
        "home": local.relative_to(home).as_posix(),
        "snapshot_ids": {
            "football": snapshot.snapshot_id,
            "corrected_football": corrected.snapshot_id,
            "demand": runs["demand"]["snapshot_id"],
        },
        "run_ids": {
            **{name: result["run_id"] for name, result in runs.items()},
            "regulation": regulation["simulation_id"],
        },
        "paths": {
            name: path.relative_to(home).as_posix() for name, path in paths.items()
        },
        "digests": digests,
        "scores": {
            **{
                name: {
                    field: result[field]
                    for field in ("metric", "primary", "paired", "counts")
                }
                for name, result in runs.items()
            },
            "regulation": regulation["scores"],
        },
        "forecast_keys": [row["forecast_id"] for row in forecasts],
        "forecasts": forecasts,
        "settlement": settlement,
        "replay": replay,
        "coverage": paper["coverage"],
        "exclusions": {
            "football_ingest": imported["exclusions"],
            "regulation": regulation["exclusions"],
            "missing_consensus": sum(
                row["consensus"]["reason"] is not None for row in paper["coverage"]
            ),
        },
        "paper": paper["reports"]["revised"],
        "paper_before": paper["reports"]["original"],
    }
