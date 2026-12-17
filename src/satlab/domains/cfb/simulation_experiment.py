"""Fit regulation simulators on sealed chronological folds."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import polars as pl

from satlab.core.artifacts import checksum, digest
from satlab.core.contracts import ContractError
from satlab.core.features import build_features
from satlab.core.metrics import evaluate
from satlab.core.runner import _digests
from satlab.core.splits import build_folds
from satlab.core.store import Snapshot, canonical_json, timestamp
from satlab.domains.cfb.decisions import _cohort
from satlab.domains.cfb.drives import (
    drive_exclusions,
    regulation_labels,
    training_drives,
)
from satlab.domains.cfb.features import FEATURE_SPECS
from satlab.domains.cfb.simulation import GameState, fit_simulator, summarize_draws

_REGULATION = "regulation"
_TASK = "regulation_margin"
_BASE = "empirical_fixed"
_VARIANTS = {
    _BASE: ("empirical", "fixed"),
    "empirical_conditional": ("empirical", "conditional"),
    "catboost_fixed": ("catboost", "fixed"),
}
_DRAW_SCHEMA = {
    "row_id": pl.String,
    "group_id": pl.String,
    "fold_id": pl.String,
    "model_id": pl.String,
    "seed": pl.UInt32,
    "draw": pl.UInt32,
    "home_score": pl.Int64,
    "away_score": pl.Int64,
    "possessions": pl.UInt16,
}


def run_simulation(
    home: Path,
    snapshot: Snapshot,
    *,
    draws: int,
    seed: int,
    minutes: int,
    windows: list[dict],
    score_as_of,
) -> dict:
    if type(draws) is not int or not 1 <= draws <= 50_000:
        raise ContractError("invalid_draw_count", "draws")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ContractError("invalid_seed", "seed")

    decisions, exclusions, _ = _cohort(snapshot, minutes, _TASK)
    labels, by_revision = _join_regulation(decisions, snapshot)
    assignments = build_folds(decisions, labels, windows, score_as_of)
    identity = {
        "version": 1,
        "period": _REGULATION,
        "snapshot_id": snapshot.snapshot_id,
        "decisions": digest(assignments),
        "draws": draws,
        "seed": seed,
        "minutes": minutes,
        "score_as_of": timestamp(score_as_of, "score_as_of"),
        "windows": [
            {
                "fold_id": window["fold_id"],
                "start": timestamp(window["start"], "start"),
                "end": timestamp(window["end"], "end"),
            }
            for window in windows
        ],
        "variants": _VARIANTS,
        **_digests(None),
    }
    simulation_id = digest(identity)
    home = Path(home)
    directory = home / "simulations" / simulation_id
    if directory.resolve() != home.resolve() / "simulations" / simulation_id:
        raise ContractError("invalid_simulation_path", simulation_id, 4)
    if directory.exists():
        return _read_simulation(directory, simulation_id)

    by_row = {row["row_id"]: row for row in decisions}
    features = build_features(
        decisions,
        snapshot,
        ["elo"],
        registry=FEATURE_SPECS,
        cache_home=home,
        domain="cfb",
    )
    ratings = {
        row["row_id"]: (row["values"]["elo_home"], row["values"]["elo_away"])
        for row in features["rows"]
    }
    split_reasons = Counter(row["reason"] for row in assignments["exclusions"])
    fold_reports, forecasts, sample_rows = [], [], []
    training = _fold_rows(assignments["train"])
    for fold_id, evaluation in _fold_rows(assignments["evaluation"]).items():
        training_rows = training[fold_id]
        cutoff = training_rows[0]["cutoff"]
        training_groups = {row["group_id"] for row in training_rows}
        drives = training_drives(snapshot, cutoff, game_ids=training_groups)
        kickoffs = {drive.game_id: drive.kickoff_at for drive in drives}
        split_reasons["missing_training_drives"] += len(
            training_groups - kickoffs.keys()
        )
        # A postponement can leave several already-issued decisions. For the
        # training drive features use the last pregame rating for each game.
        historical = {}
        for row in sorted(
            training_rows, key=lambda item: (item["decision_at"], item["row_id"])
        ):
            kickoff = kickoffs.get(row["group_id"])
            if kickoff is not None and row["decision_at"] < kickoff:
                historical[row["group_id"]] = ratings[row["row_id"]]
        split_reasons["missing_prior_checkpoint"] += len(
            kickoffs.keys() - historical.keys()
        )
        drives = [drive for drive in drives if drive.game_id in historical]
        if not drives:
            raise ContractError("empty_drive_training", fold_id, 3)
        fitted = {
            scorer: fit_simulator(
                drives, scoring=scorer, pace="fixed", seed=seed, ratings=historical
            )
            for scorer in ("empirical", "catboost")
        }
        fold_reports.append(
            {
                "fold_id": fold_id,
                "cutoff": cutoff,
                "train_group_ids": sorted(historical),
                "train_drive_ids": [
                    {
                        "group_id": drive.game_id,
                        "drive_id": drive.drive_id,
                        "known_at": drive.known_at,
                    }
                    for drive in drives
                ],
                "evaluation_group_ids": sorted({row["group_id"] for row in evaluation}),
            }
        )
        for row in evaluation:
            _forecast(
                row,
                by_row[row["row_id"]],
                by_revision,
                ratings,
                fitted,
                draws,
                seed,
                forecasts,
                sample_rows,
            )
    scores = _score(assignments["evaluation"], forecasts, sample_rows, by_revision)
    split_reasons["unresolved_regulation"] += sum(
        row["target"] is None for row in assignments["evaluation"]
    )
    result = {
        "simulation_id": simulation_id,
        "snapshot_id": snapshot.snapshot_id,
        "period": _REGULATION,
        "draws": draws,
        "seed": seed,
        "draws_artifact": f"simulations/{simulation_id}/draws.parquet",
        "folds": fold_reports,
        "forecasts": forecasts,
        "scores": scores,
        "exclusions": {
            "ingest_and_cohort": dict(exclusions),
            "drive_ingest": drive_exclusions(snapshot),
            "folds": {
                reason: count for reason, count in split_reasons.items() if count
            },
        },
        "counts": {"forecasts": len(forecasts), "draw_rows": len(sample_rows)},
        "provenance": snapshot.manifest["provenance"],
    }
    return _publish(directory, identity, result, sample_rows)


def _fold_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["fold_id"]].append(row)
    return grouped


def _join_regulation(decisions, snapshot):
    outcomes = defaultdict(list)
    for row in regulation_labels(snapshot):
        if row["period"] != _REGULATION:
            raise ContractError("incompatible_score_period", row["period"])
        outcomes[row["group_id"]].append(row)
    labels, by_revision = [], {}
    for row in decisions:
        row_id = row["row_id"]
        for outcome in outcomes[row["group_id"]]:
            if (row["home_id"], row["away_id"]) != (
                outcome["home_id"],
                outcome["away_id"],
            ):
                continue
            home, away = outcome["home_score"], outcome["away_score"]
            revision = outcome["revision"]
            labels.append(
                {
                    "row_id": row_id,
                    "revision": revision,
                    "target": float(home - away),
                    "label_available_at": outcome["label_available_at"],
                    "provenance": outcome["provenance"],
                }
            )
            by_revision[row_id, revision] = (home, away)
    return labels, by_revision


def _forecast(
    row, decision, actuals, ratings, fitted, draws, seed, forecasts, sample_rows
):
    row_id, fold_id = row["row_id"], row["fold_id"]
    actual = actuals.get((row_id, row["label_revision"]))
    home_rating, away_rating = ratings[row_id]
    state = GameState(
        home_id=decision["home_id"],
        away_id=decision["away_id"],
        home_rating=home_rating,
        away_rating=away_rating,
    )
    draw_seed = int(digest([seed, fold_id, row_id])[:8], 16)
    for model_id, (scoring, pace) in _VARIANTS.items():
        sampled = fitted[scoring].sample(state, draws=draws, seed=draw_seed, pace=pace)
        samples = sampled["samples"]
        summary = summarize_draws(samples, actual=actual, period=_REGULATION)
        common = {
            "row_id": row_id,
            "group_id": row["group_id"],
            "fold_id": fold_id,
            "model_id": model_id,
            "seed": draw_seed,
        }
        forecasts.append(
            {
                **common,
                "label_revision": row["label_revision"],
                "label_provenance": row["label_provenance"],
                "actual": {"home_score": actual[0], "away_score": actual[1]}
                if actual
                else None,
                "status": row["status"],
                "mean_possessions": mean(sample["possessions"] for sample in samples),
                "fallbacks": sampled["fallbacks"],
                **{
                    key: value
                    for key, value in summary.items()
                    if key not in ("margins", "totals")
                },
            }
        )
        sample_rows.extend(
            {
                **common,
                "draw": index,
                **{
                    name: sample[name]
                    for name in ("home_score", "away_score", "possessions")
                },
            }
            for index, sample in enumerate(samples)
        )


def _score(rows, forecasts, samples, actuals):
    draws = defaultdict(lambda: {"margin": [], "total": []})
    for sample in samples:
        home, away = sample["home_score"], sample["away_score"]
        cell = draws[sample["model_id"], sample["row_id"]]
        cell["margin"].append(home - away)
        cell["total"].append(home + away)
    summary = {}
    for field in ("margin", "total"):
        labels = []
        for row in rows:
            score = actuals.get((row["row_id"], row["label_revision"]))
            label = (
                row["target"] if field == "margin" else sum(score) if score else None
            )
            labels.append({**row, "target": label})
        predictions = {
            model: [
                {
                    "row_id": row["row_id"],
                    "prediction": draws[model, row["row_id"]][field],
                }
                for row in rows
            ]
            for model in _VARIANTS
        }
        summary[field] = _score_group(labels, predictions)
        provenance = defaultdict(list)
        for row in labels:
            provenance[row["label_provenance"] or "unresolved"].append(row)
        if len(provenance) > 1:
            by_provenance = {}
            for name, cohort in sorted(provenance.items()):
                ids = {row["row_id"] for row in cohort}
                selected = {
                    model: [item for item in items if item["row_id"] in ids]
                    for model, items in predictions.items()
                }
                by_provenance[name] = _score_group(cohort, selected)
            summary[field]["by_label_provenance"] = by_provenance
    possessions = defaultdict(lambda: defaultdict(list))
    for forecast in forecasts:
        possessions[forecast["model_id"]][forecast["group_id"]].append(
            forecast["mean_possessions"]
        )
    mean_possessions = {
        model: mean(map(mean, groups.values())) for model, groups in possessions.items()
    }
    return {
        **summary,
        "mean_possessions": mean_possessions,
        "conditional_minus_fixed_possessions": mean_possessions["empirical_conditional"]
        - mean_possessions[_BASE],
    }


def _score_group(labels, predictions):
    primary = {}
    comparisons = {}
    for family, challenger in (
        ("pace", "empirical_conditional"),
        ("scoring", "catboost_fixed"),
    ):
        report = evaluate(
            labels,
            predictions[_BASE],
            metric="crps",
            challenger=predictions[challenger],
        )
        primary[_BASE] = report["baseline"]["loss"]
        primary[challenger] = report["challenger"]["loss"]
        comparisons[family] = {
            "baseline": _BASE,
            "challenger": challenger,
            **report["paired"],
        }
    return {"metric": "crps", "primary": primary, "comparisons": comparisons}


def _read_simulation(directory, simulation_id):
    try:
        manifest_path, samples = (
            directory / "manifest.json",
            directory / "draws.parquet",
        )
        if manifest_path.is_symlink() or samples.is_symlink():
            raise ValueError("unexpected artifact link")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            digest(manifest["identity"]) != simulation_id
            or manifest["result"]["simulation_id"] != simulation_id
            or digest(manifest["result"]) != manifest["result_sha256"]
            or checksum(samples) != manifest["draw_sha256"]
        ):
            raise ValueError("simulation integrity")
        return manifest["result"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ContractError("invalid_simulation", simulation_id, 4) from exc


def _publish(directory, identity, result, sample_rows):
    simulation_id = result["simulation_id"]
    try:
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            prefix="satlab-sim-", dir=directory.parent
        ) as temporary:
            stage = Path(temporary)
            artifact = stage / "draws.parquet"
            pl.DataFrame(sample_rows, schema=_DRAW_SCHEMA, strict=True).write_parquet(
                artifact
            )
            manifest = {
                "identity": identity,
                "result": result,
                "result_sha256": digest(result),
                "draw_sha256": checksum(artifact),
            }
            (stage / "manifest.json").write_text(
                canonical_json(manifest), encoding="utf-8"
            )
            verified = _read_simulation(stage, simulation_id)
            try:
                stage.rename(directory)
            except OSError:
                if (
                    directory.exists()
                    and _read_simulation(directory, simulation_id) == verified
                ):
                    return verified
                raise
            return verified
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise ContractError("simulation_write_failed", simulation_id, 4) from exc
