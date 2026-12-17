"""Pinned football models and point-in-time context for the live reducer."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite, log
from pathlib import Path
from zipfile import BadZipFile

import polars as pl
from scipy.special import ndtr

from satlab.core import zoo
from satlab.core.contracts import ContractError
from satlab.core.store import canonical_json, timestamp
from satlab.domains.cfb import in_game, scoring, strength
from satlab.domains.cfb.live_state import LiveState
from satlab.models import portable


def _digest(value):
    return zoo.checksum(canonical_json(value).encode())


@dataclass(frozen=True)
class ModelPin:
    id: str
    digest: str
    horizon: str
    fit_available_at: datetime
    feature_schema: tuple[str, ...]
    calibration: tuple[str, float | None]
    train_seasons: tuple[int, ...]
    state: bytes


@dataclass(frozen=True)
class ForecastContext:
    game_id: str
    home_id: str
    away_id: str
    season: int
    kickoff: datetime
    cutoff: datetime
    features: tuple[tuple[str, float], ...]
    provenance: str = "reconstructed"
    history_at: datetime | None = None

    @property
    def digest(self):
        return _digest(vars(self))


@dataclass(frozen=True)
class Forecast:
    home_probability: float | None
    reason: str | None
    horizon: str
    model_id: str
    model_digest: str
    model_fit_available_at: datetime
    feature_schema: tuple[str, ...]
    calibration: tuple[str, float | None]
    train_seasons: tuple[int, ...]
    context_digest: str
    feature_hash: str | None
    decision_at: datetime | None
    decision_seq: int | None
    state_seq: int | None
    parent_seqs: tuple[int, ...]
    snap_id: str | None
    provenance: str


def _calibration(state, horizon):
    if horizon == "pregame":
        return "normal_cdf", scoring._sigma(state)
    return "logistic", None


def _model_pin(run, state, availability):
    horizon = "presnap" if state["algorithm"] == "pre_snap_logistic" else "pregame"
    features = tuple(state["columns"])
    if horizon == "presnap":
        weights = state["weights"]
        if (
            features != tuple(in_game.FEATURES)
            or len(weights) != len(features)
            or not all(isfinite(value) for value in [*weights, state["intercept"]])
        ):
            raise ValueError("invalid in-game state")
    elif run.get("task") != "margin":
        raise ValueError("model is not a football margin estimator")
    years = tuple(run["train_seasons"])
    if not years or any(type(year) is not int or year < 1900 for year in years):
        raise ValueError("invalid training seasons")
    if run.get("season") is not None and max(years) >= run["season"]:
        raise ValueError("model training overlaps evaluation season")
    body = canonical_json(state).encode()
    return ModelPin(
        run["id"],
        zoo.checksum(body),
        horizon,
        timestamp(availability, "fit_available_at"),
        features,
        _calibration(state, horizon),
        years,
        body,
    )


def pin_model(directory: Path, run_id: str, *, fit_available_at=None) -> ModelPin:
    """Pin stored coefficients and availability for one exact zoo run."""
    try:
        run = next(
            item for item in zoo.read_catalog(directory)["runs"] if item["id"] == run_id
        )
        state = zoo.load(directory, run_id)
        available = run.get("fit_available_at") or fit_available_at
        if available is None:
            raise ContractError("fit_availability_unknown", run_id)
        pin = _model_pin(run, state, available)
        if pin.digest != run["sha256"]:
            raise ValueError("model digest mismatch")
    except ContractError:
        raise
    except (BadZipFile, OSError, StopIteration, KeyError, TypeError, ValueError) as exc:
        raise ContractError("invalid_live_model", run_id, 4) from exc
    return pin


def load_live_models(
    base: Path, output: Path | None, *, at=None
) -> tuple[ModelPin, ...]:
    """Select the latest earlier fit for each compatible estimator family."""
    archive = (Path(base) / "batch1" if output is None else Path(output)) / "zoo"
    at = datetime.now(UTC) if at is None else timestamp(at, "model_lookup_at")
    pins = []
    for directory in (archive, archive / "in_game"):
        if not (directory / "catalog.js").is_file():
            continue
        eligible = {}
        for run in zoo.read_catalog(directory)["runs"]:
            if run.get("task") != "margin" and run["algorithm"] != "pre_snap_logistic":
                continue
            published = run.get("fit_available_at")
            if published is not None and timestamp(published, "fit_available_at") > at:
                continue
            family = (run.get("model", run["algorithm"]), run.get("pool"))
            previous = eligible.get(family)
            if previous is None or run["season"] > previous["season"]:
                eligible[family] = run
        pins.extend(
            pin_model(directory, run["id"], fit_available_at=at)
            for run in eligible.values()
        )
    return tuple(pins)


def rebuild_context(
    tables: Path,
    games: pl.DataFrame,
    *,
    season: int,
    game_id: int,
    home_id: int,
    away_id: int,
    kickoff,
    neutral: bool,
) -> ForecastContext:
    """Rebuild historical rating inputs at kickoff minus 90 minutes."""
    kickoff = timestamp(kickoff, "kickoff")
    cutoff = kickoff - timedelta(minutes=90)
    if type(neutral) is not bool or home_id == away_id:
        raise ContractError("invalid_live_context", str(game_id))
    expected = {
        "season": season,
        "game_id": game_id,
        "home_id": home_id,
        "away_id": away_id,
        "scheduled_utc": kickoff,
        "neutral": neutral,
    }
    existing = games.filter(pl.col("game_id") == game_id).to_dicts()
    if len(existing) > 1 or (
        existing and any(existing[0][key] != value for key, value in expected.items())
    ):
        raise ContractError("live_context_identity_mismatch", str(game_id))
    target = expected | {
        "decision_at": cutoff,
        "available_at": None,
        "home_score": None,
        "away_score": None,
    }
    outcomes = pl.col("available_at") < cutoff
    prefix = games.filter(
        (pl.col("game_id") != game_id) & (pl.col("decision_at") <= cutoff)
    ).with_columns(
        pl.when(outcomes).then(pl.col(key)).otherwise(None).alias(key)
        for key in ("available_at", "home_score", "away_score")
    )
    replay = prefix.vstack(pl.from_dicts([target], schema=games.schema))
    result = (
        strength.build(tables, replay)
        .filter(pl.col("game_id") == game_id)
        .row(0, named=True)
    )
    result.pop("game_id")
    history_at = result.pop("history_at")
    return ForecastContext(
        str(game_id),
        str(home_id),
        str(away_id),
        season,
        kickoff,
        cutoff,
        tuple(sorted(result.items())),
        history_at=history_at,
    )


def _presnap_features(state: LiveState, context: ForecastContext, features):
    if (
        state.offense_home is None
        or state.snap_id is None
        or state.period not in (1, 2, 3, 4)
        or type(state.seconds_remaining) is not int
    ):
        return None
    quarter_clock = state.seconds_remaining - (4 - state.period) * 900
    offense = 1 if state.offense_home else 2
    defense = 2 if state.offense_home else 1
    # Reuse the historical eligibility checks and transform. The frame carries
    # only before-snap inputs and synthetic numeric join keys for this one row.
    keys = {"season": context.season, "game_id": 0}
    play = {
        **keys,
        "game_play_number": 1,
        "period": state.period,
        "clock_minutes": quarter_clock // 60,
        "clock_seconds": quarter_clock % 60,
        "pos_team_id": offense,
        "def_pos_team_id": defense,
        "start_down": state.down,
        "start_distance": state.distance,
        "start_yards_to_endzone": state.yards_to_goal,
        "start_home_score": state.home_score,
        "start_away_score": state.away_score,
        "orig_play_type": "Scrimmage",
    }
    integers = (
        "start_down",
        "start_distance",
        "start_yards_to_endzone",
        "start_home_score",
        "start_away_score",
    )
    if any(type(play[key]) is not int for key in integers):
        return None
    game = {
        **keys,
        "home_id": 1,
        "away_id": 2,
        "elo_margin": features["elo_margin"],
        "home_field": features["home_field"],
    }
    rows = in_game._states(pl.DataFrame([play]), pl.DataFrame([game]))
    return None if rows.is_empty() else rows.select(in_game.FEATURES)


def forecast_live(
    state: LiveState,
    model: ModelPin,
    context: ForecastContext,
    *,
    decision_at=None,
    decision_seq: int | None = None,
) -> Forecast:
    """Score one pinned model for a reducer state and explicit football context."""
    decision_at = (
        state.known_at if decision_at is None else timestamp(decision_at, "decision_at")
    )
    provenance = context.provenance
    if (
        model.horizon == "pregame"
        and decision_at is not None
        and decision_at > context.cutoff
        and provenance == "observed"
    ):
        provenance = "reconstructed"
    parent_seq = max(state.parent_seqs, default=state.seq)
    if decision_seq is None:
        decision_seq = parent_seq
    result = {
        "horizon": model.horizon,
        "model_id": model.id,
        "model_digest": model.digest,
        "model_fit_available_at": model.fit_available_at,
        "feature_schema": model.feature_schema,
        "calibration": model.calibration,
        "train_seasons": model.train_seasons,
        "context_digest": context.digest,
        "decision_at": decision_at,
        "decision_seq": decision_seq,
        "state_seq": state.seq,
        "parent_seqs": state.parent_seqs,
        "snap_id": state.snap_id if model.horizon == "presnap" else None,
        "provenance": provenance,
    }
    if (state.game_id, state.home_id, state.away_id, state.season, state.kickoff) != (
        context.game_id,
        context.home_id,
        context.away_id,
        context.season,
        context.kickoff,
    ):
        return Forecast(None, "context_identity_mismatch", feature_hash=None, **result)
    if (
        decision_at is None
        or decision_at < context.cutoff
        or (state.known_at is not None and decision_at < state.known_at)
        or (parent_seq is not None and decision_seq < parent_seq)
        or (context.history_at is not None and context.history_at >= context.cutoff)
    ):
        return Forecast(None, "context_not_ready", feature_hash=None, **result)
    if (
        model.fit_available_at > decision_at
        or max(model.train_seasons) >= context.season
    ):
        return Forecast(None, "model_fit_not_available", feature_hash=None, **result)
    if not state.forecast_eligible:
        return Forecast(None, "unsupported_game", feature_hash=None, **result)
    if model.horizon == "presnap" and state.reason is not None:
        return Forecast(None, state.reason, feature_hash=None, **result)
    try:
        if zoo.checksum(model.state) != model.digest:
            raise ValueError("model digest mismatch")
        weights = json.loads(model.state)
        if tuple(weights["columns"]) != model.feature_schema or (
            _calibration(weights, model.horizon) != model.calibration
        ):
            raise ValueError("incompatible model pin")
        features = dict(context.features)
        if model.horizon == "presnap":
            frame = _presnap_features(state, context, features)
            if frame is None:
                return Forecast(
                    None, "ineligible_presnap_state", feature_hash=None, **result
                )
            probability = in_game._predict(weights, frame.to_numpy())[0]
        else:
            frame = pl.DataFrame(
                [{field: features[field] for field in model.feature_schema}]
            )
            margin = portable.predict(weights, frame)[0]
            probability = ndtr(margin / scoring._sigma(weights))
        if not isfinite(probability):
            raise ValueError("invalid probability")
    except (KeyError, TypeError, ValueError, pl.exceptions.PolarsError):
        return Forecast(
            None, "invalid_live_model_or_features", feature_hash=None, **result
        )
    return Forecast(
        float(probability),
        None,
        feature_hash=_digest(frame.to_dicts()),
        **result,
    )


def demo_models() -> tuple[ModelPin, ...]:
    available = datetime(2025, 1, 1, tzinfo=UTC)
    run = {"task": "margin", "season": 2025, "train_seasons": [2024]}
    pregame = _model_pin(
        run | {"id": "demo/pregame/2025"},
        {
            "algorithm": "mean",
            "columns": ["elo_margin"],
            "constant": 3.0,
            "sigma": 10.0,
        },
        available,
    )
    state = {
        "algorithm": "pre_snap_logistic",
        "columns": in_game.FEATURES,
        "weights": [0.0, 1.2, *([0.0] * 9)],
        "intercept": log(3),
    }
    primary = _model_pin(run | {"id": "demo/in_game/2025"}, state, available)
    alternate = _model_pin(
        run | {"id": "demo/in_game_alternate/2025"},
        state | {"intercept": log(2)},
        available,
    )
    return pregame, primary, alternate


def demo_context(state: LiveState) -> ForecastContext:
    kickoff = timestamp(state.kickoff, "kickoff")
    return ForecastContext(
        state.game_id,
        state.home_id,
        state.away_id,
        state.season,
        kickoff,
        kickoff - timedelta(minutes=90),
        (("elo_margin", 0.0), ("home_field", 1.0)),
        "synthetic",
    )
