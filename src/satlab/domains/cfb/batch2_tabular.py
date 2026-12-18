"""Weighted pre-snap tree, possession survival and Bayesian update experiments."""

import argparse
from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import gamma, gammainc, ndtr
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from satlab.core.store import canonical_json
from satlab.domains.cfb import in_game, research
from satlab.models import portable

KEY = ["season", "game_id"]
ROW_KEY = [*KEY, "game_play_number"]
SEASONS = (2010, 2016, 2020, 2022, 2025)
SEED = 42
TREE_COLUMNS = [
    *in_game.FEATURES,
    "elo_margin",
    "start_home_score",
    "start_away_score",
    "remaining_seconds",
    "observed_count",
    "observed_plays_home",
    "observed_plays_away",
    "observed_yards_home",
    "observed_yards_away",
    "observed_drive_count",
]
SURVIVAL_COLUMNS = [
    "remaining_seconds",
    "start_down",
    "start_distance",
    "start_yards_to_endzone",
    "possession",
    "lead_linear",
]
SCORE_COLUMNS = [
    "elo_margin",
    "home_field",
    "remaining_seconds",
    "possession",
    "start_home_score",
    "start_away_score",
    "start_down",
    "start_yards_to_endzone",
    "_seen_starts",
    "_completed_home",
    "_completed_away",
    "_drive_age",
]


def observed_exposure(frame):
    """Reconstruct opportunity counts using only the prefix through this snap."""
    p = pl.col
    frame = frame.sort(ROW_KEY).with_columns(
        _half=(p("period") - 1) // 2,
        _half_left=(p("remaining_seconds") - 1) % 1800 + 1,
    )
    prev_drive = p("drive_id").shift(1).over(KEY)
    prev_half = p("_half").shift(1).over(KEY)
    prev_owner = p("possession").shift(1).over(KEY)
    new = (
        prev_half.is_null()
        | (prev_half != p("_half"))
        | (p("drive_id") != prev_drive).fill_null(False)
        | (p("possession") != prev_owner).fill_null(False)
    )
    frame = frame.with_columns(_new_start=new.cast(pl.Int32))
    frame = frame.with_columns(
        _seen_starts=p("_new_start").cum_sum().over(KEY),
        _home_starts=(p("_new_start") * (p("possession") > 0)).cum_sum().over(KEY),
        _away_starts=(p("_new_start") * (p("possession") < 0)).cum_sum().over(KEY),
        _drive_start=pl.when(p("_new_start") == 1)
        .then(p("remaining_seconds"))
        .otherwise(None)
        .forward_fill()
        .over(KEY),
    )
    return frame.with_columns(
        _completed_home=p("_home_starts") - (p("possession") > 0),
        _completed_away=p("_away_starts") - (p("possession") < 0),
        _drive_age=(p("_drive_start") - p("remaining_seconds")).clip(0, 1800),
    )


def survival_labels(frame):
    """Next possession starts are events; final segments of each half are censored."""
    p = pl.col
    starts = frame.filter(p("_new_start") == 1).select(
        *KEY, "_half", "_seen_starts", "remaining_seconds"
    )
    starts = starts.with_columns(
        _next_start=p("remaining_seconds").shift(-1).over([*KEY, "_half"])
    ).drop("remaining_seconds", "_half")
    return (
        frame.join(
            starts, on=[*KEY, "_seen_starts"], validate="m:1", maintain_order="left"
        )
        .with_columns(
            _event=p("_next_start").is_not_null().cast(pl.Int8),
            _duration=pl.when(p("_next_start").is_not_null())
            .then(p("remaining_seconds") - p("_next_start"))
            .otherwise(p("_half_left"))
            .clip(1, 1800),
        )
        .drop("_next_start")
    )


def _features(frame, columns):
    return frame.select(columns).to_numpy().astype(float)


def _weights(frame):
    return frame.select(1.0 / pl.len().over(KEY)).to_series().to_numpy()


def fit_catboost(train):
    parameters = {
        "iterations": 180,
        "depth": 6,
        "learning_rate": 0.09,
        "random_seed": SEED,
        "loss_function": "Logloss",
    }
    model = CatBoostClassifier(
        **parameters, thread_count=4, allow_writing_files=False, verbose=False
    )
    model.fit(
        _features(train, TREE_COLUMNS),
        train["target"].to_numpy(),
        sample_weight=_weights(train) * train.height / train.n_unique(KEY),
    )
    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.cbm"
        model.save_model(str(path))
        return {
            "algorithm": "catboost",
            "columns": TREE_COLUMNS,
            "classes": 2,
            "parameters": parameters | {"weighting": "equal games", "threads": 4},
            "cbm": b64encode(path.read_bytes()).decode("ascii"),
        }


def _survival_design(frame):
    raw = _features(frame, SURVIVAL_COLUMNS)
    raw[:, 0] /= 3600
    raw[:, 1] /= 4
    raw[:, 2] = np.clip(raw[:, 2], 0, 40) / 10
    raw[:, 3] /= 100
    raw[:, 5] *= raw[:, 4]  # offense-relative lead
    return np.column_stack((np.ones(len(raw)), raw))


def fit_survival(train):
    """Fit a conditional Weibull by maximum likelihood with right censorship."""
    design = _survival_design(train)
    logarithm = np.log(train["_duration"].to_numpy())
    event = train["_event"].to_numpy()
    weight = _weights(train)
    weight = weight / weight.sum()

    def objective(theta):
        beta, shape = theta[:-1], np.exp(theta[-1])
        log_ratio = logarithm - design @ beta
        hazard = np.exp(np.clip(shape * log_ratio, -35, 35))
        terms = hazard - event * (theta[-1] + shape * log_ratio - logarithm)
        d_beta = design.T @ (weight * shape * (event - hazard))
        d_shape = np.dot(weight, shape * log_ratio * (hazard - event) - event)
        return np.dot(weight, terms), np.r_[d_beta, d_shape]

    initial = np.r_[np.log(100.0), np.zeros(design.shape[1] - 1), 0.0]
    with threadpool_limits(limits=4):
        result = minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, 9)] + [(-3, 3)] * (design.shape[1] - 1) + [(-1.5, 1.5)],
            options={"maxiter": 120, "ftol": 1e-8},
        )
    if not result.success:
        raise ValueError(f"survival fit failed: {result.message}")
    return {
        "algorithm": "weibull_aft",
        "columns": SURVIVAL_COLUMNS,
        "coefficients": result.x[:-1].tolist(),
        "shape": float(np.exp(result.x[-1])),
        "negative_log_likelihood": float(result.fun),
    }


def opportunity_forecast(state, frame):
    """Expected new starts before expiration, then renewal approximation thereafter."""
    scale = np.exp(
        np.clip(_survival_design(frame) @ state["survival"]["coefficients"], -2, 10)
    )
    shape = state["survival"]["shape"]
    half = frame["_half_left"].to_numpy()
    z = (half / scale) ** shape
    event_probability = -np.expm1(-z)
    # Integral of survival over the remaining half: E[min(T,H)].
    expected_wait = scale * gamma(1 + 1 / shape) * gammainc(1 / shape, z)
    time_after_event = np.clip(half - expected_wait, 0, half)
    pace_per_second = state["starts_per_game"] / 3600
    later_half = (frame["remaining_seconds"].to_numpy() > 1800) * 1800
    count = event_probability + (time_after_event + later_half) * pace_per_second
    return count, event_probability


def fit_score_prior(train):
    """Empirical pregame score prior, frozen across held-out game observations."""
    games = train.group_by(KEY, maintain_order=True).agg(
        pl.col("elo_margin", "home_field").first(),
        (pl.col("start_home_score") + pl.col("remaining_home_points"))
        .first()
        .alias("home"),
        (pl.col("start_away_score") + pl.col("remaining_away_points"))
        .first()
        .alias("away"),
        pl.col("_seen_starts").max().alias("starts"),
    )
    design = _features(games, ["elo_margin", "home_field"])
    regression = Ridge(alpha=100.0).fit(design, _features(games, ["home", "away"]))
    starts = float(games["starts"].mean())
    # Empirical-Bayes prior concentration: match game-to-game variance after
    # subtracting Poisson sampling variance. Bound for stability in small eras.
    predicted = np.clip(regression.predict(design), 5, 65)
    residual = _features(games, ["home", "away"]) - predicted
    overdispersion = np.maximum(np.mean(residual**2 - predicted, axis=0), 1)
    efficiency_exposure = np.clip(
        starts / 2 * np.mean(predicted, axis=0) / overdispersion, 2, 30
    )
    pace_variance = float(games["starts"].var())
    pace_exposure = float(np.clip(starts / max(pace_variance - starts, 1), 0.15, 2.0))
    return {
        "starts_per_game": starts,
        "prior_coef": regression.coef_.tolist(),
        "prior_intercept": regression.intercept_.tolist(),
        "efficiency_exposure": efficiency_exposure.tolist(),
        "pace_exposure": pace_exposure,
    }


def posterior_rates(state, frame):
    """Gamma-Poisson posterior rates from elapsed game time and prior opportunities."""
    score = np.clip(
        _features(frame, ["elo_margin", "home_field"])
        @ np.asarray(state["prior_coef"]).T
        + state["prior_intercept"],
        5,
        65,
    )
    prior_efficiency = score / (state["starts_per_game"] / 2)
    elapsed = (3600 - frame["remaining_seconds"].to_numpy()) / 3600
    # A possession already underway is a start. The opening start supplies no
    # timing evidence, so only subsequent starts update the pace rate.
    observed = np.maximum(frame["_seen_starts"].to_numpy() - 1, 0)
    pace_strength = state["pace_exposure"]
    updated_pace = (state["starts_per_game"] * pace_strength + observed) / (
        pace_strength + elapsed
    )
    exposure = _features(frame, ["_completed_home", "_completed_away"])
    current = (frame["possession"].to_numpy() > 0).astype(int)
    partial = np.clip(
        frame["_drive_age"].to_numpy() * state["starts_per_game"] / 3600, 0, 1
    )
    exposure += np.column_stack((current * partial, (1 - current) * partial))
    points = _features(frame, ["start_home_score", "start_away_score"])
    efficiency_strength = np.asarray(state["efficiency_exposure"])
    updated_efficiency = (prior_efficiency * efficiency_strength + points) / (
        efficiency_strength + exposure
    )
    return prior_efficiency, updated_efficiency, updated_pace


def score_forecast(state, frame):
    prior, updated, pace = posterior_rates(state, frame)
    remaining = frame["remaining_seconds"].to_numpy()
    possession = frame["possession"].to_numpy()
    half = frame["_half_left"].to_numpy()
    if state["algorithm"] == "possession_survival":
        new_starts, event_probability = opportunity_forecast(state, frame)
    else:
        rate = (
            pace
            if state["algorithm"] == "bayesian_online"
            else state["starts_per_game"]
        )
        new_starts = remaining * rate / 3600
        event_probability = -np.expm1(-half * rate / 3600)
    efficiency = updated if state["algorithm"] == "bayesian_online" else prior
    # The current possession may end by expiration. Future starts alternate on
    # average, with the next start more likely to go to the current defense.
    current = -np.expm1(-half / 45)
    signed_next = np.minimum(new_starts, event_probability) * possession * 0.5
    opportunities = np.column_stack(
        (
            new_starts / 2 - signed_next / 2 + current * (possession > 0),
            new_starts / 2 + signed_next / 2 + current * (possession < 0),
        )
    )
    points = opportunities * efficiency
    return points, new_starts, event_probability


def score_prediction(state, frame):
    points, new_starts, event_probability = score_forecast(state, frame)
    margin = frame["start_home_score"].to_numpy() - frame["start_away_score"].to_numpy()
    expected_margin = margin + points[:, 0] - points[:, 1]
    deviation = np.sqrt(
        np.maximum(state["variance_per_opportunity"] * (new_starts + 0.5), 1.0)
    )
    probability = ndtr(expected_margin / deviation)
    return probability, points, new_starts, event_probability


def fit_score_model(prior, algorithm, train, survival=None):
    state = prior | {
        "algorithm": algorithm,
        "columns": SCORE_COLUMNS,
        "parameters": {
            "efficiency_prior": "elo-conditioned Gamma-Poisson",
            "score_distribution": "normal margin approximation",
            "pace_prior": "Gamma-Poisson",
            "current_possession_expiry_seconds": 45,
        },
    }
    if survival is not None:
        state["survival"] = survival
        state["columns"] = sorted(set(SCORE_COLUMNS + SURVIVAL_COLUMNS))
    points, starts, _ = score_forecast(state, train)
    actual = _features(train, ["remaining_home_points", "remaining_away_points"])
    error = (actual[:, 0] - actual[:, 1]) - (points[:, 0] - points[:, 1])
    weights = _weights(train)
    state["variance_per_opportunity"] = float(
        np.dot(weights, error**2) / np.dot(weights, starts + 0.5)
    )
    return state


def predict(state, frame):
    """Reproduce stored forecasts on the presnap cohort using saved coefficients."""
    if state["algorithm"] == "catboost":
        return {"probability": portable.predict(state, frame)}
    if "_seen_starts" not in frame.columns:
        frame = observed_exposure(frame)
    probability, points, starts, event = score_prediction(state, frame)
    return {
        "probability": probability,
        "prediction_home_points": points[:, 0],
        "prediction_away_points": points[:, 1],
        "prediction_drives": starts,
        "probability_next_drive": event,
    }


def metrics(frame, forecast):
    weights = _weights(frame)
    probability = forecast["probability"]
    actual = frame["target"].to_numpy()
    result = in_game._measure(actual, probability, weights)
    result["accuracy"] = float(
        np.average((probability >= 0.5) == actual, weights=weights)
    )
    if "prediction_home_points" in forecast:
        home = (
            frame["remaining_home_points"].to_numpy()
            - forecast["prediction_home_points"]
        )
        away = (
            frame["remaining_away_points"].to_numpy()
            - forecast["prediction_away_points"]
        )
        for key, error in {
            "remaining_total_mae": home + away,
            "remaining_margin_mae": home - away,
            "remaining_home_mae": home,
            "remaining_away_mae": away,
            "remaining_drives_mae": frame["drives_left"].to_numpy()
            - forecast["prediction_drives"],
        }.items():
            result[key] = float(np.average(np.abs(error), weights=weights))
        event_error = (
            frame["_event"].to_numpy() - forecast["probability_next_drive"]
        ) ** 2
        result["next_drive_brier"] = float(np.average(event_error, weights=weights))
    return result


def run(path, output, tables):
    frame = survival_labels(observed_exposure(pl.read_parquet(path)))
    membership = pl.read_parquet(tables / "football/folds.parquet")
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictions").mkdir(exist_ok=True)
    runs, states = [], {}
    for season in SEASONS:
        fold = membership.filter(pl.col("evaluation_season") == season)
        eligible = fold.filter(
            (pl.col("role") == "train")
            & pl.col("season").is_in(research.TRAIN)
            & (pl.col("season") < season)
        )
        train = frame.join(eligible, on=KEY, how="semi")
        test = frame.join(
            fold.filter((pl.col("role") != "train") & (pl.col("season") == season)),
            on=KEY,
            how="semi",
        )
        if (
            train.is_empty()
            or test.is_empty()
            or set(train["game_id"]) & set(test["game_id"])
        ):
            raise ValueError(f"invalid fold: {season}")
        prior = fit_score_prior(train)
        for name in (
            "catboost",
            "fixed_pace",
            "possession_survival",
            "bayesian_online",
        ):
            start = perf_counter()
            if name == "catboost":
                state = fit_catboost(train)
            else:
                survival = (
                    fit_survival(train) if name == "possession_survival" else None
                )
                state = fit_score_model(prior, name, train, survival)
            forecast = predict(state, test)
            run_id = f"batch2_{name}_{season}"
            relative = f"predictions/{run_id}.parquet"
            test.select(
                *ROW_KEY,
                "target",
                "remaining_home_points",
                "remaining_away_points",
                "drives_left",
            ).with_columns(
                **{key: pl.Series(value) for key, value in forecast.items()}
            ).write_parquet(output / relative)
            score = metrics(test, forecast)
            record = {
                "id": run_id,
                "task": "in_game",
                "model": name,
                "algorithm": state["algorithm"],
                "pool": "full",
                "season": season,
                "stress": season == research.STRESS,
                "train_seasons": sorted(train["season"].unique().to_list()),
                "train_games": train.n_unique(KEY),
                "train_rows": train.height,
                "eval_games": test.n_unique(KEY),
                "eval_rows": test.height,
                "coverage": 1.0,
                "metrics": score,
                "predictions": relative,
                "seed": SEED,
                "features": state["columns"],
                "parameters": state["parameters"],
                "seconds": round(perf_counter() - start, 3),
            }
            runs.append(record)
            states[run_id] = state
            print(run_id, score, record["seconds"], flush=True)
        # Persist after each era so earlier completed fits remain available.
        (output / "catalog.json").write_text(
            canonical_json({"runs": runs}), encoding="utf8"
        )
        (output / "states.json").write_text(canonical_json(states), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path(".local/batch2/presnap.parquet")
    )
    parser.add_argument("--output", type=Path, default=Path(".local/batch2/tabular"))
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.input, args.output, research.verified_tables(Path(".local")))


if __name__ == "__main__":
    main()
