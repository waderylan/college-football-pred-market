"""Systematic pricing bias: sportsbook spreads and Polymarket pregame prices.

Part A asks whether the favorite's cover rate depends on spread size, home field,
fan base, conference, line movement or the postseason. A constant training cover
rate is the control. Part B compares Polymarket's last pregame mark with the
archived spread converted to a win probability on the same 2026 games.
"""

from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from satlab.core import zoo_stats
from satlab.domains.cfb import research

KEY = ["season", "game_id"]
POWER = {"SEC", "Big Ten", "Big 12", "ACC", "Pac-12"}
FEATURES = [
    "abs_line",
    "big_favorite",
    "favorite_home",
    "favorite_brand",
    "underdog_brand",
    "favorite_power",
    "underdog_power",
    "line_move",
    "postseason",
]
MARKET_SEASON = 2026


def _teams(home: Path, seasons):
    frames = []
    for season in seasons:
        path = home / f"data/sportsdataverse/espn_cfb_teams/cfb_teams_{season}.parquet"
        if path.exists():
            frames.append(
                pl.read_parquet(path)
                .select(
                    pl.lit(season, pl.Int64).alias("season"),
                    pl.col("team_id").cast(pl.Int64),
                    pl.col("capacity").cast(pl.Float64),
                    pl.col("conference_short_name").is_in(POWER).alias("power"),
                )
                .unique(["season", "team_id"])
            )
    return pl.concat(frames)


def rows(home: Path, tables: Path, lines: pl.DataFrame) -> pl.DataFrame:
    """One row per game with a closing line, oriented to the favorite."""
    games = pl.read_parquet(tables / "football/games.parquet")
    labels = pl.read_parquet(tables / "football/labels.parquet")
    teams = _teams(home, sorted(games["season"].unique().to_list()))
    line = pl.col("line_close")
    favorite_home = line > 0
    frame = (
        lines.filter(line.is_not_null() & (line != 0))
        .join(games, on=KEY)
        .join(labels, on=KEY)
        .with_columns(
            favorite_home=favorite_home.cast(pl.Float64),
            favorite_id=pl.when(favorite_home).then("home_id").otherwise("away_id"),
            underdog_id=pl.when(favorite_home).then("away_id").otherwise("home_id"),
            abs_line=line.abs(),
            # Positive when the line moved toward the favorite after opening.
            line_move=(line - pl.col("line_open").fill_null(line)) * line.sign(),
            favorite_margin=(pl.col("home_score") - pl.col("away_score")) * line.sign(),
            block=pl.col("scheduled_utc").dt.strftime("%G-W%V"),
            postseason=(
                (pl.col("scheduled_utc").dt.month() == 1)
                | (
                    (pl.col("scheduled_utc").dt.month() == 12)
                    & (pl.col("scheduled_utc").dt.day() >= 14)
                )
            ).cast(pl.Float64),
        )
    )
    for side in ("favorite", "underdog"):
        frame = frame.join(
            teams.rename(
                {
                    "team_id": f"{side}_id",
                    "capacity": f"{side}_capacity",
                    "power": f"{side}_power",
                }
            ),
            on=["season", f"{side}_id"],
            how="left",
        )
    median = frame["favorite_capacity"].median()
    return frame.with_columns(
        favorite_brand=pl.col("favorite_capacity").fill_null(median).log(),
        underdog_brand=pl.col("underdog_capacity").fill_null(median).log(),
        favorite_power=pl.col("favorite_power").fill_null(False).cast(pl.Float64),
        underdog_power=pl.col("underdog_power").fill_null(False).cast(pl.Float64),
        big_favorite=(pl.col("abs_line") >= 21).cast(pl.Float64),
        push=pl.col("favorite_margin") == pl.col("abs_line"),
        target=(pl.col("favorite_margin") > pl.col("abs_line")).cast(pl.Int8),
    )


def _fit(train):
    x = train.select(FEATURES).to_numpy()
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(alpha=10.0, max_iter=500).fit(
        scaler.transform(x), train["target"].to_numpy()
    )
    return {
        "algorithm": "logistic",
        "columns": FEATURES,
        "classes": 2,
        "medians": np.median(x, axis=0).tolist(),
        "means": scaler.mean_.tolist(),
        "scales": scaler.scale_.tolist(),
        "indicators": [],
        "weights": model.coef_.tolist(),
        "intercept": model.intercept_.tolist(),
        "parameters": {"alpha": 10.0},
    }


def _loss(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def sportsbook(frame):
    """Out-of-season cover models against a constant training cover rate."""
    from satlab.models import portable

    scored = frame.filter(~pl.col("push"))
    runs, states, predictions = [], {}, {}
    for season in (*research.EVALUATION, research.STRESS):
        train = scored.filter(
            pl.col("season").is_in([s for s in research.TRAIN if s < season])
        )
        held = scored.filter(pl.col("season") == season)
        if train.is_empty() or held.is_empty():
            continue
        state = _fit(train)
        y = held["target"].to_numpy().astype(float)
        p_model = portable.predict(state, held)
        p_constant = np.full(held.height, train["target"].mean())
        losses = pl.concat(
            held.select(
                pl.lit(model).alias("model"),
                pl.col("game_id").cast(pl.String).alias("group_id"),
                "block",
                pl.Series("log_loss", _loss(y, p)),
            )
            for model, p in (("cover_bias", p_model), ("constant", p_constant))
        )
        report = zoo_stats.loss_report(
            losses, primary="log_loss", baseline="constant", seed=season
        )
        run_id = f"batch3_cover_bias_{season}"
        runs.append(
            {
                "id": run_id,
                "task": "cover_bias",
                "model": "cover_bias",
                "season": season,
                "stress": season == research.STRESS,
                "eval_games": held.height,
                "favorite_cover_rate": float(y.mean()),
                "metrics": report["cover_bias"]["metrics"],
                "constant_log_loss": report["constant"]["metrics"]["log_loss"],
                "gain": report["cover_bias"]["gain"],
                "ci": report["cover_bias"]["ci"],
            }
        )
        states[run_id] = state
        predictions[season] = held.select(*KEY, "target").with_columns(
            cover_bias=pl.Series(p_model), constant=pl.Series(p_constant)
        )
    pooled = _fit(scored.filter(pl.col("season") <= max(research.EVALUATION)))
    coefficients = dict(zip(FEATURES, pooled["weights"][0], strict=True))
    buckets = {}
    for name, condition in {
        "all": pl.lit(True),
        "big_favorite": pl.col("abs_line") >= 21,
        "small_favorite": pl.col("abs_line") <= 3,
        "home_underdog": pl.col("favorite_home") == 0,
        "postseason": pl.col("postseason") == 1,
        "line_moved_to_favorite": pl.col("line_move") >= 1.5,
        "line_moved_to_underdog": pl.col("line_move") <= -1.5,
        "big_brand_favorite": pl.col("favorite_brand")
        >= scored["favorite_brand"].quantile(0.8),
    }.items():
        part = scored.filter(condition & (pl.col("season") <= 2025))
        rate = float(part["target"].mean())
        buckets[name] = {
            "games": part.height,
            "favorite_cover_rate": rate,
            "standard_error": float(np.sqrt(rate * (1 - rate) / max(part.height, 1))),
        }
    return (
        runs,
        states,
        predictions,
        {
            "standardized_coefficients": coefficients,
            "cover_rates": buckets,
        },
    )


def _line_to_probability(frame):
    """Home win probability from the closing line, fit on pre-2026 seasons."""
    train = frame.filter(pl.col("season") < MARKET_SEASON)
    model = LogisticRegression(alpha=0.0, max_iter=200).fit(
        train.select("line_close").to_numpy(),
        (train["home_score"] > train["away_score"]).to_numpy(),
    )
    return float(model.intercept_[0]), float(model.coef_[0][0])


def polymarket(home: Path, tables: Path, frame: pl.DataFrame):
    """Polymarket's last pregame mark against the spread-implied probability."""
    from satlab.domains.cfb.market_backtest import match_games

    reference = pl.read_parquet(
        tables / "markets/polymarket_winner_market_reference.parquet"
    ).filter(pl.col("provider_scheduled_game_start_utc").dt.year() == MARKET_SEASON)
    games = pl.read_parquet(tables / "football/games.parquet").filter(
        pl.col("season") == MARKET_SEASON
    )
    teams = pl.read_parquet(
        home / f"data/sportsdataverse/espn_cfb_teams/cfb_teams_{MARKET_SEASON}.parquet"
    )
    matches, _ = match_games(games, reference, teams)
    marks = pl.read_parquet(tables / "markets/polymarket_winner_price_marks.parquet")
    intercept, slope = _line_to_probability(frame)
    observed = []
    for match in matches:
        kickoff = match["scheduled_utc"]
        last = {}
        for side in ("home", "away"):
            prior = marks.filter(
                (pl.col("token_id") == match[f"{side}_token"])
                & (pl.col("price_mark_at_utc") <= kickoff)
                & (pl.col("price_mark_at_utc") >= kickoff - pl.duration(hours=6))
            ).sort("price_mark_at_utc")
            if prior.height:
                last[side] = prior.row(-1, named=True)
        if len(last) != 2:
            continue
        home_mark, away_mark = last["home"]["price_mark"], last["away"]["price_mark"]
        if not 0 < home_mark + away_mark:
            continue
        observed.append(
            {
                "season": MARKET_SEASON,
                "game_id": match["game_id"],
                "polymarket": home_mark / (home_mark + away_mark),
                "mark_age_minutes": (
                    kickoff
                    - min(
                        last["home"]["price_mark_at_utc"],
                        last["away"]["price_mark_at_utc"],
                    )
                ).total_seconds()
                / 60,
            }
        )
    if not observed:
        return {"games": 0}
    data = (
        pl.DataFrame(observed)
        .join(
            frame.select(
                *KEY,
                "line_close",
                "home_score",
                "away_score",
                "block",
                "favorite_brand",
                "favorite_home",
            ),
            on=KEY,
        )
        .with_columns(
            sportsbook=pl.lit(intercept) + pl.lit(slope) * pl.col("line_close"),
            target=(pl.col("home_score") > pl.col("away_score")).cast(pl.Float64),
        )
        .with_columns(
            sportsbook=pl.col("sportsbook").map_batches(
                lambda s: pl.Series(expit(s.to_numpy()))
            )
        )
        .filter(pl.col("polymarket").is_between(0.01, 0.99))
    )
    y = data["target"].to_numpy()
    probabilities = {
        "polymarket": data["polymarket"].to_numpy(),
        "sportsbook_line": data["sportsbook"].to_numpy(),
    }
    probabilities["blend"] = (
        probabilities["polymarket"] + probabilities["sportsbook_line"]
    ) / 2
    losses = pl.concat(
        data.select(
            pl.lit(model).alias("model"),
            pl.col("game_id").cast(pl.String).alias("group_id"),
            "block",
            pl.Series("log_loss", _loss(y, p)),
        )
        for model, p in probabilities.items()
    )
    report = zoo_stats.loss_report(
        losses, primary="log_loss", baseline="polymarket", seed=MARKET_SEASON
    )
    favorite_price = np.maximum(
        probabilities["polymarket"], 1 - probabilities["polymarket"]
    )
    favorite_won = np.where(probabilities["polymarket"] >= 0.5, y, 1 - y)
    calibration = []
    for low, high in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.99)):
        part = (favorite_price >= low) & (favorite_price < high)
        if part.sum():
            calibration.append(
                {
                    "favorite_price": [low, high],
                    "games": int(part.sum()),
                    "mean_price": float(favorite_price[part].mean()),
                    "favorite_win_rate": float(favorite_won[part].mean()),
                }
            )
    gap = probabilities["polymarket"] - probabilities["sportsbook_line"]
    brand = data["favorite_brand"].to_numpy()
    high_brand = brand >= np.quantile(brand, 2 / 3)
    favorite_sign = np.where(data["favorite_home"].to_numpy() == 1, 1, -1)
    return {
        "games": data.height,
        "line_probability": {"intercept": intercept, "slope_per_point": slope},
        "median_mark_age_minutes": float(np.median(data["mark_age_minutes"])),
        "models": {
            model: {
                "metrics": values["metrics"],
                "gain_vs_polymarket": values["gain"],
                "ci": values["ci"],
            }
            for model, values in report.items()
        },
        "favorite_calibration": calibration,
        "polymarket_minus_line_for_favorite": {
            "high_brand_favorites": float((gap * favorite_sign)[high_brand].mean()),
            "other_favorites": float((gap * favorite_sign)[~high_brand].mean()),
        },
    }


def run(home: Path, tables: Path, lines: pl.DataFrame):
    frame = rows(home, tables, lines)
    runs, states, predictions, summary = sportsbook(frame)
    summary["polymarket_2026"] = polymarket(home, tables, frame)
    for run in runs:
        print(
            run["season"],
            round(run["metrics"]["log_loss"], 4),
            round(run["constant_log_loss"], 4),
            round(run["gain"], 4),
            flush=True,
        )
    return runs, states, predictions, summary
