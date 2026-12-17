"""Historical pre-snap home win probabilities, restricted to regulation scrimmage."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from satlab.core import zoo
from satlab.domains.cfb import batch, research

KEY = ["season", "game_id"]
FIELDS = [
    "game_play_number",
    "period",
    "clock_minutes",
    "clock_seconds",
    "pos_team_id",
    "def_pos_team_id",
    "start_down",
    "start_distance",
    "start_yards_to_endzone",
    "start_home_score",
    "start_away_score",
    "orig_play_type",
]
FEATURES = [
    "lead_pressure",
    "lead_linear",
    "elo_remaining",
    "home_field",
    "time",
    "possession",
    "field",
    "distance",
    "down2",
    "down3",
    "down4",
]
SEASONS = (*research.EVALUATION, research.STRESS)


def _states(plays, games):
    p = pl.col
    joined = plays.select(*KEY, *FIELDS).join(games, on=KEY, validate="m:1")
    remaining = (4 - p("period")) * 900 + p("clock_minutes") * 60 + p("clock_seconds")
    possession = pl.when(p("pos_team_id") == p("home_id")).then(1.0).otherwise(-1.0)
    lead = p("start_home_score") - p("start_away_score")
    return (
        joined.filter(
            p("game_play_number").is_not_null()
            & p("period").is_between(1, 4)
            & p("clock_minutes").is_between(0, 15)
            & p("clock_seconds").is_between(0, 59)
            & (p("clock_minutes") * 60 + p("clock_seconds")).is_between(0, 900)
            & (remaining > 0)
            & p("start_down").is_between(1, 4)
            & p("start_distance").is_between(1, 99)
            & p("start_yards_to_endzone").is_between(1, 99)
            & p("start_home_score").is_between(0, 150)
            & p("start_away_score").is_between(0, 150)
            & (
                (
                    (p("pos_team_id") == p("home_id"))
                    & (p("def_pos_team_id") == p("away_id"))
                )
                | (
                    (p("pos_team_id") == p("away_id"))
                    & (p("def_pos_team_id") == p("home_id"))
                )
            )
            & ~p("orig_play_type").str.contains(
                r"(?i)kickoff|extra point|two.point|timeout|end of|coin toss"
            )
            & p("elo_margin").is_finite()
            & p("home_field").is_finite()
        )
        .with_columns(
            lead_pressure=lead / ((remaining + 90) / 60).sqrt(),
            lead_linear=lead / 14,
            elo_remaining=p("elo_margin") / 10 * (remaining / 3600).sqrt(),
            time=remaining / 3600,
            possession=possession,
            field=possession * (50 - p("start_yards_to_endzone")) / 50,
            distance=possession * p("start_distance").clip(1, 30) / 10,
            **{f"down{i}": possession * (p("start_down") == i) for i in (2, 3, 4)},
        )
        .with_columns((1.0 / pl.len().over("game_id")).alias("weight"))
    )


def _context(output, tables):
    return pl.read_parquet(
        output / "margin.parquet", columns=[*KEY, "elo_margin", "home_field"]
    ).join(
        pl.read_parquet(tables / "football/games.parquet").select(
            *KEY, "home_id", "away_id"
        ),
        on=KEY,
        validate="1:1",
    )


def _measure(y, probability, weights):
    safe = np.clip(probability, 1e-12, 1 - 1e-12)
    return {
        "log_loss": float(
            np.average(-y * np.log(safe) - (1 - y) * np.log1p(-safe), weights=weights)
        ),
        "brier": float(np.average((probability - y) ** 2, weights=weights)),
    }


def _predict(state, features):
    return expit(features @ np.asarray(state["weights"]) + state["intercept"])


def train(output: Path, tables: Path, destination: Path):
    catalog = zoo.read_catalog(output / "zoo")
    if catalog["snapshot"] != tables.parent.name:
        raise ValueError("in-game snapshot differs from batch inputs")
    batch.verify_inputs(output, catalog)
    context = _context(output, tables)
    columns = [*KEY, *FIELDS]
    plays = pl.read_parquet(tables / "football/plays.parquet", columns=columns)
    states = _states(plays, context).drop("elo_margin", "weight")
    del plays
    labels = (
        pl.read_parquet(tables / "football/labels.parquet")
        .filter(pl.col("home_score") != pl.col("away_score"))
        .select(
            *KEY,
            (pl.col("home_score") > pl.col("away_score")).cast(pl.Int8).alias("target"),
        )
    )
    rows = (
        states.join(labels, on=KEY, validate="m:1")
        .select(*KEY, "target", *FEATURES)
        .with_columns((1.0 / pl.len().over("game_id")).alias("weight"))
        .sort(KEY)
    )
    membership = pl.read_parquet(tables / "football/folds.parquet")
    runs, models = [], {}
    for season in sorted(SEASONS):
        fold = membership.filter(pl.col("evaluation_season") == season)
        eligible = fold.filter(
            (pl.col("role") == "train")
            & pl.col("season").is_in(research.TRAIN)
            & (pl.col("season") < season)
        )
        earlier = rows.join(eligible, on=KEY, how="semi")
        held = rows.join(
            fold.filter((pl.col("role") != "train") & (pl.col("season") == season)),
            on=KEY,
            how="semi",
        )
        if earlier.is_empty() or held.is_empty():
            raise ValueError(f"incomplete in-game fold {season}")
        x = np.ascontiguousarray(earlier.select(FEATURES).to_numpy())
        with threadpool_limits(limits=1):
            model = LogisticRegression(alpha=1.0, max_iter=150, tol=1e-5)
            model.fit(x, earlier["target"], sample_weight=earlier["weight"])
        model_id = f"in_game/{season}"
        state = {
            "algorithm": "pre_snap_logistic",
            "columns": FEATURES,
            "weights": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]),
        }
        evaluation = held.select(FEATURES).to_numpy()
        y = held["target"].to_numpy()
        weight = held["weight"].to_numpy()
        baseline = held.join(
            context.select(*KEY, "elo_margin"),
            on=KEY,
            validate="m:1",
            maintain_order="left",
        )
        elo = expit(
            (
                baseline["elo_margin"].to_numpy()
                + 2.5 * baseline["home_field"].to_numpy()
            )
            / 10
        )
        metrics = _measure(y, _predict(state, evaluation), weight)
        runs.append(
            {
                "id": model_id,
                "algorithm": "pre_snap_logistic",
                "features": FEATURES,
                "season": season,
                "train_seasons": sorted(earlier["season"].unique().to_list()),
                "train_games": earlier["game_id"].n_unique(),
                "train_rows": earlier.height,
                "eval_games": held["game_id"].n_unique(),
                "eval_rows": held.height,
                **metrics,
                "baseline": _measure(y, elo, weight),
            }
        )
        models[model_id] = state
        print(season, metrics, held.height, flush=True)
    zoo.publish(
        destination,
        {"family": "in_game", "snapshot": tables.parent.name, "runs": runs},
        models,
    )


def summary(output: Path, season: int) -> dict | None:
    try:
        catalog = zoo.read_catalog(output / "zoo/in_game")
    except FileNotFoundError:
        return None
    return next((run for run in catalog["runs"] if run["season"] == season), None)


def predict_game(
    output: Path,
    season: int,
    game_id: int,
    home_id: int,
    plays: pl.DataFrame,
    *,
    tables: Path | None = None,
) -> dict[int, float]:
    run = summary(output, season)
    if run is None or plays.is_empty():
        return {}
    directory = output / "zoo/in_game"
    if tables is None:
        snapshot = zoo.read_catalog(output / "zoo")["snapshot"]
        tables = output.parent / "verified" / snapshot / "tables"
    if not tables.is_dir():
        return {}
    if zoo.read_catalog(directory)["snapshot"] != tables.parent.name:
        return {}
    predicate = (pl.col("season") == season) & (pl.col("game_id") == game_id)
    context = (
        pl.scan_parquet(output / "margin.parquet")
        .filter(predicate)
        .select(*KEY, "elo_margin", "home_field")
        .join(
            pl.scan_parquet(tables / "football/games.parquet")
            .filter(predicate & (pl.col("home_id") == home_id))
            .select(*KEY, "home_id", "away_id"),
            on=KEY,
            validate="1:1",
        )
        .collect()
    )
    state = zoo.load(directory, run["id"])
    rows = _states(plays, context)
    probabilities = _predict(state, rows.select(FEATURES).to_numpy())
    return dict(
        zip(rows["game_play_number"].to_list(), probabilities.tolist(), strict=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".local/batch1"))
    args = parser.parse_args()
    destination = args.output / "zoo/in_game"
    if destination.exists() and any(destination.iterdir()):
        parser.error("in-game archive already exists")
    train(args.output, research.verified_tables(args.output.parent), destination)


if __name__ == "__main__":
    main()
