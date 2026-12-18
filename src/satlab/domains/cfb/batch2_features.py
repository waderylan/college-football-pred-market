"""Reconstructed pre-snap inputs and separate observed-play labels for Batch 2."""

import argparse
from pathlib import Path

import polars as pl

from satlab.domains.cfb import in_game, research

KEY = in_game.KEY
PLAY_KEY = [*KEY, "game_play_number"]
EVALUATION = (2010, 2016, 2020, 2022, 2025)
PLAY_CLASSES = ["Rush", "Pass or sack", "Punt", "Field goal", "Other"]
PRIOR_COLUMNS = [
    "observed_plays_home",
    "observed_plays_away",
    "observed_yards_home",
    "observed_yards_away",
    "observed_drive_count",
    "observed_drives_home",
    "observed_drives_away",
]
STATE_COLUMNS = [
    *in_game.FEATURES,
    "bayes_home_points",
    "bayes_away_points",
    *PRIOR_COLUMNS,
]
HISTORY_COLUMNS = [
    "previous_play_type",
    "previous_yards",
    "previous_yards_missing",
    "previous_turnover",
    "previous_possession",
]


def add_history(rows):
    """All observed counts and previous-play outcomes stop before the current snap."""
    p = pl.col
    rows = rows.sort(PLAY_KEY).with_columns(
        remaining_seconds=(4 - p("period")) * 900
        + p("clock_minutes") * 60
        + p("clock_seconds"),
        _home=p("pos_team_id") == p("home_id"),
        _previous_drive=p("drive_id").shift(1).over(KEY),
    )
    rows = rows.with_columns(
        _new_drive=(
            p("drive_id").is_not_null()
            & (p("_previous_drive").is_null() | (p("drive_id") != p("_previous_drive")))
        ),
        _previous_possession=p("possession").shift(1).over(KEY),
        observed_count=pl.int_range(pl.len()).over(KEY),
        plays_left=pl.len().over(KEY) - pl.int_range(pl.len()).over(KEY) - 1,
    )
    rows = rows.with_columns(
        _yards=p("yards_target").fill_null(0),
        _home_drive=(p("_new_drive") & p("_home")),
        _away_drive=(p("_new_drive") & ~p("_home")),
    )
    expressions = {
        "observed_plays_home": p("_home").cast(pl.Int32),
        "observed_plays_away": (~p("_home")).cast(pl.Int32),
        "observed_yards_home": pl.when(p("_home")).then(p("_yards")).otherwise(0),
        "observed_yards_away": pl.when(~p("_home")).then(p("_yards")).otherwise(0),
        "observed_drive_count": p("_new_drive").cast(pl.Int32),
        "observed_drives_home": p("_home_drive").cast(pl.Int32),
        "observed_drives_away": p("_away_drive").cast(pl.Int32),
    }
    return rows.with_columns(
        **{
            name: value.cum_sum().shift(1).over(KEY).fill_null(0)
            for name, value in expressions.items()
        },
        drives_left=p("_new_drive").sum().over(KEY)
        - p("_new_drive").cum_sum().over(KEY),
        previous_play_type=p("play_type").shift(1).over(KEY).fill_null(-1),
        previous_yards=p("yards_target").shift(1).over(KEY).fill_null(0),
        previous_yards_missing=p("yards_target")
        .shift(1)
        .over(KEY)
        .is_null()
        .cast(pl.Int8),
        previous_turnover=p("turnover_target").shift(1).over(KEY).fill_null(-1),
        previous_possession=p("_previous_possession").fill_null(0),
    ).drop(
        "_home",
        "_previous_drive",
        "_new_drive",
        "_previous_possession",
        "_yards",
        "_home_drive",
        "_away_drive",
    )


def build(home: Path, output: Path) -> pl.DataFrame:
    tables = research.verified_tables(home)
    plays = pl.read_parquet(tables / "football/plays.parquet")
    context = in_game._context(home / "batch1", tables)
    context = context.join(
        pl.read_parquet(
            home / "batch1/margin.parquet",
            columns=[*KEY, "bayes_home_points", "bayes_away_points"],
        ),
        on=KEY,
        validate="1:1",
    )
    p = pl.col
    kind = p("orig_play_type").fill_null("")
    types = (
        pl.when(kind.str.contains("(?i)pass|interception|sack"))
        .then(1)
        .when(kind.str.contains("(?i)rush"))
        .then(0)
        .when(kind.str.contains("(?i)punt"))
        .then(2)
        .when(kind.str.contains("(?i)field goal"))
        .then(3)
        .otherwise(4)
        .cast(pl.Int8)
    )
    label_plays = (
        plays.select(
            *PLAY_KEY,
            "drive_id",
            types.alias("play_type"),
            "stat_yardage",
            pl.when(
                kind.str.contains("(?i)interception|fumble recovery \\(opponent\\)")
            )
            .then(1)
            .when(
                kind.str.contains("(?i)fumble")
                & ~kind.str.contains("(?i)fumble recovery \\(own\\)")
            )
            .then(None)
            .otherwise(0)
            .cast(pl.Int8)
            .alias("turnover_target"),
        )
        .with_columns(
            yards_target=pl.when(
                p("play_type").is_in([0, 1])
                & (p("turnover_target") == 0)
                & p("stat_yardage").is_between(-99, 99)
            )
            .then(p("stat_yardage"))
            .otherwise(None)
            .cast(pl.Int16),
        )
        .drop("stat_yardage")
    )
    states = (
        in_game._states(plays, context)
        .drop("weight")
        .join(
            label_plays,
            on=PLAY_KEY,
            validate="1:1",
        )
    )
    del plays, label_plays
    labels = (
        pl.read_parquet(tables / "football/labels.parquet")
        .filter(p("home_score") != p("away_score"))
        .select(
            *KEY,
            "home_score",
            "away_score",
            (p("home_score") > p("away_score")).cast(pl.Int8).alias("target"),
        )
    )
    states = (
        states.join(labels, on=KEY, validate="m:1")
        .with_columns(
            remaining_home_points=p("home_score") - p("start_home_score"),
            remaining_away_points=p("away_score") - p("start_away_score"),
        )
        .filter((p("remaining_home_points") >= 0) & (p("remaining_away_points") >= 0))
    )
    states = add_history(states).with_columns(
        (1.0 / pl.len().over(KEY)).alias("weight"),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    states.write_parquet(output, compression="zstd")
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path(".local"))
    parser.add_argument(
        "--output", type=Path, default=Path(".local/batch2/presnap.parquet")
    )
    args = parser.parse_args()
    states = build(args.home, args.output)
    print(
        states.group_by("season")
        .agg(pl.len().alias("plays"), pl.col("game_id").n_unique().alias("games"))
        .sort("season")
    )


if __name__ == "__main__":
    main()
