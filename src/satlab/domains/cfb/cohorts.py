"""Causal task inputs shared by the historical football studies."""

from pathlib import Path

import polars as pl

from satlab.domains.cfb import passers, possessions, strength
from satlab.domains.cfb.research import folds

KEY = ["season", "game_id"]
CONTEXT = [*KEY, "decision_at", "available_at", "interconference"]


def games(tables: Path, root: Path, *, delay_hours: int = 12) -> pl.DataFrame:
    keys = [*KEY, "home_id", "away_id"]
    schedule = pl.read_parquet(
        root / "rankings/cfb_schedules/*.parquet",
        columns=[*keys, "neutral_site", "home_conference", "away_conference"],
    )
    backup = pl.read_parquet(
        root / "sportsdataverse/espn_cfb_schedules/*.parquet",
        columns=[*keys, "neutral_site"],
    )
    frame = (
        pl.read_parquet(tables / "football/games.parquet")
        .join(
            pl.read_parquet(tables / "football/labels.parquet"),
            on=KEY,
            how="left",
            validate="1:1",
        )
        .join(schedule, on=keys, how="left", validate="1:1")
        .join(backup, on=keys, how="left", validate="1:1", suffix="_backup")
        .with_columns(
            pl.coalesce("neutral_site", "neutral_site_backup").alias("neutral"),
            (pl.col("home_conference") != pl.col("away_conference")).alias(
                "interconference"
            ),
            (pl.col("scheduled_utc") - pl.duration(minutes=90)).alias("decision_at"),
            (pl.col("scheduled_utc") + pl.duration(hours=delay_hours)).alias(
                "available_at"
            ),
        )
        .select(
            *keys,
            "scheduled_utc",
            "home_score",
            "away_score",
            "neutral",
            "interconference",
            "decision_at",
            "available_at",
        )
        .sort("scheduled_utc", "game_id")
    )
    if delay_hours < 1 or any(frame.drop("interconference").null_count().row(0)):
        raise ValueError("invalid game timing or missing participants/labels")
    return frame


def build(tables: Path, root: Path, *, delay_hours: int = 12):
    cohort = games(tables, root, delay_hours=delay_hours)
    membership = pl.read_parquet(tables / "football/folds.parquet")
    if not folds(cohort).equals(membership):
        raise ValueError("season policy differs from archive")
    exclusions = {}
    margin = strength.build(tables, cohort).join(
        cohort.select(
            *CONTEXT, (pl.col("home_score") - pl.col("away_score")).alias("target")
        ),
        on="game_id",
        validate="1:1",
    )
    pace, drive = possessions.build(tables, cohort, exclusions=exclusions)
    passer = passers.build(tables, cohort)
    exclusions["unresolved_team_games"] = passer.filter(
        pl.col("target").is_null()
    ).n_unique(["game_id", "team_id"])
    inputs = {"margin": margin}
    for task, frame in (
        ("pace", pace),
        ("drive", drive),
        ("passer", passer.drop_nulls("target")),
    ):
        inputs[task] = frame.join(
            cohort.select([c for c in CONTEXT if c in KEY or c not in frame.columns]),
            on=KEY,
            how="left",
            validate="m:1",
        )
    for name, frame in inputs.items():
        if (
            not frame.height
            or frame.filter(
                pl.col("decision_at").is_null()
                | (pl.col("history_at") >= pl.col("decision_at"))
            ).height
        ):
            raise ValueError(f"missing decisions or future history in {name}")
    return inputs, membership, exclusions


def split(
    frame: pl.DataFrame, membership: pl.DataFrame, season: int, pool: str, cutoff
):
    mask = membership.filter(pl.col("evaluation_season") == season)
    eligible = mask.filter(pl.col("role") == "train")
    if pool == "recent":
        eligible = eligible.filter("recent_training_pool")
    elif pool != "full":
        raise ValueError("unknown pool")
    train = frame.join(eligible, on=KEY, how="semi")
    test = frame.join(mask.filter(pl.col("role") != "train"), on=KEY, how="semi")
    if (
        not train.height
        or not test.height
        or train["available_at"].max() >= cutoff
        or train["season"].max() >= season
        or set(test["season"]) != {season}
        or test["decision_at"].min() < cutoff
        or set(train["game_id"]) & set(test["game_id"])
    ):
        raise ValueError("invalid train/test separation")
    return train, test
