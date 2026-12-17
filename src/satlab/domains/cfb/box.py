"""Normalize historic ESPN team and offensive-player box scores for local research."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from satlab.core.contracts import ContractError

GAME = ["season", "game_id"]
TEAM_KEYS = [*GAME, "team_id"]
PLAYER_KEYS = [*GAME, "team_id", "athlete_id", "category"]
OFFENSE = ["passing", "rushing", "receiving"]
NULL_MARKERS = ["", "-", "--", "N/A", "NA", "NULL"]
AUDIT_SCHEMA = {
    "dataset": pl.String,
    "season": pl.Int64,
    "game_id": pl.Int64,
    "team_id": pl.Int64,
    "athlete_id": pl.Int64,
    "category": pl.String,
    "reason": pl.String,
    "count": pl.UInt64,
}
TEAM_STAT = {
    "firstDowns": ("first_downs", 0, 100),
    "totalYards": ("total_yards", -1000, 2000),
    "netPassingYards": ("net_passing_yards", -1000, 1500),
    "rushingYards": ("rushing_yards", -1000, 1500),
    "rushingAttempts": ("rushing_attempts", 0, 200),
    "turnovers": ("turnovers", 0, 40),
    "fumblesLost": ("fumbles_lost", 0, 40),
    "interceptions": ("interceptions", 0, 40),
    "yardsPerPass": ("yards_per_pass", -99.0, 99.0),
    "yardsPerRushAttempt": ("yards_per_rush_attempt", -99.0, 99.0),
}
PLAYER_STAT = {
    "passingYards": ("passing_yards", -1000, 1500),
    "yardsPerPassAttempt": ("yards_per_pass_attempt", -99.0, 99.0),
    "passingTouchdowns": ("passing_touchdowns", 0, 50),
    "interceptions": ("passing_interceptions", 0, 50),
    "adjQBR": ("adjusted_qbr", 0.0, 100.0),
    "rushingAttempts": ("rushing_attempts", 0, 150),
    "rushingYards": ("rushing_yards", -1000, 1500),
    "yardsPerRushAttempt": ("yards_per_rush_attempt", -99.0, 99.0),
    "rushingTouchdowns": ("rushing_touchdowns", 0, 50),
    "longRushing": ("long_rush", -99, 99),
    "receptions": ("receptions", 0, 150),
    "receivingYards": ("receiving_yards", -1000, 1500),
    "yardsPerReception": ("yards_per_reception", -99.0, 99.0),
    "receivingTouchdowns": ("receiving_touchdowns", 0, 50),
    "longReception": ("long_reception", -99, 99),
}
TEAM_PAIRS = {
    "thirdDownEff": ("third_down_conversions", "third_down_attempts", 200, 200, "-"),
    "fourthDownEff": ("fourth_down_conversions", "fourth_down_attempts", 200, 200, "-"),
    "completionAttempts": ("passing_completions", "passing_attempts", 200, 200, "/"),
    "totalPenaltiesYards": ("penalties", "penalty_yards", 100, 1500, "-"),
    "possessionTime": ("_possession_minutes", "_possession_seconds", 120, 59, ":"),
}
PLAYER_PAIRS = {
    "completions/passingAttempts": (
        "passing_completions",
        "passing_attempts",
        200,
        200,
        "/",
    )
}


def _read(root, dataset, player):
    directory = root / "sportsdataverse" / f"espn_cfb_{dataset}"
    paths = sorted(directory.glob("*.parquet"))
    if not paths:
        raise ContractError("missing_box_source", dataset, 3)
    stats, pairs = (PLAYER_STAT, PLAYER_PAIRS) if player else (TEAM_STAT, TEAM_PAIRS)
    keys = PLAYER_KEYS if player else TEAM_KEYS
    optional = set(stats) | set(pairs) | (set() if player else {"home_away"})
    frames = []
    for path in paths:
        match = re.search(r"_(\d{4})\.parquet$", path.name)
        if not match:
            raise ContractError("invalid_box_filename", path.name)
        frame = pl.scan_parquet(path)
        columns = set(frame.collect_schema().names())
        if missing := set(keys) - columns:
            raise ContractError("invalid_box_schema", f"{path.name}.{min(missing)}")
        fields = [
            pl.col(key).cast(pl.String).cast(pl.Int64, strict=False).alias(key)
            if key != "category"
            else pl.col(key).cast(pl.String).str.strip_chars().str.to_lowercase()
            for key in keys
        ]
        fields.extend(
            (
                pl.col(key).cast(pl.String).str.strip_chars()
                if key in columns
                else pl.lit(None, pl.String)
            ).alias(key)
            for key in sorted(optional)
        )
        frames.append(frame.select(*fields, pl.lit(int(match.group(1))).alias("_year")))
    return pl.concat(frames).collect()


def _known(raw):
    return raw.is_not_null() & ~raw.str.to_uppercase().is_in(NULL_MARKERS)


def _parsed(frame, stats, pairs):
    values, invalid = [], []
    for source, (target, low, high) in stats.items():
        raw = pl.col(source)
        dtype = pl.Int64 if type(low) is int else pl.Float64
        value = raw.cast(dtype, strict=False)
        values.append(pl.when(_known(raw)).then(value).alias(target))
        invalid.append(_known(raw) & ~value.is_between(low, high).fill_null(False))
    for source, (left, right, max_left, max_right, delimiter) in pairs.items():
        raw = pl.col(source)
        pattern = rf"^([0-9]+)\s*{re.escape(delimiter)}\s*([0-9]+)$"
        first, second = [
            raw.str.extract(pattern, index).cast(pl.Int64, strict=False)
            for index in (1, 2)
        ]
        values.extend([first.alias(left), second.alias(right)])
        invalid.append(
            _known(raw)
            & ~(
                first.is_between(0, max_left) & second.is_between(0, max_right)
            ).fill_null(False)
        )
    return frame.with_columns(*values, pl.any_horizontal(invalid).alias("_bad_stat"))


def _greater(left, right):
    return (pl.col(left) > pl.col(right)).fill_null(False)


def _inconsistent(player):
    passing = _greater("passing_completions", "passing_attempts")
    if player:
        return (
            passing
            | _greater("passing_interceptions", "passing_attempts")
            | _greater("passing_touchdowns", "passing_completions")
            | _greater("rushing_touchdowns", "rushing_attempts")
            | _greater("receiving_touchdowns", "receptions")
        )
    return (
        passing
        | _greater("third_down_conversions", "third_down_attempts")
        | _greater("fourth_down_conversions", "fourth_down_attempts")
        | (
            (
                pl.col("turnovers") != pl.col("fumbles_lost") + pl.col("interceptions")
            ).fill_null(False)
        )
    )


def _separate(frame, dataset, reason, audit):
    frame = frame.with_columns(reason.alias("reason"))
    bad = frame.filter(pl.col("reason").is_not_null())
    if bad.height:
        keys = list(AUDIT_SCHEMA)[:-1]
        audit.append(
            bad.select(
                pl.lit(dataset).alias("dataset"),
                *(
                    pl.col(key)
                    if key in bad.columns
                    else pl.lit(None, AUDIT_SCHEMA[key]).alias(key)
                    for key in keys[1:]
                ),
            )
            .group_by(keys)
            .len(name="count")
            .cast(AUDIT_SCHEMA)
        )
    return frame.filter(pl.col("reason").is_null()).drop("reason")


def _normalize(root, games, dataset, audit):
    player = dataset == "player_box"
    stats, pairs = (PLAYER_STAT, PLAYER_PAIRS) if player else (TEAM_STAT, TEAM_PAIRS)
    keys = PLAYER_KEYS if player else TEAM_KEYS
    rows = _read(root, dataset, player).join(games, on=GAME, how="left", validate="m:1")
    ids = [*TEAM_KEYS, "athlete_id"] if player else TEAM_KEYS
    invalid = pl.any_horizontal(pl.col(ids).is_null() | (pl.col(ids) < 1))
    wrong_team = (pl.col("team_id") != pl.col("home_id")) & (
        pl.col("team_id") != pl.col("away_id")
    )
    reason = (
        pl.when(invalid)
        .then(pl.lit("invalid_identity"))
        .when(pl.col("season") != pl.col("_year"))
        .then(pl.lit("season_mismatch"))
        .when(pl.col("home_id").is_null())
        .then(pl.lit("game_not_in_cohort"))
        .when(wrong_team)
        .then(pl.lit("participant_mismatch"))
    )
    if player:
        reason = reason.when(~pl.col("category").is_in(OFFENSE).fill_null(False)).then(
            pl.lit("non_offensive_category")
        )
    else:
        rows = rows.with_columns(
            pl.when(pl.col("team_id") == pl.col("home_id"))
            .then(pl.lit("home"))
            .otherwise(pl.lit("away"))
            .alias("_side")
        )
        reason = reason.when(
            _known(pl.col("home_away"))
            & (pl.col("home_away").str.to_lowercase() != pl.col("_side"))
        ).then(pl.lit("participant_mismatch"))
    rows = _separate(rows, dataset, reason, audit)
    parsed = _parsed(rows, stats, pairs)
    parsed = _separate(
        parsed,
        dataset,
        pl.when(pl.col("_bad_stat"))
        .then(pl.lit("invalid_stat"))
        .when(_inconsistent(player))
        .then(pl.lit("inconsistent_stats")),
        audit,
    )
    names = [stat[0] for stat in stats.values()] + [
        field for pair in pairs.values() for field in pair[:2]
    ]
    if player:
        values = parsed.select(*keys, *names)
        identity = [*GAME, "athlete_id", "category"]
    else:
        values = parsed.select(
            *keys,
            pl.col("_side").alias("home_away"),
            *(name for name in names if not name.startswith("_")),
            (pl.col("_possession_minutes") * 60 + pl.col("_possession_seconds")).alias(
                "possession_seconds"
            ),
        )
        identity = keys
    unique = values.unique()
    if values.height != unique.height:
        audit.append(
            pl.DataFrame(
                [
                    {
                        "dataset": dataset,
                        "season": None,
                        "game_id": None,
                        "team_id": None,
                        "athlete_id": None,
                        "category": None,
                        "reason": "duplicate_exact",
                        "count": values.height - unique.height,
                    }
                ],
                schema=AUDIT_SCHEMA,
            )
        )
    conflicts = pl.len().over(identity) > 1
    if player:
        conflicts |= pl.col("team_id").n_unique().over([*GAME, "athlete_id"]) > 1
    return _separate(
        unique,
        dataset,
        pl.when(conflicts).then(pl.lit("conflicting_identity")),
        audit,
    ).sort(keys)


def build_box(root: Path, out: Path, games: pl.DataFrame) -> dict:
    """Write typed box scores for a verified football game cohort."""
    out = Path(out).resolve()
    if not out.is_dir() or any(out.iterdir()):
        raise ContractError("box_output_not_empty", "out")
    fields = [*GAME, "home_id", "away_id"]
    if not set(fields) <= set(games.columns):
        raise ContractError("invalid_box_cohort", "games")
    games = games.select(pl.col(fields).cast(pl.String).cast(pl.Int64, strict=False))
    if (
        games["game_id"].n_unique() != games.height
        or games.filter(
            pl.any_horizontal(pl.col(fields).is_null() | (pl.col(fields) < 1))
            | (pl.col("home_id") == pl.col("away_id"))
        ).height
    ):
        raise ContractError("invalid_box_cohort", "games")
    audit, files = [], {}
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        team = _normalize(Path(root), games, "team_box", audit)
        player = _normalize(Path(root), games, "player_box", audit)
        quarantine = (
            pl.concat(audit)
            .group_by(*list(AUDIT_SCHEMA)[:-1])
            .agg(pl.col("count").sum())
            .sort(list(AUDIT_SCHEMA)[:-1])
            if audit
            else pl.DataFrame(schema=AUDIT_SCHEMA)
        )
        for name, frame in (
            ("team_box", team),
            ("player_box", player),
            ("quarantine", quarantine),
        ):
            path = stage / f"{name}.parquet"
            frame.write_parquet(path)
            with path.open("rb") as stream:
                files[path.name] = {
                    "rows": frame.height,
                    "bytes": path.stat().st_size,
                    "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                }
        reasons = Counter()
        for dataset, reason, count in (
            quarantine.group_by("dataset", "reason")
            .agg(pl.col("count").sum())
            .iter_rows()
        ):
            reasons[f"{dataset}.{reason}"] = count
        result = {
            "games": games.height,
            "team_rows": team.height,
            "player_rows": player.height,
            "games_with_team_box": team["game_id"].n_unique(),
            "games_with_player_box": player["game_id"].n_unique(),
            "team_partial_games": team.group_by(GAME)
            .len()
            .filter(pl.col("len") < 2)
            .height,
            "exclusions": dict(sorted(reasons.items())),
            "files": files,
            "availability": "Final-game box scores are historical observations with no established publication or receipt clock.",
        }
        (stage / "manifest.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        for name in [*files, "manifest.json"]:
            (stage / name).rename(out / name)
    return result
