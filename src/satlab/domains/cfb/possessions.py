"""Point-in-time regulation possession research from the historic archive."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from satlab.core.contracts import ContractError

KEY = ["season", "game_id"]
DRIVE_KEY = [*KEY, "drive_id"]
UTC = pl.Datetime("us", "UTC")
DRIVE_CLASSES = {
    0: "punt",
    1: "touchdown",
    2: "field_goal",
    3: "turnover",
    4: "missed_field_goal",
    5: "defensive_or_return_touchdown",
    6: "safety",
    7: "expiration",
}
_OUTCOMES = {
    0: ("PUNT", "BLOCKED PUNT"),
    1: ("TD", "PASSING TD", "RUSHING TD", "PASSING TD TD", "RUSHING TD TD"),
    2: ("FG", "MADE FG", "FG GOOD"),
    3: ("INT", "FUMBLE", "DOWNS", "TURNOVER ON DOWNS", "POSS. ON DOWNS"),
    4: ("MISSED FG", "FG MISSED", "BLOCKED FG"),
    5: (
        "INT TD",
        "INT RETURN TOUCH",
        "FUMBLE RETURN TD",
        "FUMBLE TD",
        "PUNT TD",
        "PUNT RETURN TD",
        "PUNT RETURN TD TD",
        "TURNOVER ON DOWNS TD",
        "DOWNS TD",
        "BLOCKED PUNT TD",
        "BLOCKED FG (TD) TD",
        "MISSED FG TD",
        "FG MISSED TD",
    ),
    6: ("SF", "SAFETY"),
    7: ("END OF HALF", "END OF GAME", "END OF 4TH QUARTER", "END OF QUARTER"),
}
_CLASS_BY_OUTCOME = {
    name: index for index, outcomes in _OUTCOMES.items() for name in outcomes
}
_NOT_POSSESSIONS = {
    "KICKOFF",
    "KICKOFF RETURN TD",
    "KICK RETURN TD",
    "2PT",
    "2PT TD",
    "MISSED PAT RETURN",
    "POSSESSION (FOR OT DRIVES)",
}
_PACE_HISTORY = [
    f"{side}_{metric}"
    for side in ("home", "away")
    for metric in ("prior_pace", "points_per_drive", "allowed_per_drive", "prior_games")
]
_DRIVE_HISTORY = [
    f"{side}_{metric}"
    for side in ("offense", "defense")
    for metric in ("prior_pace", "points_per_drive", "allowed_per_drive", "prior_games")
]
_DRIVE_STATE = [
    "field_position",
    "period",
    "game_seconds_remaining",
    "offense_lead",
    "home_on_offense",
    "neutral",
    "interconference",
]

PACE_VARIANTS = {
    "d01_fixed_pace": ("mean", []),
    "d01_poisson_pace": ("poisson", [*_PACE_HISTORY, "neutral", "interconference"]),
    "d01_catboost_pace": ("catboost", [*_PACE_HISTORY, "neutral", "interconference"]),
}
DRIVE_VARIANTS = {
    "d02_field_empirical": ("empirical", ["field_bucket"]),
    "d02_drive_logistic": ("logistic", [*_DRIVE_STATE, *_DRIVE_HISTORY]),
    "d02_drive_catboost": ("catboost", [*_DRIVE_STATE, *_DRIVE_HISTORY]),
}

_GAME_FIELDS = [
    *KEY,
    "scheduled_utc",
    "decision_at",
    "available_at",
    "home_id",
    "away_id",
    "home_score",
    "away_score",
    "neutral",
    "interconference",
]
_PACE_SCHEMA = {
    **dict.fromkeys([*KEY, "home_id", "away_id", "regulation_total"], pl.Int64),
    "target": pl.Float64,
    **dict.fromkeys(_PACE_HISTORY, pl.Float64),
    "neutral": pl.Int64,
    "interconference": pl.Int64,
    "history_at": UTC,
}
_DRIVE_SCHEMA = {
    **dict.fromkeys(KEY, pl.Int64),
    "drive_id": pl.String,
    "target": pl.Int64,
    **dict.fromkeys([*_DRIVE_STATE, "field_bucket"], pl.Int64),
    **dict.fromkeys(_DRIVE_HISTORY, pl.Float64),
    "history_at": UTC,
}


def _eligible(games, counts):
    if not set(_GAME_FIELDS) <= set(games.columns):
        raise ContractError("invalid_possession_cohort", "games")
    games = games.select(_GAME_FIELDS)
    for column in ("scheduled_utc", "decision_at", "available_at"):
        dtype = games.schema[column]
        if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC":
            raise ContractError("invalid_possession_clock", column)
    if games["game_id"].n_unique() != games.height:
        raise ContractError("duplicate_possession_game", "game_id")
    valid = (
        (pl.col("decision_at") < pl.col("scheduled_utc"))
        & (pl.col("available_at") > pl.col("scheduled_utc"))
        & (pl.col("home_id") != pl.col("away_id"))
        & pl.all_horizontal(pl.col("season", "game_id", "home_id", "away_id") > 0)
        & pl.all_horizontal(pl.col("home_score", "away_score") >= 0)
        & pl.col("neutral").is_not_null()
    )
    return _keep(games, valid, counts, "invalid_game_context")


def _keep(frame, predicate, counts, reason):
    valid = frame.filter(predicate.fill_null(False))
    if removed := frame.height - valid.height:
        counts[reason] += removed
    return valid


def _clock(name):
    source = pl.col(name)
    pattern = r"^(\d{1,2}):([0-5]\d)$"
    return source.str.extract(pattern, 1).cast(
        pl.Int64, strict=False
    ) * 60 + source.str.extract(pattern, 2).cast(pl.Int64, strict=False)


def _play_start(path, cohort):
    plays = (
        pl.scan_parquet(path)
        .select(
            *DRIVE_KEY,
            "game_play_number",
            "period",
            "clock_minutes",
            "clock_seconds",
            "start_yards_to_endzone",
            "start_home_score",
            "start_away_score",
            "pos_team_id",
            "orig_play_type",
            "touchdown",
        )
        .join(cohort.select(KEY).lazy(), on=KEY, how="semi")
        .with_columns(
            (pl.col("clock_minutes") * 60 + pl.col("clock_seconds")).alias("_clock")
        )
        .sort("game_play_number")
        .collect()
    )
    starts = (
        plays.filter(pl.col("drive_id").is_not_null())
        .group_by(DRIVE_KEY)
        .agg(
            pl.col("period").first().alias("_period"),
            pl.col("_clock").first(),
            pl.col("start_yards_to_endzone").first().alias("_yards_to_end"),
            pl.col("start_home_score").first().alias("_home_start"),
            pl.col("start_away_score").first().alias("_away_start"),
            pl.col("pos_team_id").first().alias("_owner"),
        )
    )
    evidence = plays.group_by(KEY).agg(
        pl.col("period")
        .filter(pl.col("period").is_between(1, 4))
        .n_unique()
        .alias("_quarters"),
        pl.col("_clock").filter(pl.col("period") == 4).min().alias("_last_q4_play"),
        pl.col("start_home_score")
        .filter(pl.col("period") == 4)
        .last()
        .alias("_last_reg_home"),
        pl.col("start_away_score")
        .filter(pl.col("period") == 4)
        .last()
        .alias("_last_reg_away"),
        (
            pl.col("touchdown").fill_null(False)
            | pl.col("orig_play_type")
            .str.to_lowercase()
            .str.contains(
                r"touchdown|field goal good|extra point good|safety|conversion"
            )
            .fill_null(False)
        )
        .filter(pl.col("period") == 4)
        .last()
        .alias("_last_reg_scoring"),
        (pl.col("period") > 4).any().alias("_has_ot_play"),
        pl.col("period").filter(pl.col("period") > 4).first().alias("_ot_period"),
        pl.col("start_home_score")
        .filter(pl.col("period") > 4)
        .first()
        .alias("_ot_home"),
        pl.col("start_away_score")
        .filter(pl.col("period") > 4)
        .first()
        .alias("_ot_away"),
    )
    return starts, evidence


def _regulation(path, cohort, evidence, counts):
    all_drives = (
        pl.scan_parquet(path)
        .select(
            *DRIVE_KEY,
            "team_id",
            "result",
            "start_period",
            "end_period",
            "start_clock",
            "end_clock",
        )
        .join(
            cohort.select(*KEY, "home_id", "away_id").lazy(),
            on=KEY,
            how="inner",
            validate="m:1",
        )
        .with_columns(
            _clock("start_clock").alias("_start"), _clock("end_clock").alias("_end")
        )
        .collect()
    )
    if all_drives.select(pl.struct(DRIVE_KEY).n_unique()).item() != all_drives.height:
        raise ContractError("duplicate_archive_drive", "drive_id")
    overtime = all_drives.group_by(KEY).agg(
        ((pl.col("start_period") > 4) | (pl.col("end_period") > 4))
        .any()
        .alias("_has_ot_drive")
    )
    candidates = (
        all_drives.filter(
            (~pl.col("result").is_in(_NOT_POSSESSIONS).fill_null(False))
            & (~(pl.col("start_period") > 4).fill_null(False))
        )
        .with_columns(
            pl.col("result")
            .replace_strict(_CLASS_BY_OUTCOME, default=None, return_dtype=pl.Int64)
            .alias("_target")
        )
        .with_columns(
            pl.when(
                pl.col("_target").is_null()
                & pl.col("end_period").is_in([2, 4])
                & (pl.col("_end") == 0)
            )
            .then(pl.lit(7))
            .otherwise("_target")
            .alias("_target")
        )
    )
    valid_clock = (
        pl.col("start_period").is_between(1, 4)
        & pl.col("_start").is_between(0, 900)
        & (pl.col("end_clock").is_null() | pl.col("_end").is_between(0, 900))
        & (
            pl.col("end_period").is_null()
            | (
                pl.col("end_period").is_between(pl.col("start_period"), 4)
                & (
                    ((pl.col("end_period") - 1) // 2)
                    == ((pl.col("start_period") - 1) // 2)
                )
            )
        )
        & (
            (pl.col("end_period") != pl.col("start_period"))
            | (pl.col("_end").is_null() | (pl.col("_end") <= pl.col("_start")))
        ).fill_null(True)
    )
    valid = (
        valid_clock
        & pl.col("drive_id").is_not_null()
        & (pl.col("drive_id").str.len_chars() > 0)
        & (
            (pl.col("team_id") == pl.col("home_id"))
            | (pl.col("team_id") == pl.col("away_id"))
        )
    )
    takes = candidates.with_columns(valid.fill_null(False).alias("_valid"))
    if bad := takes.filter(~pl.col("_valid")).height:
        counts["malformed_drive"] += bad
    if unknown := takes.filter(pl.col("_target").is_null()).height:
        counts["unknown_drive_result"] += unknown
    summary = takes.group_by(KEY).agg(
        pl.len().alias("_possessions"),
        (pl.col("_valid") & pl.col("_target").is_not_null()).all().alias("_clock_ok"),
        (pl.col("team_id") == pl.col("home_id")).sum().alias("_home_drives"),
        (pl.col("team_id") == pl.col("away_id")).sum().alias("_away_drives"),
        pl.col("_start").filter(pl.col("start_period") == 1).max().alias("_first_q1"),
        pl.col("_start").filter(pl.col("start_period") == 3).max().alias("_first_q3"),
        pl.col("_end").filter(pl.col("end_period") == 4).min().alias("_last_q4_drive"),
    )
    complete = (
        cohort.join(summary, on=KEY, how="left", validate="1:1")
        .join(evidence, on=KEY, how="left", validate="1:1")
        .join(overtime, on=KEY, how="left", validate="1:1")
    )
    complete = _keep(
        complete,
        pl.col("_possessions").is_not_null() & pl.col("_quarters").is_not_null(),
        counts,
        "missing_event_game",
    )
    complete = _keep(
        complete,
        pl.col("_clock_ok")
        & (pl.col("_home_drives") > 0)
        & (pl.col("_away_drives") > 0)
        & (pl.col("_quarters") == 4)
        & (pl.col("_first_q1") >= 600)
        & (pl.col("_first_q3") >= 600)
        & (pl.min_horizontal("_last_q4_drive", "_last_q4_play") <= 45),
        counts,
        "incomplete_regulation_game",
    )
    has_ot = pl.col("_has_ot_play") | pl.col("_has_ot_drive")
    delta_home = pl.col("home_score") - pl.col("_last_reg_home")
    delta_away = pl.col("away_score") - pl.col("_last_reg_away")
    known_final = (
        (delta_home >= 0)
        & (delta_away >= 0)
        & (
            ((delta_home + delta_away) == 0)
            | (pl.col("_last_reg_scoring") & ((delta_home + delta_away) <= 8))
        )
    )
    complete = _keep(
        complete,
        (~has_ot & known_final)
        | (
            has_ot
            & (pl.col("_ot_period") == 5)
            & (pl.col("_ot_home") == pl.col("_ot_away"))
            & (pl.col("_ot_home") >= 0)
            & (pl.col("_ot_home") <= pl.col("home_score"))
            & (pl.col("_ot_away") <= pl.col("away_score"))
        ),
        counts,
        "unknown_regulation_score",
    ).with_columns(
        pl.when(has_ot).then("_ot_home").otherwise("home_score").alias("_reg_home"),
        pl.when(has_ot).then("_ot_away").otherwise("away_score").alias("_reg_away"),
    )
    return complete, takes.filter(pl.col("_valid")).join(
        complete.select(KEY), on=KEY, how="semi"
    )


@dataclass
class _Team:
    games: int = 0
    possessions: int = 0
    offensive: int = 0
    defensive: int = 0
    scored: int = 0
    allowed: int = 0
    latest: object = None

    def add(self, own, opponent, scored, allowed, known_at):
        self.games += 1
        self.possessions += own + opponent
        self.offensive += own
        self.defensive += opponent
        self.scored += scored
        self.allowed += allowed
        self.latest = known_at

    def features(self, side):
        return {
            side + "_prior_pace": self.possessions / self.games if self.games else None,
            side + "_points_per_drive": self.scored / self.offensive
            if self.offensive
            else None,
            side + "_allowed_per_drive": self.allowed / self.defensive
            if self.defensive
            else None,
            side + "_prior_games": float(self.games),
        }


def _pace(complete):
    events = iter(complete.sort("available_at", "game_id").iter_rows(named=True))
    pending = next(events, None)
    teams = defaultdict(_Team)
    pace = []
    for row in complete.sort("decision_at", "game_id").iter_rows(named=True):
        while pending is not None and pending["available_at"] < row["decision_at"]:
            home, away = teams[pending["home_id"]], teams[pending["away_id"]]
            h, a = pending["_home_drives"], pending["_away_drives"]
            hp, ap = pending["_reg_home"], pending["_reg_away"]
            home.add(h, a, hp, ap, pending["available_at"])
            away.add(a, h, ap, hp, pending["available_at"])
            pending = next(events, None)
        home, away = teams[row["home_id"]], teams[row["away_id"]]
        known = max(
            (when for when in (home.latest, away.latest) if when is not None),
            default=None,
        )
        pace.append(
            {
                **{
                    key: row[key]
                    for key in (
                        *KEY,
                        "home_id",
                        "away_id",
                        "neutral",
                        "interconference",
                    )
                },
                **home.features("home"),
                **away.features("away"),
                "history_at": known,
                "target": float(row["_possessions"]),
                "regulation_total": row["_reg_home"] + row["_reg_away"],
            }
        )
    return pl.DataFrame(pace, schema=_PACE_SCHEMA)


def _drive_features(drives, starts, pace, counts):
    # Attach only the first source play, and only when its clock, quarter and
    # possession agree with the explicit drive start. No later-play fallback.
    drives = drives.join(starts, on=DRIVE_KEY, how="left", validate="1:1")
    drives = _keep(
        drives,
        pl.col("_target").is_not_null(),
        counts,
        "unknown_drive_result",
    )
    drives = _keep(
        drives,
        (pl.col("_start") == pl.col("_clock"))
        & (pl.col("start_period") == pl.col("_period"))
        & (pl.col("team_id") == pl.col("_owner"))
        & pl.col("_yards_to_end").is_between(1, 99)
        & (pl.col("_home_start") >= 0)
        & (pl.col("_away_start") >= 0),
        counts,
        "missing_verified_drive_start",
    )
    tracks = pace.select(
        *KEY, "neutral", "interconference", "history_at", *_PACE_HISTORY
    )
    on_home = pl.col("team_id") == pl.col("home_id")
    history = []
    for metric in (
        "prior_pace",
        "points_per_drive",
        "allowed_per_drive",
        "prior_games",
    ):
        home, away = pl.col(f"home_{metric}"), pl.col(f"away_{metric}")
        history.extend(
            [
                pl.when(on_home).then(home).otherwise(away).alias(f"offense_{metric}"),
                pl.when(on_home).then(away).otherwise(home).alias(f"defense_{metric}"),
            ]
        )
    return (
        drives.join(tracks, on=KEY, how="inner", validate="m:1")
        .select(
            *DRIVE_KEY,
            pl.col("_target").alias("target"),
            (100 - pl.col("_yards_to_end")).alias("field_position"),
            ((100 - pl.col("_yards_to_end")) // 10).alias("field_bucket"),
            pl.col("start_period").alias("period"),
            ((4 - pl.col("start_period")) * 900 + pl.col("_start")).alias(
                "game_seconds_remaining"
            ),
            pl.when(on_home)
            .then(pl.col("_home_start") - pl.col("_away_start"))
            .otherwise(pl.col("_away_start") - pl.col("_home_start"))
            .alias("offense_lead"),
            on_home.cast(pl.Int64).alias("home_on_offense"),
            "neutral",
            "interconference",
            *history,
            "history_at",
        )
        .cast(_DRIVE_SCHEMA)
        .sort(*DRIVE_KEY)
    )


def build(
    tables: Path, games: pl.DataFrame, *, exclusions: dict | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build two research cohorts, optionally populating explicit exclusion counts.

    The 45-second end-of-game window accommodates the final timed snap and
    clock runoff. Older records without enough regulation evidence are excluded.
    Team history uses complete regulation games before the pregame cutoff.
    """
    tables = Path(tables)
    if (tables / "football").is_dir():
        tables = tables / "football"
    counts = Counter()
    cohort = _eligible(games, counts)
    starts, evidence = _play_start(tables / "plays.parquet", cohort)
    complete, drives = _regulation(tables / "drives.parquet", cohort, evidence, counts)
    pace = _pace(complete)
    outcomes = _drive_features(drives, starts, pace, counts)
    if exclusions is not None:
        exclusions.update(sorted(counts.items()))
    return pace.sort(*KEY), outcomes
