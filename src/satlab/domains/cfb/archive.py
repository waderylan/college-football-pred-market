"""Project verified ESPN archive records into local football research tables."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from satlab.core.contracts import ContractError

UINT = pl.UInt64
INT = pl.Int64
KEY = ["season", "game_id"]
SCHEDULE = {
    "season": INT,
    "game_id": INT,
    "game_date": pl.String,
    "season_type": INT,
    "home_id": INT,
    "away_id": INT,
    "home_score": INT,
    "away_score": INT,
    "status": pl.String,
}
TEAMS = {
    "season": INT,
    "team_id": INT,
    "is_fbs": pl.Boolean,
    "is_exhibition": pl.Boolean,
    "is_all_star": pl.Boolean,
}
PLAY = {
    "season": INT,
    "game_id": INT,
    "id": pl.String,
    "game_play_number": INT,
    "period": INT,
    "homeTeamId": INT,
    "awayTeamId": INT,
    "homeFinalScore": INT,
    "awayFinalScore": INT,
    "clock.minutes": INT,
    "clock.seconds": INT,
    "pos_team_id": INT,
    "def_pos_team_id": INT,
    "start.down": INT,
    "start.distance": INT,
    "start.yardsToEndzone": INT,
    "start.homeScore": INT,
    "start.awayScore": INT,
    "statYardage": INT,
    "rusher_player_id": INT,
    "passer_player_id": INT,
    "receiver_player_id": INT,
    "rush": pl.Boolean,
    "pass": pl.Boolean,
    "pass_attempt": pl.Boolean,
    "completion": pl.Boolean,
    "sack": pl.Boolean,
    "touchdown": pl.Boolean,
    "fg_attempt": pl.Boolean,
    "change_of_pos_team": pl.Boolean,
    "drive.id": pl.String,
    "wallclock": pl.String,
    "orig_play_type": pl.String,
}
DRIVE = {
    "season": INT,
    "game_id": INT,
    "drive_id": pl.String,
    "team_id": INT,
    "result": pl.String,
    "yards": INT,
    "offensive_plays": INT,
    "is_score": pl.Boolean,
    "start_period": INT,
    "start_yard_line": INT,
    "start_clock": pl.String,
    "end_period": INT,
    "end_yard_line": INT,
    "end_clock": pl.String,
    "time_elapsed": pl.String,
    "n_plays": INT,
}
PLAY_RENAMES = {
    "id": "source_play_id",
    "drive.id": "drive_id",
    "wallclock": "wallclock_raw",
    "clock.minutes": "clock_minutes",
    "clock.seconds": "clock_seconds",
    "start.down": "start_down",
    "start.distance": "start_distance",
    "start.yardsToEndzone": "start_yards_to_endzone",
    "start.homeScore": "start_home_score",
    "start.awayScore": "start_away_score",
    "statYardage": "stat_yardage",
}
AUDIT = {
    "dataset": pl.String,
    "season": INT,
    "game_id": INT,
    "source_key": pl.String,
    "reason": pl.String,
    "count": UINT,
}


def _files(root, dataset):
    return sorted((root / f"espn_cfb_{dataset}").glob("*.parquet"))


def _file_season(path):
    match = re.search(r"_(\d{4})\.parquet$", path.name)
    if match is None:
        raise ContractError("invalid_archive_filename", path.name)
    return int(match.group(1))


def _projection(path, schema, required):
    raw = pl.scan_parquet(path)
    existing = set(raw.collect_schema().names())
    absent = required - existing
    if absent:
        raise ContractError("invalid_archive_schema", f"{path.name}.{min(absent)}")
    identity = {
        "season",
        "game_id",
        "home_id",
        "away_id",
        "team_id",
        "game_play_number",
        "home_score",
        "away_score",
        "period",
        "homeTeamId",
        "awayTeamId",
        "homeFinalScore",
        "awayFinalScore",
    }
    fields = []
    for key, dtype in schema.items():
        value = pl.col(key) if key in existing else pl.lit(None)
        if key in identity:
            value = value.cast(pl.String)
        fields.append(value.cast(dtype, strict=False).alias(key))
    return raw.select(
        *fields, pl.lit(_file_season(path), INT).alias("_file_season")
    ).collect()


def _all(paths, schema):
    return pl.concat([_projection(path, schema, set(schema)) for path in paths])


class _Audit:
    def __init__(self):
        self.parts = []

    def separate(self, frame, dataset, source, reason):
        marked = frame.with_columns(reason.alias("reason"))
        removed = marked.filter(pl.col("reason").is_not_null())
        if removed.height:
            self.parts.append(
                removed.select(
                    pl.lit(dataset).alias("dataset"),
                    pl.col("season"),
                    pl.col("game_id")
                    if "game_id" in removed.columns
                    else pl.lit(None, INT).alias("game_id"),
                    pl.col(source).cast(pl.String).alias("source_key"),
                    pl.col("reason"),
                )
                .group_by(*list(AUDIT)[:-1])
                .len(name="count")
                .cast(AUDIT)
            )
        return marked.filter(pl.col("reason").is_null()).drop("reason")

    def deduplicate(self, frame, dataset, source, keys):
        unique = frame.unique()
        if frame.height > unique.height:
            self.parts.append(
                pl.DataFrame(
                    [
                        {
                            "dataset": dataset,
                            "season": None,
                            "game_id": None,
                            "source_key": None,
                            "reason": "duplicate_exact",
                            "count": frame.height - unique.height,
                        }
                    ],
                    schema=AUDIT,
                )
            )
        return self.separate(
            unique,
            dataset,
            source,
            pl.when(pl.len().over(keys) > 1).then(pl.lit("conflicting_identity")),
        )

    def frame(self):
        if not self.parts:
            return pl.DataFrame(schema=AUDIT)
        return (
            pl.concat(self.parts)
            .group_by(*list(AUDIT)[:-1])
            .agg(pl.col("count").sum())
            .sort(list(AUDIT)[:-1])
        )


def _season_error():
    return pl.col("season").is_null() | (pl.col("season") != pl.col("_file_season"))


def _bad_id(*keys):
    return pl.any_horizontal(
        *[pl.col(key).is_null() | (pl.col(key) < 1) for key in keys]
    )


def _games(root, audit):
    schedules = _files(root, "schedules")
    team_files = _files(root, "teams")
    if not schedules or not team_files:
        raise ContractError("missing_archive_input", "schedules/teams", 3)
    team = audit.separate(
        _all(team_files, TEAMS),
        "teams",
        "team_id",
        pl.when(_season_error())
        .then(pl.lit("season_mismatch"))
        .when(_bad_id("team_id"))
        .then(pl.lit("invalid_identity")),
    ).drop("_file_season")
    team = audit.deduplicate(team, "teams", "team_id", ["season", "team_id"])
    games = audit.separate(
        _all(schedules, SCHEDULE),
        "schedules",
        "game_id",
        pl.when(_season_error())
        .then(pl.lit("season_mismatch"))
        .when(_bad_id("game_id"))
        .then(pl.lit("invalid_identity")),
    ).drop("_file_season")
    games = audit.deduplicate(games, "schedules", "game_id", ["game_id"])
    for side in ("home", "away"):
        lookup = team.rename(
            {
                "team_id": f"{side}_id",
                "is_fbs": f"{side}_fbs",
                "is_exhibition": f"{side}_exhibition",
                "is_all_star": f"{side}_all_star",
            }
        )
        games = games.join(
            lookup, on=["season", f"{side}_id"], how="left", validate="m:1"
        )
    games = games.with_columns(
        pl.col("game_date")
        .str.replace(
            r"(T\d{2}:\d{2})(Z|[+-]\d{2}:\d{2})$",
            "${1}:00${2}",
        )
        .str.to_datetime(format="%+", time_zone="UTC", strict=False)
        .alias("scheduled_utc")
    )
    classifications = [
        f"{side}_{kind}"
        for side in ("home", "away")
        for kind in ("fbs", "exhibition", "all_star")
    ]
    return (
        audit.separate(
            games,
            "schedules",
            "game_id",
            pl.when(
                _bad_id("home_id", "away_id") | (pl.col("home_id") == pl.col("away_id"))
            )
            .then(pl.lit("invalid_participants"))
            .when(pl.col("scheduled_utc").is_null())
            .then(pl.lit("invalid_kickoff"))
            .when(~pl.col("season_type").is_in([2, 3]).fill_null(False))
            .then(pl.lit("out_of_scope_season_type"))
            .when(pl.any_horizontal(pl.col(classifications).is_null()))
            .then(pl.lit("unknown_team_classification"))
            .when(~(pl.col("home_fbs") & pl.col("away_fbs")))
            .then(pl.lit("non_fbs_game"))
            .when(
                pl.any_horizontal(
                    "home_exhibition",
                    "away_exhibition",
                    "home_all_star",
                    "away_all_star",
                )
            )
            .then(pl.lit("exhibition_game"))
            .when((pl.col("status") != "STATUS_FINAL").fill_null(True))
            .then(pl.lit("not_final"))
            .when(
                pl.any_horizontal(
                    pl.col("home_score", "away_score").is_null()
                    | (pl.col("home_score", "away_score") < 0)
                )
            )
            .then(pl.lit("invalid_final_score")),
        )
        .select(*KEY, "scheduled_utc", "home_id", "away_id", "home_score", "away_score")
        .sort("season", "scheduled_utc", "game_id")
    )


def _participant_mismatch(field):
    value = pl.col(field)
    return (
        value.is_not_null()
        & (value != pl.col("home_id"))
        & (value != pl.col("away_id"))
    )


def _events(paths, dataset, games, audit):
    is_play = dataset == "pbp"
    identity = "game_play_number" if is_play else "drive_id"
    schema = PLAY if is_play else DRIVE
    required = (
        {*KEY, identity, "id", "period", "homeTeamId", "awayTeamId"}
        if is_play
        else {*KEY, identity, "team_id"}
    )
    rows = pl.concat([_projection(path, schema, required) for path in paths]).join(
        games, on=KEY, how="left", validate="m:1"
    )
    rows = audit.separate(
        rows,
        dataset,
        identity,
        pl.when(_season_error())
        .then(pl.lit("season_mismatch"))
        .when(_bad_id("game_id"))
        .then(pl.lit("invalid_identity"))
        .when(pl.col("home_id").is_null())
        .then(pl.lit("game_not_in_cohort")),
    ).drop("_file_season")
    if is_play:
        conflicts = (
            rows.filter(
                (pl.col("homeTeamId") != pl.col("home_id"))
                | (pl.col("awayTeamId") != pl.col("away_id"))
                | (pl.col("homeFinalScore") != pl.col("home_score"))
                | (pl.col("awayFinalScore") != pl.col("away_score"))
            )
            .select(KEY)
            .unique()
            .with_columns(pl.lit(True).alias("_conflict"))
        )
        rows = rows.join(conflicts, on=KEY, how="left", validate="m:1")
        reason = (
            pl.when(pl.col("_conflict").fill_null(False))
            .then(pl.lit("game_participant_or_final_conflict"))
            .when(pl.col("homeTeamId").is_null() | pl.col("awayTeamId").is_null())
            .then(pl.lit("missing_play_participants"))
            .when(
                _bad_id(identity, "period")
                | pl.col("id").is_null()
                | (pl.col("id").str.strip_chars() == "")
            )
            .then(pl.lit("invalid_play_identity"))
            .when(
                _participant_mismatch("pos_team_id")
                | _participant_mismatch("def_pos_team_id")
            )
            .then(pl.lit("invalid_possession_team"))
        )
        rows = audit.separate(rows, dataset, identity, reason).select(*PLAY)
        rows = audit.deduplicate(rows, dataset, identity, [*KEY, identity])
        rows = audit.deduplicate(rows, dataset, "id", [*KEY, "id"])
        return rows.drop(
            "homeTeamId", "awayTeamId", "homeFinalScore", "awayFinalScore"
        ).rename(PLAY_RENAMES)
    reason = (
        pl.when(
            pl.col("drive_id").is_null() | (pl.col("drive_id").str.strip_chars() == "")
        )
        .then(pl.lit("invalid_drive_identity"))
        .when(_bad_id("team_id") | _participant_mismatch("team_id"))
        .then(pl.lit("invalid_possession_team"))
    )
    rows = audit.separate(rows, dataset, identity, reason).select(*DRIVE)
    return audit.deduplicate(rows, dataset, identity, [*KEY, identity])


def _clean_fields(rows, dataset, folder, season, changes):
    """Null unusable fields without removing other evidence from the play or drive."""
    if dataset == "pbp":
        bounds = {
            "clock_minutes": (0, 15),
            "clock_seconds": (0, 59),
            "start_down": (1, 4),
            "start_distance": (0, 100),
            "start_yards_to_endzone": (0, 100),
            "stat_yardage": (-110, 110),
        }
        valid = {
            name: pl.col(name) > 0
            for name in ("passer_player_id", "receiver_player_id", "rusher_player_id")
        }
        valid.update(
            {
                name: pl.col(name) >= 0
                for name in ("start_home_score", "start_away_score")
            }
        )
        drive_path = folder / f"drives-{season}.parquet"
        if drive_path.exists():
            keys = [*KEY, "drive_id"]
            ref = pl.read_parquet(drive_path, columns=keys).with_columns(
                pl.lit(True).alias("_linked")
            )
            rows = rows.join(ref, on=keys, how="left", validate="m:1")
            valid["drive_id"] = pl.col("_linked").fill_null(False)
        else:
            valid["drive_id"] = pl.lit(False)
    else:
        bounds = {
            "start_yard_line": (0, 100),
            "end_yard_line": (0, 100),
            "yards": (-150, 150),
            "n_plays": (1, 60),
            "offensive_plays": (0, 60),
        }
        valid = {name: pl.col(name) > 0 for name in ("start_period", "end_period")}
        valid.update(
            {
                name: pl.col(name).str.contains(r"^(?:[01]?\d:[0-5]\d)$")
                & (
                    pl.col(name).str.split(":").list.first().cast(INT, strict=False)
                    <= 15
                )
                for name in ("start_clock", "end_clock")
            }
        )
        valid["time_elapsed"] = pl.col("time_elapsed").str.contains(
            r"^[0-5]?\d:[0-5]\d$"
        )
    valid.update(
        {name: pl.col(name).is_between(*limits) for name, limits in bounds.items()}
    )
    counts = rows.select(
        *[
            (pl.col(k).is_not_null() & ~v.fill_null(False)).sum().alias(k)
            for k, v in valid.items()
        ]
    ).row(0, named=True)
    changes.update({f"{dataset}.{k}": v for k, v in counts.items() if v})
    return rows.with_columns(
        *[pl.when(v).then(pl.col(k)).alias(k) for k, v in valid.items()]
    ).drop("_linked", strict=False)


def _event_table(root, folder, dataset, games, audit, changes):
    parts = []
    by_season = defaultdict(list)
    for path in _files(root, dataset):
        by_season[_file_season(path)].append(path)
    for season, paths in sorted(by_season.items()):
        part = folder / f"{dataset}-{season}.parquet"
        rows = _events(paths, dataset, games, audit)
        _clean_fields(rows, dataset, folder, season, changes).write_parquet(part)
        parts.append(part)
    if parts:
        return pl.scan_parquet(parts)
    if dataset == "drives":
        return pl.DataFrame(schema=DRIVE).lazy()
    drop = {"homeTeamId", "awayTeamId", "homeFinalScore", "awayFinalScore"}
    return pl.DataFrame(
        schema={
            PLAY_RENAMES.get(key, key): value
            for key, value in PLAY.items()
            if key not in drop
        }
    ).lazy()


def _crosscheck(games, root, audit):
    """Compare repeated final fields, without summing incomplete overtime periods."""
    paths = sorted((root / "ncaa/ncaa_mfb_linescore").glob("*.parquet"))
    if not paths:
        return games.with_columns(pl.lit(False).alias("ncaa_confirmed"))
    scores = (
        pl.scan_parquet(paths)
        .select(
            "season",
            pl.col("espn_game_id").cast(INT, strict=False).alias("game_id"),
            "contest_id",
            "home_away",
            "final",
        )
        .drop_nulls()
        .unique()
        .collect()
    )
    checks = scores.group_by(KEY).agg(
        pl.col("contest_id").n_unique().alias("contests"),
        *[
            pl.col("final").filter(pl.col("home_away") == side).alias(side)
            for side in ("home", "away")
        ],
    )
    linked = games.join(checks, on=KEY, how="left", validate="1:1")
    conflict = pl.col("contests") > 1
    complete = pl.col("contests") == 1
    for side in ("home", "away"):
        values = pl.col(side)
        conflict |= (values.list.len() > 1) | (
            values.list.first() != pl.col(f"{side}_score")
        )
        complete &= values.list.len() == 1
    return (
        audit.separate(
            linked,
            "schedules",
            "game_id",
            pl.when(conflict).then(pl.lit("ncaa_final_conflict")),
        )
        .with_columns(complete.fill_null(False).alias("ncaa_confirmed"))
        .drop("contests", "home", "away")
        .sort("season", "scheduled_utc", "game_id")
    )


def build_football(root: Path, out: Path) -> dict:
    """Build isolated archive tables with known game, event and label coverage."""
    source = Path(root) / "sportsdataverse"
    out = Path(out).resolve()
    if not out.is_dir() or any(out.iterdir()):
        raise ContractError("archive_output_not_empty", "out")
    audit = _Audit()
    checked = _crosscheck(_games(source, audit), Path(root), audit)
    games = checked.drop("ncaa_confirmed")
    with TemporaryDirectory(dir=out.parent) as temp:
        temp = Path(temp)
        stage = temp / "archive"
        stage.mkdir()
        games.drop("home_score", "away_score").write_parquet(stage / "games.parquet")
        games.select(*KEY, "home_score", "away_score").write_parquet(
            stage / "labels.parquet"
        )
        statistics = []
        changes = Counter()
        for dataset, output, identity in (
            ("drives", "drives", "drive_id"),
            ("pbp", "plays", "game_play_number"),
        ):
            events = _event_table(source, temp, dataset, games, audit, changes)
            events.sort(*KEY, identity).sink_parquet(stage / f"{output}.parquet")
            aggregations = [pl.len().alias(f"{output[:-1]}_rows")]
            if dataset == "pbp":
                aggregations.extend(
                    [
                        pl.col("wallclock_raw").count().alias("wallclock_rows"),
                        pl.col("passer_player_id").count().alias("passer_rows"),
                    ]
                )
            statistics.append(events.group_by(KEY).agg(*aggregations).collect())
        coverage = checked.select(*KEY, "ncaa_confirmed")
        for stats in statistics:
            coverage = coverage.join(stats, on=KEY, how="left", validate="1:1")
        coverage = coverage.with_columns(
            pl.col(
                "play_rows", "drive_rows", "wallclock_rows", "passer_rows"
            ).fill_null(0)
        )
        coverage = coverage.with_columns(
            (pl.col("play_rows") > 0).alias("has_plays"),
            (pl.col("drive_rows") > 0).alias("has_drives"),
        )
        coverage.write_parquet(stage / "coverage.parquet")
        excluded = audit.frame()
        excluded.write_parquet(stage / "quarantine.parquet")
        reasons = Counter()
        for row in excluded.iter_rows(named=True):
            reasons[row["reason"]] += row["count"]
        files = {}
        for artifact in sorted(stage.glob("*.parquet")):
            with artifact.open("rb") as stream:
                files[artifact.name] = {
                    "rows": pl.scan_parquet(artifact).select(pl.len()).collect().item(),
                    "bytes": artifact.stat().st_size,
                    "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                }
        result = {
            "games": games.height,
            "ncaa_confirmed": coverage["ncaa_confirmed"].sum(),
            "plays": files["plays.parquet"]["rows"],
            "drives": files["drives.parquet"]["rows"],
            "games_with_plays": coverage["has_plays"].sum(),
            "games_with_drives": coverage["has_drives"].sum(),
            "exclusions": dict(sorted(reasons.items())),
            "fields_set_null": dict(sorted(changes.items())),
            "files": files,
            "availability": "Historical archive; collection/receipt times not established. Wallclock is source event time, not availability.",
        }
        (stage / "manifest.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        for name in [*files, "manifest.json"]:
            (stage / name).rename(out / name)
    return result
