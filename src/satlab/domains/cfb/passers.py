"""Pregame passer candidate forecasts using reconstructed game availability."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

_UNKNOWN = 0
_GAMES_BACK = 8
_MAX_AGE = timedelta(days=400)
_PRIOR_ATTEMPTS = 40
_PRIOR_YARDS_PER_ATTEMPT = 7.0
_PRIOR_COMPLETION = 0.62

_PASSER_COLUMNS = [
    "carry_probability",
    "unknown_candidate",
    "first_half_attempt_share",
    "prior_attempts",
    "recent_primary_count",
    "days_since_attempt",
    "observed_team_games",
]
_QUALITY_COLUMNS = [
    "yards_per_attempt_shrunk",
    "completion_rate_shrunk",
    "replacement_yards_per_attempt",
    "replacement_completion_rate",
    "yards_per_attempt_above_replacement",
]
VARIANTS = {
    "carry": ("carry", ["carry_probability"]),
    "passer_logistic": ("logistic", _PASSER_COLUMNS),
    "replacement_logistic": ("logistic", [*_PASSER_COLUMNS, *_QUALITY_COLUMNS]),
    "replacement_catboost": ("catboost", [*_PASSER_COLUMNS, *_QUALITY_COLUMNS]),
}
_ID_COLUMNS = ["season", "game_id", "team_id"]


@dataclass(frozen=True)
class _Passing:
    candidate_id: int
    attempts: int
    earliest: int | None
    yards: int
    yard_attempts: int
    completions: int
    completion_attempts: int


@dataclass(frozen=True)
class _Observation:
    kickoff: datetime
    available_at: datetime
    game_id: int
    passing: tuple[_Passing, ...]
    primary: int | None


def _primary(passing: tuple[_Passing, ...]) -> int | None:
    identified = sorted(
        (row for row in passing if row.candidate_id and row.earliest is not None),
        key=lambda row: (-row.attempts, row.earliest, row.candidate_id),
    )
    if not identified:
        return None
    unknown = sum(
        row.attempts for row in passing if not row.candidate_id or row.earliest is None
    )
    second = identified[1].attempts if len(identified) > 1 else 0
    if unknown and identified[0].attempts <= second + unknown:
        return None
    if len(identified) > 1 and (
        identified[0].attempts == second
        and identified[0].earliest == identified[1].earliest
    ):
        return None
    return identified[0].candidate_id


def _read_passing(tables: Path, sides: pl.DataFrame) -> dict:
    team = pl.col("pos_team_id").alias("team_id")
    player = pl.col("passer_player_id")
    yard = pl.col("stat_yardage")
    completion = pl.col("completion")
    passing = (
        pl.scan_parquet(tables / "football" / "plays.parquet")
        .filter(
            pl.col("period").is_in([1, 2]),
            pl.col("pass_attempt"),
            ~pl.col("sack").fill_null(False),
        )
        .select(
            "season",
            "game_id",
            team,
            "game_play_number",
            "stat_yardage",
            "completion",
            pl.when(player > 0).then(player).otherwise(_UNKNOWN).alias("candidate_id"),
        )
        .join(sides.select(_ID_COLUMNS).lazy(), on=_ID_COLUMNS, how="semi")
        .group_by(*_ID_COLUMNS, "candidate_id")
        .agg(
            pl.len().alias("attempts"),
            pl.col("game_play_number").min().alias("earliest"),
            yard.sum().alias("yards"),
            yard.count().alias("yard_attempts"),
            completion.sum().alias("completions"),
            completion.count().alias("completion_attempts"),
        )
        .collect()
    )
    out = defaultdict(list)
    for season, game, team, *values in passing.iter_rows():
        out[season, game, team].append(_Passing(*values))
    return out


def _candidate_rows(decision: datetime, history: list[_Observation]) -> list[dict]:
    # Each team's window is ordered by kickoff after filtering on availability.
    latest, stats, prior_starts = {}, defaultdict(lambda: [0] * 5), defaultdict(int)
    weights = defaultdict(float, {_UNKNOWN: 1.0})
    for lag, observation in enumerate(reversed(history)):
        if observation.primary is not None:
            prior_starts[observation.primary] += 1
            weights[observation.primary] += 0.7**lag
        for row in observation.passing:
            if not row.candidate_id:
                continue
            latest.setdefault(row.candidate_id, observation.kickoff)
            row_stats = stats[row.candidate_id]
            row_stats[0] += row.attempts
            row_stats[1] += row.yards
            row_stats[2] += row.yard_attempts
            row_stats[3] += row.completions
            row_stats[4] += row.completion_attempts
    for candidate in stats:
        weights[candidate] += 0.2
    weight_total = sum(weights.values())
    attempts = sum(stat[0] for stat in stats.values())
    quality = {}
    for candidate in weights:
        _, yards, yard_n, completed, completion_n = stats[candidate]
        quality[candidate] = (
            (yards + _PRIOR_YARDS_PER_ATTEMPT * _PRIOR_ATTEMPTS)
            / (yard_n + _PRIOR_ATTEMPTS),
            (completed + _PRIOR_COMPLETION * _PRIOR_ATTEMPTS)
            / (completion_n + _PRIOR_ATTEMPTS),
        )

    weighted_yards = sum(weights[c] * quality[c][0] for c in weights)
    weighted_completion = sum(weights[c] * quality[c][1] for c in weights)
    history_at = max((item.available_at for item in history), default=None)
    rows = []
    for candidate, weight in sorted(weights.items()):
        yard_rate, completion_rate = quality[candidate]
        other_weight = weight_total - weight
        replacement_yards = (
            (weighted_yards - weight * yard_rate) / other_weight
            if other_weight
            else _PRIOR_YARDS_PER_ATTEMPT
        )
        replacement_completion = (
            (weighted_completion - weight * completion_rate) / other_weight
            if other_weight
            else _PRIOR_COMPLETION
        )
        count = stats[candidate][0]
        rows.append(
            {
                "candidate_id": candidate,
                "history_at": history_at,
                "carry_probability": weight / weight_total,
                "unknown_candidate": int(candidate == _UNKNOWN),
                "first_half_attempt_share": count / attempts if attempts else 0.0,
                "prior_attempts": count,
                "recent_primary_count": prior_starts[candidate],
                "days_since_attempt": (
                    (decision - latest[candidate]).total_seconds() / 86400
                    if candidate in latest
                    else float(_MAX_AGE.days)
                ),
                "observed_team_games": len(history),
                "yards_per_attempt_shrunk": yard_rate,
                "completion_rate_shrunk": completion_rate,
                "replacement_yards_per_attempt": replacement_yards,
                "replacement_completion_rate": replacement_completion,
                "yards_per_attempt_above_replacement": yard_rate - replacement_yards,
            }
        )
    return rows


def _team_sides(games: pl.DataFrame) -> pl.DataFrame:
    keys = ["season", "game_id", "scheduled_utc", "decision_at", "available_at"]
    sides = pl.concat(
        [
            games.select(*keys, pl.col(side).alias("team_id"))
            for side in ("home_id", "away_id")
        ]
    )
    if (
        games["game_id"].n_unique() != games.height
        or any(sides.null_count().row(0))
        or sides.filter(
            (pl.col("decision_at") >= pl.col("scheduled_utc"))
            | (pl.col("available_at") <= pl.col("scheduled_utc"))
        ).height
        or sides.n_unique(_ID_COLUMNS) != sides.height
    ):
        raise ValueError("invalid passer game key or timing")
    return sides


def build(tables: Path, games: pl.DataFrame) -> pl.DataFrame:
    """Return pregame candidates and a first-half primary-passer target.

    The candidate set is internal to each team and uses recent archived passing
    available strictly before the decision. ID 0 represents an identified
    primary passer absent from that historical candidate set. Unresolvable
    targets are null for every candidate of that game-team.
    """
    sides = _team_sides(games)
    archive = _read_passing(tables, sides)
    decisions = defaultdict(list)
    observations = defaultdict(list)
    for season, game, kickoff, decision, available, team in sides.iter_rows():
        passing = tuple(archive.get((season, game, team), ()))
        primary = _primary(passing)
        decisions[team].append((decision, season, game, primary))
        if passing:
            observations[team].append(
                _Observation(kickoff, available, game, passing, primary)
            )

    rows = []
    for team, queries in decisions.items():
        ordered = sorted(
            observations[team], key=lambda item: (item.available_at, item.game_id)
        )
        available_history, offset = [], 0
        for decision, season, game, primary in sorted(queries):
            while offset < len(ordered) and ordered[offset].available_at < decision:
                available_history.append(ordered[offset])
                offset += 1
            active = [
                item
                for item in available_history
                if item.kickoff >= decision - _MAX_AGE
            ]
            available_history = active
            active = sorted(active, key=lambda item: (item.kickoff, item.game_id))[
                -_GAMES_BACK:
            ]
            candidates = _candidate_rows(decision, active)
            target = (
                primary
                if primary in {row["candidate_id"] for row in candidates}
                else _UNKNOWN
            )
            for row in candidates:
                rows.append(
                    {
                        "season": season,
                        "game_id": game,
                        "team_id": team,
                        "target": int(row["candidate_id"] == target)
                        if primary is not None
                        else None,
                        **row,
                    }
                )
    schema = {
        **dict.fromkeys([*_ID_COLUMNS, "candidate_id", "target"], pl.Int64),
        "history_at": pl.Datetime("us", "UTC"),
        **dict.fromkeys(_PASSER_COLUMNS + _QUALITY_COLUMNS, pl.Float64),
    }
    return pl.DataFrame(rows, schema=schema).sort(*_ID_COLUMNS, "candidate_id")
