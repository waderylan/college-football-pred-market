from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from satlab.domains.cfb.passers import VARIANTS, build


def _games():
    mid = datetime(2025, 9, 20, 18, tzinfo=UTC)
    games = [
        (1, mid - timedelta(days=14), mid - timedelta(days=13)),
        (2, mid - timedelta(days=7), mid - timedelta(minutes=90)),
        (3, mid, mid + timedelta(hours=12)),
        (4, mid + timedelta(days=7), mid + timedelta(days=7, hours=12)),
    ]
    return pl.DataFrame(
        [
            {
                "season": 2025,
                "game_id": game,
                "scheduled_utc": kickoff,
                "home_id": 11,
                "away_id": 22,
                "decision_at": kickoff - timedelta(minutes=90),
                "available_at": available,
            }
            for game, kickoff, available in games
        ]
    )


def _pass(game, number, athlete, *, period=1, yards=10, completion=True, sack=False):
    return {
        "season": 2025,
        "game_id": game,
        "game_play_number": number,
        "pos_team_id": 11,
        "passer_player_id": athlete,
        "period": period,
        "stat_yardage": yards,
        "completion": completion,
        "pass_attempt": True,
        "sack": sack,
    }


def _write(tmp_path, plays):
    folder = tmp_path / "football"
    folder.mkdir(exist_ok=True)
    pl.DataFrame(plays).write_parquet(folder / "plays.parquet")


def test_passers_only_use_mature_history(tmp_path):
    plays = [
        _pass(1, 1, 9, yards=18),
        _pass(1, 2, 9, yards=0, completion=False),
        _pass(1, 3, 10, yards=2),
        _pass(2, 1, 21, yards=70),
        _pass(3, 1, 31),
        _pass(3, 2, 31),
        _pass(3, 3, 9, period=3),
        _pass(3, 4, 9, period=3),
        _pass(3, 5, 9, period=4),
        _pass(3, 6, 10, sack=True),
        _pass(4, 1, 10),
    ]
    games = _games()
    _write(tmp_path, plays)
    result = build(tmp_path, games)
    snapshot = result.filter((pl.col("game_id") == 3) & (pl.col("team_id") == 11))
    assert snapshot.select("candidate_id", "target").rows() == [(0, 1), (9, 0), (10, 0)]
    assert snapshot["carry_probability"].sum() == pytest.approx(1)
    starter = snapshot.filter(pl.col("candidate_id") == 9).row(0, named=True)
    assert starter["carry_probability"] == pytest.approx(1.2 / 2.4)
    assert starter["history_at"] == games["available_at"][0]
    assert starter["first_half_attempt_share"] == pytest.approx(2 / 3)
    assert starter["yards_per_attempt_shrunk"] == pytest.approx((280 + 18) / 42)
    assert starter["completion_rate_shrunk"] == pytest.approx((24.8 + 1) / 42)
    assert starter["replacement_yards_per_attempt"] == pytest.approx(
        (7 + 0.2 * (282 / 41)) / 1.2
    )

    follow = result.filter((pl.col("game_id") == 4) & (pl.col("team_id") == 11))
    assert follow.select("candidate_id", "target").rows() == [
        (0, 0),
        (9, 0),
        (10, 1),
        (21, 0),
        (31, 0),
    ]
    assert follow.filter(pl.col("candidate_id") == 9)["prior_attempts"].item() == 2

    # A newly visible alternative target changes the label only after every
    # feature and candidate has already been selected from the same history.
    _write(tmp_path, [*plays, _pass(3, 7, 9), _pass(3, 8, 9), _pass(3, 9, 9)])
    revised = build(tmp_path, games).filter(
        (pl.col("game_id") == 3) & (pl.col("team_id") == 11)
    )
    assert revised.drop("target").equals(snapshot.drop("target"))
    assert revised.select("candidate_id", "target").rows() == [(0, 0), (9, 1), (10, 0)]


def test_passers_unresolved_and_cold_start(tmp_path):
    _write(
        tmp_path,
        [
            _pass(1, 1, 9),
            _pass(1, 2, None),
            _pass(2, 1, 10),
            _pass(2, 2, 9),
            _pass(3, 1, 9, period=3),
            _pass(4, 1, 9),
        ],
    )
    result = build(tmp_path, _games())
    assert result.filter(pl.col("game_id") == 1).select(
        "candidate_id", "target"
    ).rows() == [(0, None), (0, None)]
    # On game 2 both recorded players attempted one pass. Player 10 went first
    # and was absent from the candidate set, so only unknown receives the label.
    assert result.filter((pl.col("game_id") == 2) & (pl.col("team_id") == 11)).select(
        "candidate_id", "target"
    ).rows() == [(0, 1), (9, 0)]
    assert result.filter(pl.col("game_id") == 3)["target"].null_count() == 3
    away = result.filter(pl.col("team_id") == 22)
    assert away["history_at"].null_count() == away.height
    assert away["carry_probability"].to_list() == [1.0] * 4
    assert away["replacement_yards_per_attempt"].to_list() == [7.0] * 4
    assert all(set(columns) <= set(result.columns) for _, columns in VARIANTS.values())
