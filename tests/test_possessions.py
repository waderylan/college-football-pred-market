from datetime import UTC, datetime, timedelta

import polars as pl

from satlab.domains.cfb.possessions import (
    DRIVE_CLASSES,
    DRIVE_VARIANTS,
    PACE_VARIANTS,
    build,
)


def _setup():
    games, drives, plays = [], [], []
    for i in range(1, 6):
        at = datetime(2025, 9, i, 18, tzinfo=UTC)
        games.append(
            {
                "season": 2025,
                "game_id": i,
                "scheduled_utc": at,
                "decision_at": at - timedelta(minutes=90),
                "available_at": at + timedelta(hours=12),
                "home_id": 1,
                "away_id": 2,
                "home_score": 14,
                "away_score": 7 if i == 3 else 0,
                "neutral": False,
                "interconference": None,
            }
        )
        for q in range(1, 5):
            owner, key = 1 if q in (1, 3) else 2, f"{i}-{q}"
            drives.append(
                {
                    "season": 2025,
                    "game_id": i,
                    "drive_id": key,
                    "team_id": owner,
                    "result": ("TD", "PUNT", "TD", "END OF GAME")[q - 1],
                    "start_period": q,
                    "end_period": 2
                    if i == 4 and q == 1
                    else 3
                    if i == 4 and q == 2
                    else q,
                    "start_clock": "15:00",
                    "end_clock": "0:00" if q == 4 else "1:00",
                }
            )
            plays.append(
                {
                    "season": 2025,
                    "game_id": i,
                    "drive_id": key,
                    "game_play_number": q,
                    "period": q,
                    "clock_minutes": 15,
                    "clock_seconds": 0,
                    "start_yards_to_endzone": 73,
                    "start_home_score": 7 * (q // 2),
                    "start_away_score": 7 if i == 3 and q > 2 else 0,
                    "pos_team_id": owner,
                    "orig_play_type": "Rush",
                    "touchdown": False,
                }
            )
        plays.append(
            dict(
                plays[-1], game_play_number=6, clock_minutes=0, start_yards_to_endzone=5
            )
        )
        if i == 3:
            plays[-1]["start_home_score"] = 7
            drives.append(
                dict(drives[-1], drive_id="3-ot", start_period=5, end_period=5)
            )
            plays.append(
                dict(
                    plays[-1],
                    drive_id="3-ot",
                    game_play_number=7,
                    period=5,
                    start_home_score=7,
                    start_away_score=7,
                )
            )
        if i == 5:
            plays[-1]["start_home_score"] = 0
    games[0]["available_at"] = games[1]["decision_at"]
    return games, drives, plays


def _run(folder, games, drives, plays):
    pl.DataFrame(drives).write_parquet(folder / "drives.parquet")
    pl.DataFrame(plays).write_parquet(folder / "plays.parquet")
    exclusions = {}
    a, b = build(folder, pl.DataFrame(games), exclusions=exclusions)
    return a, b, exclusions


def test_possessions_clock_regulation_and_asof_history(tmp_path):
    inputs = _setup()
    pace, outcomes, exclusions = _run(tmp_path, *inputs)
    assert pace.select("game_id", "target", "regulation_total").rows() == [
        (1, 4, 14),
        (2, 4, 14),
        (3, 4, 14),
    ]
    assert exclusions["incomplete_regulation_game"] == 1
    assert exclusions["unknown_regulation_score"] == 1
    assert exclusions["malformed_drive"] == 1
    one, two, three = pace.to_dicts()
    assert one["history_at"] is two["history_at"] is None
    assert two["home_prior_games"] == 0
    assert three["home_prior_games"] == 2
    assert three["home_prior_pace"] == 4
    assert three["home_points_per_drive"] == 7
    assert three["history_at"] == inputs[0][1]["available_at"]
    assert outcomes.height == 12
    (q4,) = outcomes.filter(pl.col("drive_id") == "1-4").to_dicts()
    assert (
        q4["field_position"],
        q4["field_bucket"],
        q4["game_seconds_remaining"],
        q4["offense_lead"],
    ) == (27, 2, 900, -14)
    assert DRIVE_CLASSES[q4["target"]] == "expiration"
    for frame, variants in ((pace, PACE_VARIANTS), (outcomes, DRIVE_VARIANTS)):
        assert all(
            set(cols) <= set(frame.columns) - {"target", "regulation_total"}
            for _, cols in variants.values()
        )


def test_possessions_ignores_later_play_and_future_result_mutations(tmp_path):
    games, drives, plays = _setup()
    a, b, _ = _run(tmp_path, games, drives, plays)
    games[2]["home_score"] = 42
    later = next(
        play for play in plays if play["game_id"] == 1 and play["game_play_number"] == 6
    )
    later["start_yards_to_endzone"] = 1
    c, d, _ = _run(tmp_path, games, drives, plays)
    assert a.filter(pl.col("game_id") < 3).equals(c.filter(pl.col("game_id") < 3))
    assert b.filter(pl.col("game_id") < 3).equals(d.filter(pl.col("game_id") < 3))
