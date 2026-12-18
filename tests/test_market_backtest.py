from datetime import UTC, datetime, timedelta

import polars as pl

from satlab.domains.cfb.market_backtest import (
    at_checkpoints,
    match_games,
    ordered_states,
)

START = datetime(2026, 9, 12, 18, tzinfo=UTC)


def test_market_backtest_requires_both_teams_and_unique_game():
    teams = pl.DataFrame(
        {"team_id": [1, 2, 3], "school": ["North State", "Central", "West Tech"]}
    )
    games = pl.DataFrame(
        {
            "game_id": [25, 26],
            "home_id": [1, 1],
            "away_id": [2, 3],
            "scheduled_utc": [START, START],
        }
    )
    market = pl.DataFrame(
        {
            "market_id": ["a", "a", "b", "b"],
            "outcome": ["CENTRAL", "North-State", "West Tech", "Unknown"],
            "outcome_index": [0, 1, 0, 1],
            "provider_scheduled_game_start_utc": [START] * 4,
            "condition_id": ["ca", "ca", "cb", "cb"],
            "event_slug": ["ea", "ea", "eb", "eb"],
            "token_id": ["away", "home", "other", "unmatched"],
        }
    )
    matches, excluded = match_games(games, market, teams)
    assert [
        (row["game_id"], row["home_token"], row["away_token"]) for row in matches
    ] == [(25, "home", "away")]
    assert excluded["unmatched"] == 1
    duplicate = market.filter(pl.col("market_id") == "a").with_columns(
        pl.lit("c").alias("market_id")
    )
    assert not match_games(games, pl.concat([market, duplicate]), teams)[0]


def test_market_backtest_blocks_backdated_states_and_late_marks():
    # A later play number claims an earlier wall-clock time than its predecessor.
    plays = pl.DataFrame(
        {
            "season": [2026] * 4,
            "game_id": [1] * 4,
            "game_play_number": [10, 11, 12, 13],
            "play_at": [
                START + timedelta(minutes=n) if n else None for n in (42, 50, 43, 0)
            ],
        }
    )
    states = ordered_states(plays).to_dicts()
    assert len(states) == 3
    assert states[2]["prefix_at"] == START + timedelta(minutes=50)
    marks = [
        {"mark_at": START + timedelta(minutes=n), "market": n / 100}
        for n in (10, 30, 46)
    ]
    delayed = at_checkpoints(states, marks, START, START + timedelta(minutes=60), 30)
    immediate = at_checkpoints(states, marks, START, START + timedelta(minutes=60), 0)
    assert len(delayed) == len(immediate) == 1
    assert delayed[0]["game_play_number"] == 10
    assert delayed[0]["market"] == 0.1
    assert immediate[0]["market"] == 0.3
