from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from satlab.domains.cfb import batch3_bias, batch3_in_game, batch3_lines, batch3_scores

TEAMS = pl.DataFrame(
    {
        "team_id": [1, 2, 3, 4, 5],
        "display_name": [
            "Alpha Owls",
            "Bravo Bears",
            "Miami (OH) RedHawks",
            "Delta Ducks",
            "Echo Elk",
        ],
        "school": ["Alpha", "Bravo", "Miami (OH)", "Delta", "Echo"],
    }
)


def _games(rows):
    return pl.DataFrame(
        [
            {
                "season": 2024,
                "game_id": g,
                "home_id": h,
                "away_id": a,
                "scheduled_utc": datetime(2024, 9, d, tzinfo=UTC),
            }
            for g, h, a, d in rows
        ]
    )


def test_lines_follow_the_verified_home_team_and_reject_wrong_scores():
    games = _games([(10, 1, 2, 1), (11, 3, 4, 7), (12, 4, 3, 28), (13, 1, 5, 14)])
    labels = pl.DataFrame(
        {
            "season": [2024] * 4,
            "game_id": [10, 11, 12, 13],
            "home_score": [21, 30, 17, 40],
            "away_score": [14, 10, 24, 0],
        }
    )
    rows = [
        # Listed with Bravo at home; Alpha is the ESPN home team and a 3-point favorite.
        {
            "Home": "Bravo",
            "Road": "Alpha",
            "line": "-3",
            "lineopen": "-2.5",
            "lineavg": "-4",
            "hscore": "14",
            "vscore": "21",
            "week": "1",
        },
        # A repeated pair: week order assigns each line to the right meeting.
        {
            "Home": "Delta",
            "Road": "Miami (Ohio)",
            "line": "1",
            "lineopen": "",
            "lineavg": "",
            "hscore": "17",
            "vscore": "24",
            "week": "5",
        },
        {
            "Home": "Miami (Ohio)",
            "Road": "Delta",
            "line": "6",
            "lineopen": "",
            "lineavg": "",
            "hscore": "30",
            "vscore": "10",
            "week": "2",
        },
        {
            "Home": "Alpha",
            "Road": "Echo",
            "line": "30",
            "lineopen": "",
            "lineavg": "",
            "hscore": "40",
            "vscore": "3",
            "week": "3",
        },
        {
            "Home": "Zulu",
            "Road": "Alpha",
            "line": "1",
            "hscore": "1",
            "vscore": "1",
            "week": "1",
        },
        {"Home": "2024 junk row", "Road": "", "line": ""},
    ]
    matched, reasons = batch3_lines.match_season(
        rows, games, labels, batch3_lines.team_index(TEAMS)
    )
    lines = {row["game_id"]: row for row in matched}
    assert lines[10]["line_close"] == 3 and lines[10]["line_open"] == 2.5
    assert lines[10]["pt_home_is_espn_home"] is False
    assert lines[11]["line_close"] == 6 and lines[12]["line_close"] == 1
    assert lines[11]["line_open"] is None
    assert 13 not in lines
    assert reasons == {"score_mismatch": 1, "unresolved_team": 1, "matched": 3}


def test_simulator_centers_on_the_line_and_total_and_never_ends_tied():
    line, total = np.array([10.0, -7.0]), np.array([50.0, 60.0])
    parameters = {
        "touchdown_share": 0.75,
        "drives": 12.0,
        "pace_shape": 48.0,
        "margin_shock": 4.0,
    }
    home, away, final = batch3_scores.simulate(
        line, total, [0.23, 0.28, 0.22, 0.27], np.array([3, 7]), parameters, draws=20000
    )
    regulation = home.sum(axis=2) - away.sum(axis=2)
    assert np.abs(regulation.mean(axis=1) - line).max() < 1.0
    assert (
        np.abs((home.sum(axis=2) + away.sum(axis=2)).mean(axis=1) - total).max() < 2.0
    )
    assert (final != 0).all() and (
        final[regulation != 0] == regulation[regulation != 0]
    ).all()
    assert set(np.unique(home % 1)) == {0}


def test_push_rows_are_scored_on_the_conditional_probability():
    values = np.array([[[3, 0, 0, 0], [7, 0, 0, 0], [0, 0, 0, 0], [3, 0, 0, 0]]])
    zeros = np.zeros_like(values)
    final = values.sum(axis=2)
    # Margins 3, 7, 0, 3 against a 3-point line: one cover, one miss, two pushes.
    p = batch3_scores._simulated_probability(
        values, zeros, final, "margin", 3.0, np.array([True])
    )
    assert p == pytest.approx([0.5])
    assert batch3_scores._simulated_probability(
        values, zeros, final, "margin", 3.0, None
    ) == pytest.approx([0.25])


def test_quarter_scores_come_from_the_next_quarter_start(tmp_path):
    football = tmp_path / "football"
    football.mkdir()
    plays = []
    # Game 1 ends 21-14 in regulation; game 2 is tied after four and wins in overtime.
    for game, starts in (
        (1, [(0, 0), (7, 0), (14, 7), (14, 14)]),
        (2, [(0, 0), (3, 0), (3, 3), (10, 3), (10, 10)]),
    ):
        for period, (h, a) in enumerate(starts, start=1):
            plays.append(
                {
                    "season": 2024,
                    "game_id": game,
                    "game_play_number": period * 10,
                    "period": period,
                    "start_home_score": h,
                    "start_away_score": a,
                }
            )
    pl.DataFrame(plays).write_parquet(football / "plays.parquet")
    pl.DataFrame(
        {
            "season": [2024, 2024],
            "game_id": [1, 2],
            "home_score": [21, 16],
            "away_score": [14, 10],
        }
    ).write_parquet(football / "labels.parquet")
    scores = {
        row["game_id"]: row for row in batch3_scores.quarter_scores(tmp_path).to_dicts()
    }
    assert [scores[1][f"h{q}"] for q in (1, 2, 3, 4)] == [7, 14, 14, 21]
    assert [scores[1][f"a{q}"] for q in (1, 2, 3, 4)] == [0, 7, 14, 14]
    assert scores[2]["overtime"] and (scores[2]["h4"], scores[2]["a4"]) == (10, 10)


def test_line_features_fade_to_zero_at_the_final_whistle(tmp_path):
    (tmp_path / "batch2").mkdir()
    pl.DataFrame(
        {
            "season": [2024] * 3,
            "game_id": [1, 1, 2],
            "game_play_number": [1, 2, 1],
            "time": [1.0, 0.0, 0.5],
        }
    ).write_parquet(tmp_path / "batch2/presnap.parquet")
    lines = pl.DataFrame(
        {"season": [2024, 2024], "game_id": [1, 2], "line_close": [14.0, None]}
    )
    rows = batch3_in_game.rows(tmp_path, lines)
    assert rows["game_id"].to_list() == [1, 1]
    assert rows["line_remaining"].to_list() == [1.4, 0.0]
    assert rows["line_time"].to_list() == [1.0, 0.0]


def test_cover_target_is_oriented_to_the_favorite_and_marks_pushes(tmp_path):
    tables = tmp_path / "tables"
    (tables / "football").mkdir(parents=True)
    _games([(1, 1, 2, 6), (2, 3, 4, 13), (3, 5, 1, 20)]).write_parquet(
        tables / "football/games.parquet"
    )
    pl.DataFrame(
        {
            "season": [2024] * 3,
            "game_id": [1, 2, 3],
            "home_score": [10, 31, 24],
            "away_score": [20, 24, 20],
        }
    ).write_parquet(tables / "football/labels.parquet")
    teams = tmp_path / "data/sportsdataverse/espn_cfb_teams"
    teams.mkdir(parents=True)
    TEAMS.with_columns(
        season=pl.lit(2024, pl.Int64),
        team_id=pl.col("team_id").cast(pl.Int64),
        capacity=pl.Series([100000, 30000, 25000, 60000, 20000]),
        conference_short_name=pl.Series(["SEC", None, "MAC", "Big Ten", None]),
    ).write_parquet(teams / "cfb_teams_2024.parquet")
    lines = pl.DataFrame(
        {
            "season": [2024] * 3,
            "game_id": [1, 2, 3],
            "line_close": [-7.0, 7.0, -3.0],
            "line_open": [-6.0, 7.0, None],
        }
    )
    rows = {
        r["game_id"]: r for r in batch3_bias.rows(tmp_path, tables, lines).to_dicts()
    }
    # Away favorite by 7 wins by 10: favorite covers.
    assert (
        rows[1]["favorite_home"] == 0 and rows[1]["target"] == 1 and not rows[1]["push"]
    )
    assert rows[1]["line_move"] == 1.0 and rows[1]["underdog_power"] == 1.0
    # Home favorite by 7 wins by 7: push.
    assert rows[2]["push"] and rows[2]["target"] == 0
    assert (rows[2]["favorite_power"], rows[2]["underdog_power"]) == (0.0, 1.0)
    # Away favorite by 3 loses outright.
    assert rows[3]["target"] == 0 and rows[3]["favorite_brand"] == pytest.approx(
        np.log(100000)
    )
