import polars as pl
import pytest

from satlab.domains.cfb.replay import Forecast, field


def test_replay_matches_verified_sequence_and_preserves_field_direction(tmp_path):
    game = {"season": 2007, "game_id": 9, "home_id": 52, "away_id": 333, "plays": 3}
    folder = tmp_path / "sportsdataverse"
    pbp = folder / "espn_cfb_pbp"
    teams = folder / "espn_cfb_teams"
    tables = tmp_path / "football"
    for path in [teams, pbp, tables]:
        path.mkdir(parents=True)
    pl.DataFrame(
        {
            "team_id": [52, 333],
            "abbreviation": ["FSU", "ALA"],
            "color": ["76232F", "invalid"],
        }
    ).write_parquet(teams / "cfb_teams_2007.parquet")
    common = {"season": 2007, "game_id": 9, "game_play_number": [3, 1, 2]}
    verified = pl.DataFrame(
        {
            **common,
            "source_play_id": ["c", "a", "b"],
            "period": 1,
            "start_home_score": 0,
            "start_away_score": 0,
            "clock_minutes": [7, 15, 14],
            "clock_seconds": [2, 0, 54],
            "start_down": [4, 1, 1],
            "start_distance": [5, 10, 10],
            "pos_team_id": 333,
            "stat_yardage": [34, 0, 9],
            "orig_play_type": "play",
            "drive_id": "91",
        }
    )
    verified.write_parquet(tables / "plays.parquet")
    source = pl.DataFrame(
        {
            **common,
            "id": ["c", "a", "b"],
            "start.team.id": ["333", "52", "333"],
            "start.yardLine": [16, 35, 75],
            "end.yardLine": [65, 75, 66],
            "kickoff_play": [False, True, False],
            "type.text": ["Field Goal Good", "Kickoff", "Rush"],
            "text": ["Good", "Touchback", "Run"],
            "homeScore": 0,
            "awayScore": [3, 0, 0],
            "scoring_play": [True, False, False],
            "isTurnover": False,
            "turnover_vec": False,
            "EPA": 0.2,
        }
    )
    extra = source.head(1).with_columns(
        pl.lit("rejected").alias("id"), pl.lit("Bad").alias("text")
    )
    path = pbp / "play_by_play_2007.parquet"
    pl.concat([extra, source]).write_parquet(path)
    result = field(tmp_path, tmp_path, game)
    assert result["home_color"] == "#76232F" and result["away_color"] is None
    kick, run, score = result["plays"]
    assert kick["team_id"] == 52 and kick["down"] is None
    assert score["away_before"] == 0 and score["home_win"] is None
    assert (run["team_id"], run["start"], run["end"]) == (333, 75, 66)
    assert (score["text"], score["clock"], score["end"], score["away_score"]) == (
        "Good",
        "7:02",
        0,
        3,
    )
    source.slice(1).write_parquet(path)
    with pytest.raises(ValueError, match="identities"):
        field(tmp_path, tmp_path, game)
    assert field(tmp_path, tmp_path, {**game, "plays": 0})["plays"] == []


def test_drive_overlay_is_keyed_to_the_evaluated_game_and_drive(tmp_path):
    forecast = Forecast(tmp_path / "drive.parquet", "drive test", "drive")
    pl.DataFrame(
        {
            "season": 2025,
            "game_id": [51, 54],
            "drive_id": ["513", "541"],
            "target": [1, 3],
            **{f"probability_{k}": [float(k == 0), float(k == 1)] for k in range(8)},
        }
    ).write_parquet(forecast.path)
    games = [{"game_id": g, "season": 2025} for g in [50, 51, 54]]
    assert forecast.games(games) == games[1:]
    rows = forecast.describe(tmp_path, games[1])["rows"]
    assert rows[0]["probabilities"][0] == {"label": "punt", "probability": 1.0}
    assert sum(item["probability"] for item in rows[0]["probabilities"]) == 1
    assert [(r["drive_id"], r["prediction"], r["actual"]) for r in rows] == [
        ("513", "punt (100.0%)", "touchdown")
    ]
    assert forecast.describe(tmp_path, games[0])["rows"] == []


def test_pregame_win_chance_uses_saved_home_probability_even_for_an_upset(tmp_path):
    game = {"season": 2025, "game_id": 9}
    forecast = Forecast(tmp_path / "margin.parquet", "Custom rating", "margin")
    pl.DataFrame(
        {
            "season": [2025],
            "game_id": [9],
            "prediction": [-11.4],
            "target": [7],
            "win_probability": [0.19],
        }
    ).write_parquet(forecast.path)
    result = forecast.describe(tmp_path, game)
    assert result["home_win"] == pytest.approx(0.19)
    assert result["margin"] == pytest.approx(-11.4)
    assert result["rows"][0]["actual"] == "+7"
