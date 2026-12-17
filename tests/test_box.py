import polars as pl
import pytest

from satlab.core.contracts import ContractError
from satlab.domains.cfb.box import build_box


def store(root, name, rows):
    folder = root / "sportsdataverse" / f"espn_cfb_{name}"
    folder.mkdir(parents=True)
    pl.DataFrame(rows).write_parquet(folder / f"{name}_2025.parquet")


def test_box_projects_numeric_records_and_quarantines_bad_rows(tmp_path):
    cohort = pl.DataFrame(
        {
            "season": [2025, 2025, 2025],
            "game_id": [10, 11, 12],
            "home_id": [1, 1, 1],
            "away_id": [2, 2, 2],
        }
    )
    out = tmp_path / "out"
    out.mkdir()
    team = {
        "season": 2025,
        "game_id": 10,
        "team_id": 1,
        "home_away": "home",
        "firstDowns": "16",
        "completionAttempts": "18/25",
        "thirdDownEff": "5-8",
        "possessionTime": "29:03",
        "turnovers": "2",
        "interceptions": "1",
        "fumblesLost": "1",
        "rushingYards": "-6",
        "yardsPerRushAttempt": "NA",
    }
    store(
        tmp_path,
        "team_box",
        [
            team,
            team,
            dict(team, team_id=2, home_away="home"),
            dict(team, game_id=11, completionAttempts="10/9"),
            dict(team, game_id=11, team_id=2, home_away="away", firstDowns="-1"),
            dict(team, game_id=12, firstDowns="18"),
            dict(team, game_id=12, firstDowns="19"),
        ],
    )
    player = {
        "season": 2025,
        "game_id": 10,
        "team_id": 1,
        "athlete_id": 120,
        "category": "passing",
        "completions/passingAttempts": "17/24",
        "passingYards": "208",
        "passingTouchdowns": "2",
        "interceptions": None,
        "adjQBR": "--",
    }
    store(
        tmp_path,
        "player_box",
        [
            player,
            dict(player, athlete_id=2, category="defensive"),
            dict(player, athlete_id=3, team_id=90),
            dict(player, athlete_id=4, adjQBR="101"),
            dict(player, athlete_id=5, passingTouchdowns="18"),
            dict(player, athlete_id=6, season=2024),
            dict(player, athlete_id=7, game_id=99),
            dict(player, athlete_id=None),
        ],
    )

    result = build_box(tmp_path, out, cohort)
    assert (result["games"], result["team_rows"], result["player_rows"]) == (3, 1, 1)
    assert result["team_partial_games"] == 1
    (actual_team,) = pl.read_parquet(out / "team_box.parquet").to_dicts()
    assert actual_team["passing_completions"] == 18
    assert actual_team["passing_attempts"] == 25
    assert actual_team["third_down_conversions"] == 5
    assert actual_team["third_down_attempts"] == 8
    assert actual_team["possession_seconds"] == 29 * 60 + 3
    assert actual_team["rushing_yards"] == -6
    assert actual_team["yards_per_rush_attempt"] is None
    (actual_player,) = pl.read_parquet(out / "player_box.parquet").to_dicts()
    assert actual_player["passing_yards"] == 208
    assert actual_player["passing_attempts"] == 24
    assert actual_player["passing_interceptions"] is None
    assert actual_player["adjusted_qbr"] is None
    assert result["exclusions"] == {
        "player_box.game_not_in_cohort": 1,
        "player_box.inconsistent_stats": 1,
        "player_box.invalid_identity": 1,
        "player_box.invalid_stat": 1,
        "player_box.non_offensive_category": 1,
        "player_box.participant_mismatch": 1,
        "player_box.season_mismatch": 1,
        "team_box.conflicting_identity": 2,
        "team_box.duplicate_exact": 1,
        "team_box.inconsistent_stats": 1,
        "team_box.invalid_stat": 1,
        "team_box.participant_mismatch": 1,
    }


def test_box_rejects_duplicate_cohort_ids_before_writing(tmp_path):
    games = pl.DataFrame(
        {
            "season": [2025, 2025],
            "game_id": [10, 10],
            "home_id": [1, 1],
            "away_id": [2, 2],
        }
    )
    output = tmp_path / "out"
    output.mkdir()
    with pytest.raises(ContractError, match="invalid_box_cohort"):
        build_box(tmp_path, output, games)
    assert not list(output.iterdir())
