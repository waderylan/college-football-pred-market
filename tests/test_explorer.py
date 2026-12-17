import json
from datetime import UTC, datetime

import polars as pl
import pytest

from satlab.core.contracts import ContractError
from satlab.domains.cfb import batch, possessions
from satlab.domains.cfb.explorer import Explorer


@pytest.fixture
def explorer(tmp_path):
    root = tmp_path / "raw"
    tables = tmp_path / "tables"
    output = tmp_path / "cohorts"
    schedule = root / "sportsdataverse/espn_cfb_schedules"
    athletes = root / "sportsdataverse/espn_cfb_player_box"
    football = tables / "football"
    box = tables / "box"
    for directory in (schedule, athletes, football, box, output):
        directory.mkdir(parents=True)
    keys = {"game_id": [10, 11, 12], "season": [2024, 2024, 2025]}
    participants = {**keys, "home_id": [1, 2, 3], "away_id": [2, 3, 1]}
    first = {"game_id": [10], "season": [2024]}
    pl.DataFrame(
        {
            **participants,
            "scheduled_utc": [datetime(y, 9, 1, tzinfo=UTC) for y in keys["season"]],
        }
    ).write_parquet(football / "games.parquet")
    pl.DataFrame(
        {**keys, "home_score": [30, 24, 21], "away_score": [17, 20, 18]}
    ).write_parquet(football / "labels.parquet")
    pl.DataFrame(
        {
            **keys,
            "play_rows": [100, 90, 0],
            "drive_rows": [2, 0, 0],
            "ncaa_confirmed": [True, False, False],
        }
    ).write_parquet(football / "coverage.parquet")
    pl.DataFrame(
        {
            **participants,
            "home_team": ["Alpha", "Beta", "Gamma"],
            "away_team": ["Beta", "Gamma", "Alpha"],
            "neutral_site": [True, False, False],
        }
    ).write_parquet(schedule / "sample.parquet")
    pl.DataFrame({**first, "team_id": [2], "yards": [300]}).write_parquet(
        box / "team_box.parquet"
    )
    player = {**first, "team_id": [2], "athlete_id": [999]}
    pl.DataFrame({**player, "category": ["passing"], "yards": [240]}).write_parquet(
        box / "player_box.parquet"
    )
    pl.DataFrame({**player, "athlete_name": ["Player Example"]}).write_parquet(
        athletes / "player_box_2024.parquet"
    )
    pl.DataFrame({**first, "drive_id": [16]}).write_parquet(football / "drives.parquet")
    margin = next(
        column
        for _, columns in batch.variants()["margin"].values()
        for column in columns
    )
    pl.DataFrame(
        {
            **keys,
            "target": [10, 8, 20],
            margin: [1.0, float("inf"), 3.0],
            "private_field": [9, 9, 9],
        }
    ).write_parquet(output / "margin.parquet")
    pl.DataFrame(
        {
            "game_id": [10, 10, 11],
            "season": [2024, 2024, 2024],
            "target": [0, 1, 1],
            "field_bucket": [1, 2, 3],
        }
    ).write_parquet(output / "drive.parquet")
    return Explorer(tables, root, output), margin


def test_game_reads_verified_team_and_public_player_rows(explorer):
    data, margin = explorer
    assert data.teams() == [
        {"id": 1, "name": "Alpha"},
        {"id": 2, "name": "Beta"},
        {"id": 3, "name": "Gamma"},
    ]
    assert [game["game_id"] for game in data.games(2024, 1)] == [10]
    assert [game["game_id"] for game in data.games(2024, 2)] == [10, 11]
    detail = data.game(10)
    assert detail["game"] == data.games(2024, 1)[0]
    assert detail["game"]["ncaa_confirmed"] and detail["game"]["neutral"]
    assert detail["game"]["kickoff"] == "2024-09-01T00:00:00+00:00"
    assert detail["box"][0]["yards"] == 300
    assert detail["players"][0]["athlete_name"] == "Player Example"
    assert detail["features"] == {margin: 1.0}
    assert detail["drives"][0]["drive_id"] == 16
    with pytest.raises(ContractError, match="unknown_game"):
        data.game(99)


def test_profile_filters_games_counts_nonfinite_missing_and_rejects_unlisted_columns(
    explorer,
):
    data, margin = explorer
    result = data.profile("margin", margin)
    assert (result["rows"], result["games"], result["missing"]) == (3, 3, 1)
    assert (result["mean"], result["std"], result["median"]) == (2, 1, 2)
    assert result["correlation"] == pytest.approx(1)
    assert sum(bucket["n"] for bucket in result["histogram"]) == 2
    assert result["by_season"][0] == {"season": 2024, "n": 2, "mean": 1.0, "missing": 1}
    assert [row["name"] for row in result["features"]] == [margin]
    selected = data.profile("margin", margin, season=2024, team=3)
    assert (selected["rows"], selected["missing"], selected["mean"]) == (1, 1, None)
    assert data.profile("margin", margin, season=2030)["rows"] == 0
    json.dumps(result, allow_nan=False)
    with pytest.raises(ContractError, match="unknown_feature"):
        data.profile("margin", "private_field")
    with pytest.raises(ContractError, match="invalid_task"):
        data.profile("../margin", margin)


def test_drive_profile_retains_every_drive_in_participating_games(explorer):
    data, _ = explorer
    result = data.profile("drive", "field_bucket", season=2024, team=1)
    assert (result["rows"], result["games"], result["mean"]) == (2, 1, 1.5)
    assert result["correlation"] is None
    assert result["features"][0]["correlation"] is None
    assert result["target_counts"] == [
        {"label": possessions.DRIVE_CLASSES[k], "n": 1} for k in (0, 1)
    ]
