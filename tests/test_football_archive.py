from datetime import UTC, datetime

import polars as pl
import pytest

from satlab.core.contracts import ContractError
from satlab.domains.cfb.archive import build_football


def _write(root, kind, name, rows):
    folder = root / "sportsdataverse" / f"espn_cfb_{kind}"
    folder.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(folder / name)


def _game(game_id, **changes):
    return {
        "season": 2025,
        "game_id": game_id,
        "game_date": "2025-09-06T17:30Z",
        "season_type": 2,
        "home_id": 1,
        "away_id": 2,
        "home_score": 31,
        "away_score": 17,
        "status": "STATUS_FINAL",
        **changes,
    }


def _play(game_id, number, **changes):
    return {
        "season": 2025,
        "game_id": game_id,
        "id": f"{game_id}/{number}",
        "game_play_number": number,
        "period": 1,
        "homeTeamId": 1,
        "awayTeamId": 2,
        "homeFinalScore": 31,
        "awayFinalScore": 17,
        "wallclock": "2025-09-06T17:32:12Z",
        **changes,
    }


def test_ncaa_score_disagreement_is_quarantined_without_losing_unlinked_games(tmp_path):
    out = tmp_path / "output"
    out.mkdir()
    _write(
        tmp_path,
        "teams",
        "teams_2025.parquet",
        [
            {
                "season": 2025,
                "team_id": side,
                "is_fbs": True,
                "is_exhibition": False,
                "is_all_star": False,
            }
            for side in (1, 2)
        ],
    )
    _write(tmp_path, "schedules", "games_2025.parquet", [_game(n) for n in range(1, 5)])
    scores = tmp_path / "ncaa/ncaa_mfb_linescore"
    scores.mkdir(parents=True)
    pl.DataFrame(
        [
            {
                "season": 2025,
                "espn_game_id": str(game),
                "contest_id": str(game),
                "home_away": side,
                "final": score,
            }
            for game, pair in [(1, (31, 17)), (2, (17, 31)), (3, (31, 16))]
            for side, score in zip(("home", "away"), pair, strict=True)
        ]
    ).write_parquet(scores / "scores.parquet")
    report = build_football(tmp_path, out)
    assert report["exclusions"]["ncaa_final_conflict"] == 2
    assert pl.read_parquet(out / "coverage.parquet").select(
        "game_id", "ncaa_confirmed"
    ).sort("game_id").rows() == [(1, True), (4, False)]
    assert sorted(pl.read_parquet(out / "labels.parquet")["game_id"]) == [1, 4]


def test_football_archive_quarantines_conflicts_preserving_cohort(tmp_path):
    root, out = tmp_path / "source", tmp_path / "output"
    out.mkdir()
    _write(
        root,
        "teams",
        "cfb_teams_2025.parquet",
        [
            {
                "season": 2025,
                "team_id": team,
                "is_fbs": team in (1, 2),
                "is_exhibition": False,
                "is_all_star": False,
            }
            for team in (1, 2, 3)
        ],
    )
    _write(
        root,
        "schedules",
        "cfb_schedule_2025.parquet",
        [
            _game(10),
            _game(11),  # Valid finalized game without event files.
            _game(12, game_date="2025-09-06T11:30:00-06:00"),
            _game(13, away_id=3),
            _game(14, status="STATUS_SCHEDULED"),
            _game(15),
            _game(15, away_score=27),
            _game(16, game_date="2025-09-06T17:30:00"),
            _game(17, season=2024),
        ],
    )
    good = _play(
        12,
        2,
        **{
            "drive.id": "d1",
            "start.down": -1,
            "start.homeScore": -21,
            "statYardage": 11131,
            "passer_player_id": -10,
            "start.distance": 6,
        },
    )
    _write(
        root,
        "pbp",
        "play_by_play_2025.parquet",
        [
            _play(10, 1),
            _play(10, 2, homeFinalScore=27),
            _play(12, 1),
            good,
            _play(12, 3, season=2024),
        ],
    )
    _write(
        root,
        "pbp",
        "play_shard_2025.parquet",
        [_play(12, 1, period=2), good],
    )
    _write(
        root,
        "drives",
        "drives_2025.parquet",
        [
            {"season": 2025, "game_id": 12, "drive_id": "d1", "team_id": 1},
            {"season": 2025, "game_id": 12, "drive_id": "d1", "team_id": 2},
            {
                "season": 2025,
                "game_id": 12,
                "drive_id": "d2",
                "team_id": 2,
                "yards": -5000,
                "time_elapsed": "-3:-10",
                "start_clock": "14:20",
            },
            {"season": 2025, "game_id": 12, "drive_id": "d3", "team_id": 3},
        ],
    )

    result = build_football(root, out)
    assert [result[name] for name in ("games", "plays", "drives")] == [3, 1, 1]
    games = pl.read_parquet(out / "games.parquet")
    assert games["game_id"].to_list() == [10, 11, 12]
    assert (
        games["scheduled_utc"].to_list()
        == [datetime(2025, 9, 6, 17, 30, tzinfo=UTC)] * 3
    )
    assert "home_score" not in games.columns
    labels = pl.read_parquet(out / "labels.parquet")
    assert labels.select("home_score", "away_score").rows() == [(31, 17)] * 3

    plays = pl.read_parquet(out / "plays.parquet")
    assert plays.select("game_id", "game_play_number").rows() == [(12, 2)]
    assert "homeFinalScore" not in plays.columns
    assert plays.select(
        "drive_id",
        "start_down",
        "start_home_score",
        "stat_yardage",
        "passer_player_id",
        "start_distance",
    ).rows() == [(None, None, None, None, None, 6)]
    assert result["fields_set_null"]["pbp.drive_id"] == 1
    drives = pl.read_parquet(out / "drives.parquet")
    assert drives.select("yards", "time_elapsed", "start_clock").rows() == [
        (None, None, "14:20")
    ]
    assert drives.select("game_id", "drive_id").rows() == [(12, "d2")]
    coverage = pl.read_parquet(out / "coverage.parquet")
    assert coverage.select("game_id", "play_rows", "drive_rows").rows() == [
        (10, 0, 0),
        (11, 0, 0),
        (12, 1, 1),
    ]
    assert result["exclusions"] == {
        "conflicting_identity": 6,
        "duplicate_exact": 1,
        "game_participant_or_final_conflict": 2,
        "invalid_kickoff": 1,
        "invalid_possession_team": 1,
        "non_fbs_game": 1,
        "not_final": 1,
        "season_mismatch": 2,
    }


def test_football_archive_does_not_overwrite_destination(tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    existing = output / "manifest.json"
    existing.write_text("existing", encoding="utf-8")
    with pytest.raises(ContractError, match="archive_output_not_empty"):
        build_football(tmp_path, output)
    assert existing.read_text(encoding="utf-8") == "existing"
