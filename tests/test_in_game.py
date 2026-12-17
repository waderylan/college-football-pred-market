import numpy as np
import polars as pl
import pytest

from satlab.domains.cfb import in_game


def _game():
    return pl.DataFrame(
        {
            "season": [2025],
            "game_id": [21],
            "home_id": [100],
            "away_id": [200],
            "elo_margin": [12.0],
            "home_field": [1.0],
        }
    )


def _play(sequence=1, **changes):
    return {
        "season": 2025,
        "game_id": 21,
        "game_play_number": sequence,
        "period": 4,
        "clock_minutes": 2,
        "clock_seconds": 0,
        "pos_team_id": 100,
        "def_pos_team_id": 200,
        "start_down": 2,
        "start_distance": 8,
        "start_yards_to_endzone": 32,
        "start_home_score": 17,
        "start_away_score": 14,
        "orig_play_type": "Pass Incompletion",
        **changes,
    }


def test_live_snapshot_uses_presnap_fields_and_rejects_non_scrimmage():
    rows = pl.DataFrame(
        [
            _play(touchdown=True, stat_yardage=55, end_home_score=24),
            _play(2, touchdown=False, stat_yardage=-99, end_home_score=0),
            _play(3, orig_play_type="Kickoff Return (Offense)"),
            _play(4, period=5),
            _play(5, start_home_score=None),
            _play(6, def_pos_team_id=777),
            _play(7, clock_minutes=15, clock_seconds=3),
            _play(8, pos_team_id=200, def_pos_team_id=100),
        ]
    )
    states = in_game._states(rows, _game())
    assert states["game_play_number"].to_list() == [1, 2, 8]
    features = states.select(in_game.FEATURES)
    assert features.row(0) == features.row(1)
    assert features["lead_linear"][0] == pytest.approx(3 / 14)
    assert features["elo_remaining"][0] == pytest.approx(1.2 * np.sqrt(120 / 3600))
    assert features["possession"].to_list() == [1.0, 1.0, -1.0]
    assert features["field"].to_list() == pytest.approx([0.36, 0.36, -0.36])


def test_game_weights_balance_unequal_play_counts(tmp_path):
    measured = in_game._measure(
        np.array([1, 1, 0]), np.array([0.9, 0.9, 0.9]), np.array([0.5, 0.5, 1.0])
    )
    assert measured["brier"] == pytest.approx((0.01 + 0.81) / 2)
    assert measured["log_loss"] == pytest.approx((-np.log(0.9) - np.log(0.1)) / 2)
    assert in_game.predict_game(tmp_path, 2025, 21, 100, pl.DataFrame([_play()])) == {}
