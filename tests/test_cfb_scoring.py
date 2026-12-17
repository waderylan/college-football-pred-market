from datetime import UTC, datetime
from math import pi, sqrt

import numpy as np
import polars as pl
import pytest

from satlab.domains.cfb.scoring import score, total_center


def _rows(target, **columns):
    size = len(target)
    return pl.DataFrame(
        {
            "game_id": list(range(1, size + 1)),
            "season": [2025] * size,
            "decision_at": [datetime(2025, 9, 6, tzinfo=UTC)] * size,
            "target": target,
            **columns,
        }
    )


def test_margin_probability_and_interconference_cohort():
    frame = _rows([13, -1, 0], interconference=[True, False, None])
    loss, diagnostics, saved = score(
        "margin", frame, np.array([10, 0, 0]), {"sigma": 10}
    )
    assert loss["mae"].to_list() == [3, 1, 0]
    assert saved["win_probability"].to_list() == pytest.approx([0.841344746, 0.5, 0.5])
    assert loss["brier"][1] == pytest.approx(0.25)
    assert loss["log_loss"][0] == pytest.approx(-np.log(0.841344746))
    assert diagnostics["metrics"]["interconference_mae"] == 3
    assert sum(row["n"] for row in diagnostics["calibration"]) == 3


def test_pace_total_crps_and_rate_fallback():
    frame = _rows(
        [23],
        regulation_total=[66],
        home_points_per_drive=[4.0],
        away_points_per_drive=[2.0],
        home_allowed_per_drive=[3.0],
        away_allowed_per_drive=[None],
    )
    predicted = np.array([24])
    assert total_center(frame, predicted, 2.0).tolist() == [66]
    loss, _, saved = score("pace", frame, predicted, {"rate": 2.0, "sigma": 7})
    assert loss.row(0, named=True) == pytest.approx(
        {
            "game_id": 1,
            "mae": 1,
            "total_mae": 0,
            "total_crps": 7 * (sqrt(2) - 1) / sqrt(pi),
        }
    )
    assert saved["total_prediction"].to_list() == [66]


def test_drive_multiclass_scores_and_bad_probabilities():
    frame = _rows([7], drive_id=["last"])
    probabilities = np.array([[0.25, 0, 0, 0, 0, 0, 0, 0.75]])
    loss, _, saved = score("drive", frame, probabilities, {})
    assert loss["log_loss"][0] == pytest.approx(-np.log(0.75))
    assert loss["brier"][0] == pytest.approx(0.125)
    assert saved["probability_7"].to_list() == [0.75]
    for malformed in (
        probabilities * 0.9,
        probabilities[:, :-1],
        probabilities * np.nan,
    ):
        with pytest.raises(ValueError):
            score("drive", frame, malformed, {})


def test_passer_preserves_prediction_alignment_and_reduces_by_team():
    frame = _rows([0, 1, 1, 0], team_id=[4, 3, 4, 3], candidate_id=[32, 13, 41, 0])
    frame = frame.with_columns(pl.lit(19, dtype=pl.Int64).alias("game_id"))
    probabilities = np.array([0.6, 0.8, 0.4, 0.2])
    loss, report, saved = score("passer", frame, probabilities, {})
    assert loss["team_id"].to_list() == [3, 4]
    assert loss["accuracy"].to_list() == [1, 0]
    assert loss["log_loss"].to_list() == pytest.approx([-np.log(0.8), -np.log(0.4)])
    assert loss["brier"].to_list() == pytest.approx([0.08, 0.72])
    assert saved.select("candidate_id", "prediction").rows() == [
        (0, 0.2),
        (13, 0.8),
        (32, 0.6),
        (41, 0.4),
    ]
    assert report["metrics"]["ece"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="sum to one"):
        score("passer", frame, probabilities + 0.01, {})
    with pytest.raises(ValueError, match="one positive"):
        score(
            "passer", frame.with_columns(pl.lit(1).alias("target")), probabilities, {}
        )
