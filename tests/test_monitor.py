from datetime import UTC, datetime, timedelta

import pytest

from satlab.core.monitor import monitor_report


def test_rolling_uses_last_settled_forecasts_in_decision_order():
    issued = datetime(2025, 1, 1, tzinfo=UTC)
    forecasts, scores = [], []
    for i in range(104):
        forecasts.append(
            {
                "forecast_id": str(i),
                "decision_at": issued + timedelta(days=i),
                "prediction": None if i == 103 else 0.75,
                "status": "abstain" if i == 103 else "ok",
                "feature_values": {"flat": 3.0},
            }
        )
        if i < 102:
            scores.append(
                {
                    "forecast_id": str(i),
                    "target": int(i not in (0, 1, 100)),
                    "status": "revised" if i == 1 else "resolved",
                }
            )
        elif i == 103:
            scores.append({"forecast_id": str(i), "target": None, "status": "excluded"})
    report = monitor_report(
        {"flat": {"mean": 1.0, "std": 0.0}}, forecasts[::-1], scores, kind="binary"
    )
    assert report["rolling"] == pytest.approx(
        {
            "window": 100,
            "count": 100,
            "brier": 0.0675,
            "mean_probability": 0.75,
            "observed_frequency": 0.99,
            "calibration_gap": -0.24,
        }
    )
    assert report["drift"]["flat"]["normalized_shift"] is None
    assert report["outcomes"] == {
        "pending": 1,
        "resolved": 101,
        "revised": 1,
        "excluded": 1,
    }
    assert report["abstention_rate"] == 1 / 104
