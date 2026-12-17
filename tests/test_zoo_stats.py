import numpy as np
import polars as pl
import pytest

from satlab.core.zoo_stats import binary_diagnostics, loss_report


def _losses():
    rows = []
    for model, losses in (
        ("base", (10.0, 10.0, 10.0, 10.0)),
        ("candidate", (8.0, 6.0, 7.0, 10.0)),
        ("double", (6.0, 2.0, 4.0, 10.0)),
    ):
        for game, week, loss in zip(
            ("g1", "g1", "g2", "g3"), ("w1", "w1", "w1", "w2"), losses
        ):
            rows.append((model, game, week, loss, loss / 2))
    return pl.DataFrame(
        rows, schema=["model", "group_id", "block", "mae", "extra"], orient="row"
    )


def test_paired_week_bootstrap_keeps_equal_game_weight_and_shared_draws():
    frame = _losses()
    report = loss_report(frame, primary="mae", baseline="base", seed=43)
    candidate = report["candidate"]
    assert candidate["metrics"] == {"mae": 8.0, "extra": 4.0}
    assert candidate["gain"] == 2.0
    assert candidate["ci"] == [0.0, 3.0]
    assert len(candidate["draws"]) == 2000
    assert set(candidate["draws"]) == {0.0, 2.0, 3.0}
    np.testing.assert_array_equal(candidate["draws"] * 2, report["double"]["draws"])
    np.testing.assert_array_equal(np.zeros(2000), report["base"]["draws"])
    shuffled = frame.sample(fraction=1.0, shuffle=True, seed=24)
    compared = loss_report(shuffled, primary="mae", baseline="base", seed=43)
    np.testing.assert_array_equal(compared["candidate"]["draws"], candidate["draws"])
    changed = loss_report(frame, primary="mae", baseline="base", seed=44)
    assert not np.array_equal(changed["candidate"]["draws"], candidate["draws"])


def test_loss_report_rejects_corruption_before_comparison():
    frame = _losses()
    conditions = (pl.col("model") == "candidate") & (pl.col("group_id") == "g1")
    wrong_week = frame.with_columns(
        pl.when(conditions).then(pl.lit("w3")).otherwise(pl.col("block")).alias("block")
    )
    for broken in (
        frame.slice(1),
        wrong_week,
        frame.with_columns(mae=pl.lit(float("nan"))),
    ):
        with pytest.raises(ValueError, match="match game|finite"):
            loss_report(broken, primary="mae", baseline="base")
    split_game = frame.with_columns(
        pl.when(pl.col("mae") == 10)
        .then(pl.lit("w3"))
        .otherwise(pl.col("block"))
        .alias("block")
    ).with_columns(
        pl.when((pl.col("model") == "base") & (pl.col("extra").cum_count() == 1))
        .then(pl.lit("w4"))
        .otherwise(pl.col("block"))
        .alias("block")
    )
    with pytest.raises(ValueError, match="one block"):
        loss_report(split_game, primary="mae", baseline="base")


def test_binary_reliability_counts_boundary_and_rejects_invalid_outcomes():
    actual = np.array([0, 1, 1, 0, 1])
    predicted = np.array([0.0, 0.1, 0.19, 0.9, 1.0])
    report = binary_diagnostics(actual, predicted)
    assert [row["n"] for row in report["calibration"]] == [1, 2, 2]
    assert [row["observed"] for row in report["calibration"]] == [0.0, 1.0, 0.5]
    assert [row["predicted"] for row in report["calibration"]] == pytest.approx(
        [0, 0.145, 0.95]
    )
    assert report["ece"] == pytest.approx((2 * 0.855 + 2 * 0.45) / 5)
    with pytest.raises(ValueError, match="zero or one"):
        binary_diagnostics(np.array([2]), np.array([0.5]))
    with pytest.raises(ValueError, match="finite"):
        binary_diagnostics(np.array([1, 0]), np.array([np.nan, 0.5]))
