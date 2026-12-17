"""Independent possession and paired-draw scoring checks for M10."""

import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from math import sqrt
from pathlib import Path

import polars as pl
import pytest

from satlab.catalog import simulate_cfb
from satlab.core.contracts import ContractError
from satlab.core.store import read_snapshot
from satlab.domains.cfb.drives import training_drives
from satlab.domains.cfb.simulation import (
    DriveResult,
    GameState,
    advance_possession,
    fit_simulator,
    summarize_draws,
)
from satlab.domains.cfb.source import import_cfb


def test_possession_transitions():
    opening = GameState("A", "B", remaining=1980)
    touchdown = advance_possession(opening, DriveResult("touchdown", 7, 0, 60, 27))
    assert (
        touchdown.home_score,
        touchdown.away_score,
        touchdown.remaining,
        touchdown.possession_id,
        touchdown.field_position,
    ) == (7, 0, 1920, "B", 27)
    kick = advance_possession(touchdown, DriveResult("field_goal", 3, 0, 60, 31))
    assert (kick.home_score, kick.away_score, kick.remaining, kick.possession_id) == (
        7,
        3,
        1860,
        "A",
    )
    half = advance_possession(kick, DriveResult("expiration", 0, 0, 60, 40))
    assert (half.home_score, half.away_score, half.remaining) == (7, 3, 1800)
    assert (half.possession_id, half.field_position, half.possessions) == ("B", 25, 3)

    # A score sampled after the half cannot be carried through the break.
    overrun = advance_possession(kick, DriveResult("touchdown", 7, 0, 70, 31))
    assert (overrun.home_score, overrun.away_score, overrun.remaining) == (7, 3, 1800)
    assert overrun.possession_id == "B"
    at_zero = advance_possession(kick, DriveResult("touchdown", 7, 0, 60, 31))
    assert (at_zero.home_score, at_zero.away_score) == (14, 3)

    # A defense that scores a touchdown kicks back to the original offense.
    start = GameState("A", "B", possession_id="A", remaining=900)
    pick_six = advance_possession(start, DriveResult("defensive_score", 0, 7, 25, 30))
    assert (pick_six.home_score, pick_six.away_score, pick_six.remaining) == (0, 7, 875)
    assert (pick_six.possession_id, pick_six.field_position) == ("A", 30)
    safety = advance_possession(pick_six, DriveResult("safety", 0, 2, 10, 47))
    assert (safety.home_score, safety.away_score, safety.possession_id) == (0, 9, "B")

    quarter = advance_possession(
        GameState("A", "B", possession_id="A", remaining=2710),
        DriveResult("expiration", 0, 0, 10, 43),
    )
    assert (quarter.remaining, quarter.possession_id, quarter.field_position) == (
        2700,
        "A",
        43,
    )
    finished = advance_possession(
        replace(quarter, remaining=8), DriveResult("expiration", 0, 0, 8, 43)
    )
    assert (finished.remaining, finished.possession_id) == (0, None)
    for state, play, code in [
        (quarter, DriveResult("empty", 0, 0, 0, 50), "invalid_drive_duration"),
        (
            quarter,
            DriveResult("expiration", 0, 0, 8, 43),
            "invalid_expiration_duration",
        ),
        (
            replace(quarter, possessions=200),
            DriveResult("empty", 0, 0, 1, 50),
            "possession_limit",
        ),
    ]:
        with pytest.raises(ContractError) as error:
            advance_possession(state, play)
        assert error.value.code == code


def _direct_crps(value, draws):
    error = sum(abs(draw - value) for draw in draws) / len(draws)
    spread = sum(abs(a - b) for a in draws for b in draws) / (2 * len(draws) ** 2)
    return error - spread


def test_joint_sample_math():
    samples = [(7, 3), (0, 3), (7, 7), (10, 7)]
    scores = summarize_draws(samples, actual=(7, 3))
    expected = {
        "home_probability": 0.5,
        "tie_probability": 0.25,
        "away_probability": 0.25,
    }
    assert {key: scores[key] for key in expected} == expected
    assert scores["margins"] == [4, -3, 0, 3]
    assert scores["totals"] == [10, 3, 14, 17]
    assert scores["mcse"] == pytest.approx(
        {
            "home_probability": 0.25,
            "tie_probability": sqrt(3) / 8,
            "away_probability": sqrt(3) / 8,
        }
    )
    assert scores["crps"] == pytest.approx(
        {
            "home": _direct_crps(7, [7, 0, 7, 10]),
            "away": _direct_crps(3, [3, 3, 7, 7]),
            "margin": _direct_crps(4, [4, -3, 0, 3]),
            "total": _direct_crps(10, [10, 3, 14, 17]),
        }
    )
    for kwargs in (
        {"actual": (10, 7), "period": "full_game"},
        {"actual": {"home_score": 10, "away_score": 7, "period": "full_game"}},
    ):
        with pytest.raises(ContractError) as conflict:
            summarize_draws(samples, **kwargs)
        assert conflict.value.code == "incompatible_score_period"


def _season(tmp_path, weeks):
    generator = Path(__file__).resolve().parents[2] / "fixtures/cfb/generate.py"
    subprocess.run(
        [sys.executable, generator, "--weeks", str(weeks), "--out", tmp_path],
        check=True,
    )
    plays = tmp_path / "plays.parquet"

    def load():
        result = import_cfb(
            tmp_path,
            plays=plays,
            schedule=tmp_path / "schedule.csv",
            aliases=tmp_path / "aliases.csv",
            outcomes=tmp_path / "outcomes.csv",
        )
        return read_snapshot(tmp_path, result["snapshot_id"])

    return plays, load


def test_pace_counterfactual(tmp_path):
    plays, load = _season(tmp_path, 4)
    original = load()
    cutoff = datetime(2025, 9, 20, 23, 35, tzinfo=UTC)
    history = training_drives(original, cutoff)
    assert {d.game_id for d in history} == {
        "week-01-1",
        "week-01-2",
        "week-02-1",
        "week-02-2",
    }
    state = GameState("team-11", "team-12")

    def sample(model, pace):
        return model.sample(state, draws=64, seed=93, pace=pace)["samples"]

    # The histories have identical outcomes, features and number of drives per game.
    fast = fit_simulator([replace(d, duration=60) for d in history])
    slow = fit_simulator([replace(d, duration=180) for d in history])
    a, b = (sample(m, "conditional") for m in (fast, slow))
    assert min(row["possessions"] for row in a) > max(row["possessions"] for row in b)
    assert sample(fast, "fixed") == sample(slow, "fixed")

    # The first game of week 3 becomes visible strictly after this cutoff.
    pl.read_parquet(plays).with_columns(
        pl.when(
            (pl.col("game_id") == "week-03-1")
            & (pl.col("remaining_game_seconds") == 3600)
        )
        .then(88)
        .otherwise(pl.col("start_field_position"))
        .alias("start_field_position")
    ).write_parquet(plays)
    changed = load()
    later = cutoff + timedelta(minutes=1)
    later_original = training_drives(original, later)
    later_changed = training_drives(changed, later)
    assert len(later_original) == len(later_changed) > len(history)
    assert later_original != later_changed
    before = training_drives(changed, cutoff)
    assert history == before
    for scoring in ("empirical", "catboost"):
        first, second = (
            fit_simulator(data, scoring=scoring, seed=42) for data in (history, before)
        )
        assert sample(first, "conditional") == sample(second, "conditional")


def test_regulation_forecasts_use_persisted_pairs(tmp_path):
    plays, load = _season(tmp_path, 8)
    rows = pl.read_parquet(plays).to_dicts()
    # Move the winning field goal into overtime. The archive still says 29-32.
    game = "week-02-1"
    fg = next(r for r in rows if r["game_id"] == game and r["away_points"] == 3)
    rows.append(
        dict(
            fg,
            period=5,
            game_play_number=25,
            drive_id="ot",
            wallclock="2025-09-13T23:05:00Z",
        )
    )
    fg.update(away_points=0, terminal_event="empty")
    pl.DataFrame(rows).write_parquet(plays)
    report = simulate_cfb(tmp_path, load().snapshot_id, 32, 42, None)
    draws = pl.read_parquet(tmp_path / report["draws_artifact"])
    forecasts = {
        row["model_id"]: row for row in report["forecasts"] if row["group_id"] == game
    }
    assert set(forecasts) == {
        "empirical_fixed",
        "empirical_conditional",
        "catboost_fixed",
    }
    assert len({row["seed"] for row in forecasts.values()}) == 1
    for model, row in forecasts.items():
        assert row["actual"] == {"home_score": 29, "away_score": 29}
        pairs = draws.filter(
            (pl.col("group_id") == game) & (pl.col("model_id") == model)
        )
        margin = pairs["home_score"] - pairs["away_score"]
        assert sorted(pairs["draw"]) == list(range(32))
        assert row["tie_probability"] == (margin == 0).mean()
        assert row["crps"]["margin"] == pytest.approx(_direct_crps(0, margin.to_list()))
