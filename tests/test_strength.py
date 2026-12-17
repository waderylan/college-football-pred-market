from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from satlab.domains.cfb.strength import VARIANTS, build


def _game(game_id, offset, home, away, *, scores=(30, 10), delay=12, neutral=False):
    kickoff = datetime(2024, 9, 1, tzinfo=UTC) + timedelta(hours=offset)
    return {
        "season": 2024,
        "game_id": game_id,
        "scheduled_utc": kickoff,
        "home_id": home,
        "away_id": away,
        "home_score": scores[0],
        "away_score": scores[1],
        "neutral": neutral,
        "interconference": game_id % 2 == 0,
        "decision_at": kickoff - timedelta(hours=1.5),
        "available_at": kickoff + timedelta(hours=delay),
    }


def _tables(tmp_path, rows):
    box = tmp_path / "box"
    box.mkdir(exist_ok=True)
    pl.DataFrame(
        rows,
        schema={
            "game_id": pl.Int64,
            "team_id": pl.Int64,
            "yards_per_pass": pl.Float64,
            "yards_per_rush_attempt": pl.Float64,
        },
        orient="row",
    ).write_parquet(box / "team_box.parquet")
    return tmp_path


def _by_id(table):
    return {game["game_id"]: game for game in table.to_dicts()}


def test_strength_strict_delay_and_future_mutation(tmp_path):
    original = [
        _game(1, 0, 10, 20, delay=24),
        _game(2, 25.5, 10, 20, scores=(None, None)),
        _game(3, 26, 10, 20, scores=(None, None)),
        _game(4, 52, 10, 20, scores=(80, 0)),
    ]
    tables = _tables(tmp_path, [(1, 10, 13.0, 9.0), (4, 10, 20.0, 12.0)])
    base = _by_id(build(tables, pl.DataFrame(original[::-1])))
    changed = [*original[:3], {**original[3], "home_score": 1, "away_score": 100}]
    _tables(tmp_path, [(1, 10, 13.0, 9.0), (4, 10, 2.0, 1.0)])
    assert _by_id(build(tables, pl.DataFrame(changed))) == base

    assert base[2]["history_at"] is None
    assert (
        base[2]["bayes_margin"] == base[2]["graph_margin"] == base[2]["elo_margin"] == 0
    )
    assert base[2]["adjusted_pass_home"] == 7.0
    assert base[3]["history_at"] == original[0]["available_at"]
    assert base[3]["rolling5_margin"] == 40.0
    assert base[3]["bayes_margin"] > 0
    assert base[3]["adjusted_pass_home"] > 7.0
    assert base[3]["adjusted_rush_home"] > 4.0
    assert base[3]["adjusted_pass_rush_home"] > 0
    assert base[3]["adjusted_pass_home"] != base[3]["raw_pass_home"]

    delayed = [
        {**original[0], "available_at": original[3]["available_at"]},
        *original[1:],
    ]
    unavailable = _by_id(build(tables, pl.DataFrame(delayed)))
    assert unavailable[3]["history_at"] is None
    assert unavailable[3]["rolling5_margin"] == unavailable[3]["graph_margin"] == 0


def test_strength_neutral_graph_indirect_opponents_and_variants(tmp_path):
    games = pl.DataFrame(
        [
            _game(1, 0, 10, 20, neutral=True),
            _game(2, 30, 20, 30, neutral=True),
            _game(4, 60, 10, 30, neutral=True),
            _game(5, 60, 10, 30),
        ]
    )
    forecasts = _by_id(build(_tables(tmp_path, []), games))
    neutral, home = forecasts[4], forecasts[5]
    assert neutral["home_field"] == 0.0
    assert home["home_field"] == 1.0
    # Two +20 edges, ridge penalty 5, give strengths (20/6, 0, -20/6).
    assert neutral["graph_margin"] == pytest.approx(40 / 6, abs=0.004)
    assert neutral["matrix_factor_margin"] != 0.0
    assert neutral["adjusted_pass_home"] == neutral["raw_pass_home"] == 7.0
    assert neutral["bayes_home_points"] > 24 > neutral["bayes_away_points"]
    assert {column for _, columns in VARIANTS.values() for column in columns} == (
        set(neutral) - {"game_id", "history_at"}
    )
    assert VARIANTS["t01b"][1] == VARIANTS["t01c"][1]
    assert VARIANTS["t02"][1][:-2] == VARIANTS["t01b"][1]
    assert VARIANTS["t02"][1][:-1] == VARIANTS["t02_graph"][1]
