from datetime import UTC, datetime

import polars as pl
import pytest

from satlab.core.publication import publish, verify
from satlab.domains.cfb.research import folds, spreads
from satlab.domains.cfb.sources import check_sources


def test_noncontiguous_membership_holds_out_all_prior_evaluations():
    seasons = list(range(2004, 2027))
    games = pl.DataFrame(
        {
            "game_id": [10000 + y for y in seasons],
            "season": seasons,
            "scheduled_utc": [datetime(y + 1, 1, 3, tzinfo=UTC) for y in seasons],
        }
    )
    table = folds(games)
    assert set(table["evaluation_season"]) == {
        2007,
        2010,
        2013,
        2016,
        2019,
        2020,
        2022,
        2025,
    }
    train = [
        2004,
        2005,
        2006,
        2008,
        2009,
        2011,
        2012,
        2014,
        2015,
        2017,
        2018,
        2021,
        2023,
        2024,
    ]
    for (target,), part in table.group_by("evaluation_season"):
        expected = [s for s in train if s < target]
        assert sorted(part.filter(pl.col("role") == "train")["season"]) == expected
        assert sorted(part.filter("recent_training_pool")["season"]) == expected[-3:]
        assert part.filter(pl.col("role") != "train").select(
            "game_id", "role"
        ).rows() == [(10000 + target, "stress" if target == 2020 else "evaluation")]
    with pytest.raises(ValueError, match="duplicate"):
        folds(pl.concat([games, games.head(1)]))
    with pytest.raises(ValueError, match="outside"):
        folds(games.with_columns(pl.col("scheduled_utc").dt.offset_by("1mo")))
    with pytest.raises(ValueError, match="missing"):
        folds(games.slice(1))


def test_spreads_require_numeric_line_and_consistent_source():
    lines = pl.DataFrame(
        {
            "season": [2025] * 6,
            "game_id": range(6),
            "game_spread": [-3.0, 2.5, None, 5.0, -4.0, 8.0],
            "home_team_spread": [-3.0, -2.5, None, -5.0, -4.0, -7.0],
            "home_favorite": [True, True, False, False, True, True],
            "odds_source": [
                "core_odds_api",
                "default",
                "summary_pickcenter",
                *(["core_odds_api"] * 3),
            ],
            "game_spread_available": [True, False, True, True, True, True],
        }
    )
    result, counts = spreads(lines, lines.filter(pl.col("game_id") != 4))
    assert result.rows() == [(2025, 0, -3.0, "core_odds_api")]
    assert counts["outside_cohort"] == 1
    assert counts["invalid_or_unavailable"] == 4
    with pytest.raises(ValueError, match="duplicate"):
        spreads(pl.concat([lines, lines.head(1)]), lines)


def test_recorded_checksums_cannot_override_publisher(tmp_path):
    folder = tmp_path / "sportsdataverse"
    folder.mkdir()
    (folder / "manifest.json").write_text(
        '{"files":[{"path":"file.csv","sha256":"abc","upstream_sha256":"def"}]}'
    )
    with pytest.raises(ValueError, match="publisher"):
        check_sources(tmp_path, {"sportsdataverse/file.csv": {"sha256": "abc"}})


def _convert(root, out, inputs):
    frame = pl.read_csv(root / "sample.csv")
    frame.write_parquet(out / "sample.parquet")
    return {"sum": frame["x"].sum()}


def test_publication_rejects_changed_inputs_outputs_recipe_and_manifest(tmp_path):
    root, home = tmp_path / "data", tmp_path / "verified"
    root.mkdir()
    source = root / "sample.csv"
    source.write_text("x\n1\n")
    version = publish(root, home, {"format": 1}, _convert)
    assert verify(root, home, {"format": 1}) == version
    with pytest.raises(ValueError, match="recipe"):
        verify(root, home, {"format": 2})
    source.write_text("x\n9\n")
    with pytest.raises(ValueError, match="inputs"):
        verify(root, home, {"format": 1})
    source.write_text("x\n1\n")
    extra = root / "additional.csv"
    extra.write_text("x\n2\n")
    with pytest.raises(ValueError, match="additional.csv"):
        verify(root, home, {"format": 1})
    extra.unlink()
    table = version / "tables/sample.parquet"
    pl.DataFrame({"x": [9]}).write_parquet(table)
    with pytest.raises(ValueError, match="tables"):
        verify(root, home, {"format": 1})
    with pytest.raises(ValueError, match="tables"):
        publish(root, home, {"format": 1}, _convert)
    (version / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        verify(root, home, {"format": 1})


def test_failed_publication_preserves_current_and_never_accepts_source_drift(tmp_path):
    root, home = tmp_path / "data", tmp_path / "verified"
    root.mkdir()
    source = root / "sample.csv"
    source.write_text("x\n1\n")
    version = publish(root, home, {}, _convert)

    def drift(root, out, inputs):
        result = _convert(root, out, inputs)
        source.write_text("x\n2\n")
        return result

    with pytest.raises(ValueError, match="during build"):
        publish(root, home, {}, drift)
    assert (home / "CURRENT").read_text().strip() == version.name
    assert pl.read_parquet(version / "tables/sample.parquet").rows() == [(1,)]
    with pytest.raises(ValueError, match="inputs"):
        verify(root, home, {})
