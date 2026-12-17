from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from satlab import lab
from satlab.core import zoo
from satlab.core.contracts import ContractError
from satlab.domains.cfb import custom
from satlab.models import portable


def _spec(**changes):
    return {
        "name": "   My test 1   ",
        "task": "margin",
        "algorithm": "ridge",
        "features": ["rolling5_margin"],
        "season": 2020,
        "pool": "full",
        "seed": 42,
        **changes,
    }


def test_custom_spec_rejects_unknown_inputs_and_unsafe_parameters():
    assert custom.validate(_spec())["name"] == "My test 1"
    assert custom.validate(_spec(parameters={"alpha": 10}))["parameters"] == {
        "alpha": 10
    }
    for changes in (
        {"name": "<script>"},
        {"task": "../margin"},
        {"features": ["target"]},
        {"features": ["rolling5_margin", "rolling5_margin"]},
        {"seed": True},
        {"season": 2026},
        {"algorithm": "catboost", "parameters": {"depth": 2.0}},
        {"algorithm": "catboost", "parameters": {"iterations": 201}},
        {"parameters": {"alpha": float("nan")}},
        {"parameters": {"thread_count": 1}},
        {"parameters": {"alpha": 0}},
        {"parameters": None},
    ):
        with pytest.raises(ContractError):
            custom.validate(_spec(**changes))
    assert set(custom.options()) == {"margin", "pace", "drive", "passer"}


def test_custom_trains_before_holdout_and_exports_portable_predictions(tmp_path):
    output = tmp_path / "batch"
    catalog = output / "zoo"
    catalog.mkdir(parents=True)
    (catalog / "catalog.js").write_text(
        'window.ZOO = {"runs":[{"id":"reference"}],"snapshot":"snapshot"};\n'
    )
    tables = tmp_path / "snapshot" / "tables"
    (tables / "football").mkdir(parents=True)
    jobs = lab.Jobs(output / "jobs", None)
    key = "b" * 24
    destination = jobs.path / key
    destination.mkdir()
    rows, membership = [], []
    for year in (2018, 2019, 2020):
        for index in range(15):
            game_id = year * 100 + index
            time = datetime(year, 9, 1, tzinfo=UTC) + timedelta(days=index)
            rows.append(
                {
                    "season": year,
                    "game_id": game_id,
                    "decision_at": time,
                    "available_at": time + timedelta(hours=24),
                    "target": index * 3 - 20,
                    "rolling5_margin": float(index),
                    "elo_margin": 0.0,
                    "home_field": 1.0,
                    "interconference": index % 2 == 0,
                }
            )
            membership.append(
                {
                    "season": year,
                    "game_id": game_id,
                    "evaluation_season": 2020,
                    "role": "stress" if year == 2020 else "train",
                    "recent_training_pool": True,
                }
            )
    inputs = pl.DataFrame(rows)
    inputs.write_parquet(output / "margin.parquet")
    pl.DataFrame(membership).write_parquet(tables / "football/folds.parquet")

    result = custom.train(output, tables, _spec(), destination)
    run = result["run"]
    assert run["stress"] and run["train_seasons"] == [2018, 2019]
    assert run["eval_rows"] == 15
    assert run["gain"] > 0
    assert result["importance"][0]["name"] == "rolling5_margin"
    assert result["importance"][0]["value"] > 0
    stored = zoo.verify(destination)
    assert stored["spec"]["name"] == "My test 1"
    assert len(stored["runs"]) == 2
    held = inputs.filter(pl.col("season") == 2020)
    predictions = portable.predict(zoo.load(destination, run["id"]), held)
    parquet = pl.read_parquet(destination / run["predictions"])
    np.testing.assert_allclose(predictions, parquet["prediction"].to_numpy())
    with pytest.raises(ContractError, match="invalid_custom_destination"):
        custom.train(output, tables, _spec(), destination)
    jobs._save(
        {"id": key, "status": "completed", "spec": stored["spec"], "result": result}
    )
    saved = lab.LocalZoo(catalog, "snapshot")
    first = saved.save(jobs, key)
    assert first == saved.save(jobs, key)
    assert first["run"]["saved_id"] == key
    assert first["run"]["name"] == "My test 1"
    destination.rename(tmp_path / "archived_job")
    reopened = lab.LocalZoo(catalog, "snapshot")
    assert reopened.list_runs() == [first["run"]]
    np.testing.assert_allclose(
        portable.predict(zoo.load(reopened.custom / key, run["id"]), held), predictions
    )
    with pytest.raises(ValueError):
        reopened.read("../jobs")
    (reopened.custom / key / "custom.parquet").write_bytes(b"invalid predictions")
    with pytest.raises(ValueError, match="Inconsistent"):
        reopened.read(key)
