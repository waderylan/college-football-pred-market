import json
from http.client import HTTPConnection
from threading import Thread
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from satlab import lab
from satlab.core import zoo
from satlab.domains.cfb import batch, cohorts
from satlab.models import portable


def test_loopback_jobs_require_local_origin_and_valid_feature_names(tmp_path):
    class NoTraining:
        def __call__(self, *args):
            raise AssertionError("unexpected fit")

    jobs = lab.Jobs(tmp_path, NoTraining())
    server = lab.serve(SimpleNamespace(token="secret", jobs=jobs), 0)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        assert server.server_address[0] == "127.0.0.1"
        http = HTTPConnection(*server.server_address, timeout=5)
        headers = {"Content-Type": "application/json", "X-Lab-Token": "secret"}
        for override in (
            {"Origin": "https://example.org"},
            {"X-Lab-Token": "bad"},
            {"Host": "example.org"},
        ):
            http.request("POST", "/api/train", "{}", headers | override)
            response = http.getresponse()
            assert response.status == 403
            response.read()
        spec = {
            "name": "Unsafe",
            "task": "margin",
            "features": ["target"],
            "seed": 0,
            "pool": "full",
            "season": 2019,
            "algorithm": "ridge",
        }
        http.request("POST", "/api/train", json.dumps(spec), headers)
        response = http.getresponse()
        assert response.status == 400 and "features" in response.read().decode()
        assert not jobs.history()
        http.close()
    finally:
        server.shutdown()
        server.server_close()
        jobs.worker.shutdown()
        worker.join()


def test_custom_training_queue_persists_failure(tmp_path):
    def fail(*args):
        raise ValueError("example bad data")

    jobs = lab.Jobs(tmp_path, fail)
    spec = {
        "name": "Stress",
        "task": "margin",
        "features": ["elo_margin"],
        "seed": 42,
        "pool": "full",
        "season": 2020,
        "algorithm": "ridge",
    }
    job = jobs.submit(spec)
    jobs.worker.shutdown()
    row = jobs.get(job["id"])
    assert row["status"] == "failed" and "example bad data" in row["error"]
    assert jobs.history() == [row]
    with pytest.raises(ValueError):
        jobs.get("../../some-other-path")


def test_published_model_round_trip_and_corruption(tmp_path):
    data = pl.DataFrame({"x": [0.0, 1.0, None, 4.0, 5.0], "target": [1, 3, 2, 9, 11]})
    state = portable.fit(data, "ridge", ["x"], parameters={"alpha": 0.001})
    run = {"id": "regression/reference", "features": ["x"], "algorithm": "ridge"}
    zoo.publish(tmp_path, {"runs": [run]}, {run["id"]: state})
    model = zoo.load(tmp_path, run["id"])
    new = pl.DataFrame({"x": [None, 2.0, 6.0]})
    np.testing.assert_allclose(portable.predict(model, new), [2, 5, 13], atol=0.02)
    altered = tmp_path / "models.zip"
    altered.write_bytes(altered.read_bytes() + b"x")
    with pytest.raises(ValueError, match="archive checksum"):
        zoo.verify(tmp_path)


def test_frozen_split_and_forward_stack_cannot_fit_holdout_rows():
    from datetime import UTC, datetime, timedelta

    years = [2004, 2005, 2006, 2007]
    when = [datetime(t, 9, 1, tzinfo=UTC) for t in years]
    frame = pl.DataFrame(
        {
            "game_id": [1, 2, 3, 4],
            "season": years,
            "decision_at": when,
            "available_at": [t + timedelta(hours=13) for t in when],
            "target": [1, 3, 5, 77],
        }
    )
    membership = frame.select("season", "game_id").with_columns(
        pl.Series("role", ["train", "train", "train", "evaluation"]),
        pl.lit(True).alias("recent_training_pool"),
        pl.lit(2007).alias("evaluation_season"),
    )
    train, held = cohorts.split(frame, membership, 2007, "full", when[-1])
    early, validation = batch._inner(train)
    assert early["target"].to_list() == [1, 3]
    assert validation["target"].to_list() == [5] and held["target"].to_list() == [77]
    with pytest.raises(ValueError, match="separation"):
        cohorts.split(
            frame.with_columns(pl.lit(when[-1]).alias("available_at")),
            membership,
            2007,
            "full",
            when[-1],
        )
    forecasts = {
        name: np.array([5.0 if name == "elo" else -10.0]) for name in batch.MEMBERS
    }
    models = {
        name: {"algorithm": "mean", "constant": float(values[0]), "columns": []}
        for name, values in forecasts.items()
    }
    stack, _ = batch._stack(models, forecasts, validation)
    assert portable.predict(stack, held)[0] == pytest.approx(5.0)
    assert portable.predict(stack, held.with_columns(pl.lit(-999).alias("target")))[
        0
    ] == pytest.approx(5.0)
