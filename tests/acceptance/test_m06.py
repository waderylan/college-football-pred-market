"""End-to-end checks using separate processes and independent numeric oracles."""

import csv
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _cli(home, *args):
    env = dict(os.environ, SATLAB_HOME=str(home))
    result = subprocess.run(
        ["satlab", *args],
        check=False,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        encoding="utf8",
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    return json.loads(result.stdout)


def _prepare(home, perturb=False):
    data = home / "season"
    subprocess.run(
        [sys.executable, str(ROOT / "fixtures/cfb/generate.py"), "--out", str(data)],
        check=True,
    )
    path = data / "schedule.csv"
    with path.open(newline="") as stream:
        schedule = list(csv.DictReader(stream))
    # One neutral game makes the first training fold's Elo column nonconstant.
    schedule[0]["neutral"] = "true"
    if perturb:
        # Change all four held-out outcomes. Only a later fold may train on them.
        path_plays = data / "plays.parquet"
        plays = pl.read_parquet(path_plays)
        held = pl.col("game_id").str.contains(r"^week-0[34]-")
        # Introduce an unseen team after both folds, so joint preprocessing
        # would also change missingness in the earlier training data.
        later = pl.col("game_id") == schedule[-1]["game_id"]
        schedule[-1]["away_id"] = "99"
        with (data / "aliases.csv").open("a", encoding="utf8") as aliases:
            aliases.write("sportsdataverse,99,team-99,2020-01-01T00:00:00Z,\n")
        plays.with_columns(
            pl.when(later)
            .then(pl.lit("99"))
            .otherwise(pl.col("awayTeamId"))
            .alias("awayTeamId"),
            pl.when(held)
            .then(99)
            .otherwise(pl.col("awayFinalScore"))
            .alias("awayFinalScore"),
        ).write_parquet(path_plays)
        # Change the home advantage feature later than either evaluation window.
        schedule[-1]["neutral"] = "true"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(schedule[0]))
        writer.writeheader()
        writer.writerows(schedule)
    return _cli(
        home,
        "cfb",
        "import",
        "--plays",
        data / "plays.parquet",
        "--schedule",
        path,
        "--aliases",
        data / "aliases.csv",
        "--outcomes",
        data / "outcomes.csv",
    )["snapshot_id"]


def _run(home, sid, task):
    result = _cli(home, "run", f"configs/cfb_{task}.yaml", "--snapshot", sid)
    path = home / "runs" / result["run_id"]

    def read(name):
        return json.loads((path / name).read_text(encoding="utf8"))

    scores = read("scores.json")
    assert scores["primary"] == result["primary"]
    return (
        pl.read_parquet(path / "predictions.parquet").to_dicts(),
        read("fitted.json")["models"],
        scores,
    )


@pytest.fixture(scope="module")
def repeated(tmp_path_factory):
    outputs = []
    for _ in range(2):
        home = tmp_path_factory.mktemp("independent")
        sid = _prepare(home)
        outputs.append({task: _run(home, sid, task) for task in ("margin", "win")})
    return outputs


def _predictions(rows):
    output = {
        (r["model_id"], r["fold_id"], r["group_id"]): r["prediction"] for r in rows
    }
    assert len(output) == len(rows)
    return output


def test_fit_is_fold_local(repeated, tmp_path):
    rows, states, original_scores = repeated[0]["margin"]
    changed, changed_states, new_scores = _run(
        tmp_path, _prepare(tmp_path, True), "margin"
    )
    fold = next(r["fold_id"] for r in rows if r["group_id"] == "week-03-1")
    for model, folds in states.items():
        before, after = folds[fold].copy(), changed_states[model][fold].copy()
        if before["estimator"] == "catboost":
            # The native format includes per-fit metadata. Compare prediction
            # behavior, including on inputs outside the tiny held-out sample.
            import base64

            import numpy as np
            from catboost import CatBoostRegressor

            size = len(before["columns"]) + len(
                before["preprocessing"]["indicator_columns"]
            )
            probes = np.random.default_rng(42).normal(size=(64, size))
            outputs = []
            for state in (before, after):
                path = tmp_path / "fitted.cbm"
                path.write_bytes(base64.b64decode(state.pop("native_base64")))
                fitted = CatBoostRegressor().load_model(str(path))
                outputs.append(fitted.predict(probes, thread_count=1))
            np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-10, rtol=0)
        assert before == after
    # Independently derive the four Elo deltas and the univariate ridge solution.
    # Week one has a neutral 11 vs 12 game and non-neutral 13 vs 14 game.
    shift = 20 / (1 + 10 ** (55 / 400))
    x = [0.0, 55.0, 55.0 + shift - 10, 55.0 - 10 + shift]
    y = [5.0, 5.0, -3.0, 9.0]
    mu = statistics.mean(x)
    sd = statistics.pstdev(x)
    z = [(v - mu) / sd for v in x]
    beta = sum(v * (t - statistics.mean(y)) for v, t in zip(z, y, strict=True)) / (
        sum(v * v for v in z) + 1
    )
    model = states["elo_line"][fold]
    assert model["preprocessing"]["means"] == pytest.approx([mu])
    assert model["preprocessing"]["scales"] == pytest.approx([sd])
    assert model["coefficients"] == pytest.approx([beta], abs=1e-10)
    assert model["intercept"] == pytest.approx(4)

    def first(rs):
        return _predictions([r for r in rs if r["fold_id"] == fold])

    assert first(rows) == pytest.approx(first(changed), abs=1e-10, rel=0)
    assert new_scores["primary"]["mean"] > original_scores["primary"]["mean"]
    assert _predictions(rows) != _predictions(changed)


def test_cli_reproduces_predictions(repeated):
    expected = {"week-03-1": 13, "week-03-2": 7, "week-04-1": 5, "week-04-2": 5}
    for task in ("margin", "win"):
        rows, _, scores = repeated[0][task]
        other, _, _ = repeated[1][task]
        assert _predictions(rows) == pytest.approx(
            _predictions(other), abs=1e-10, rel=0
        )
        assert {r["group_id"] for r in rows} == set(expected)
        assert all(r["status"] == "ok" for r in rows)
        for model, actual in scores["primary"].items():
            predictions = {
                r["group_id"]: r["prediction"] for r in rows if r["model_id"] == model
            }
            assert predictions.keys() == expected.keys()
            if task == "margin":
                loss = statistics.mean(
                    abs(predictions[k] - v) for k, v in expected.items()
                )
            else:
                # Each evaluation game in this invented season is a home win.
                loss = statistics.mean(-math.log(p) for p in predictions.values())
                brier = statistics.mean((1 - p) ** 2 for p in predictions.values())
                assert scores["diagnostics"]["brier"][model] == pytest.approx(brier)
            assert actual == pytest.approx(loss)
        assert len(set(scores["primary"].values())) > 1


def test_config_fails_before_fit(tmp_path):
    home = tmp_path / "home"
    config = tmp_path / "experiment config.yaml"
    original = (ROOT / "configs" / "cfb_margin.yaml").read_text(encoding="utf8")

    def run(*args, status=0):
        result = subprocess.run(
            ["satlab", *args],
            cwd=tmp_path,
            env={**os.environ, "SATLAB_HOME": str(home)},
            capture_output=True,
            text=True,
            encoding="utf8",
            check=False,
        )
        assert result.returncode == status, (result.stdout, result.stderr)
        return json.loads(result.stdout)

    cases = [
        ("features: [form, elo]", "features: [vorm, elo]", "unknown_feature", "vorm"),
        ("seed: 42", "seed: 42\nseed: 17", "duplicate_yaml_key", "seed"),
        ("alpha: 1.0", "alpha: -1.0", "invalid_parameter", "models.1.alpha"),
        (
            "columns: [elo_delta]",
            "columns: [target]",
            "invalid_feature_column",
            "target",
        ),
        ("metric: mae", "metric: brier", "incompatible_metric", "brier"),
    ]
    for old, new, code, key in cases:
        config.write_text(original.replace(old, new, 1), encoding="utf8")
        assert run("run", str(config), "--snapshot", "0" * 64, status=2) == {
            "error": code,
            "key": key,
        }
        assert not (home / "runs").exists()

    args = ("run", str(config), "--snapshot", _prepare(home))
    config.write_text(original, encoding="utf8")
    first = run(*args)
    config.write_text(original.replace("alpha: 1.0", "alpha: 2.0", 1), encoding="utf8")
    changed = run(*args)
    assert first["experiment_id"] != changed["experiment_id"]
    assert first["run_id"] != changed["run_id"]
