"""Publish and verify the archived Batch 2 runs through the existing model zoo."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from satlab.core import zoo, zoo_stats
from satlab.domains.cfb import research
from satlab.domains.cfb.batch2_features import EVALUATION, KEY, PLAY_KEY

FAMILIES = ("sequence", "tabular", "players")


def _checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sources(root):
    for family in FAMILIES:
        folder = root / family
        catalog = json.loads((folder / "catalog.json").read_bytes())
        states = json.loads((folder / "states.json").read_bytes())
        for record in catalog["runs"]:
            run = record.copy()
            if family == "players":
                relative = (
                    Path("predictions/passer")
                    / str(run["season"])
                    / run["pool"]
                    / run["predictions"]
                )
            else:
                relative = Path(run["predictions"])
            path = folder / relative
            predictions = pl.scan_parquet(path)
            count = (
                pl.struct("game_id", "team_id").n_unique()
                if family == "players"
                else pl.len()
            )
            if predictions.select(count).collect().item() != run["eval_rows"]:
                raise ValueError(f"Evaluation row count changed for {run['id']}")
            run.update(
                family=family,
                prediction_path=path.relative_to(root).as_posix(),
                predictions_sha256=_checksum(path),
            )
            yield run, states[run["id"]]


def _paired_metrics(root, runs, tables):
    week = pl.read_parquet(tables / "football/games.parquet").select(
        *KEY, pl.col("scheduled_utc").dt.strftime("%G-W%V").alias("block")
    )
    for season in EVALUATION:
        context = (
            pl.scan_parquet(root / "presnap.parquet")
            .filter(pl.col("season") == season)
            .select(
                *PLAY_KEY,
                "period",
                "remaining_seconds",
                "start_home_score",
                "start_away_score",
            )
            .collect()
        )
        selected = [
            run for run in runs if run["task"] == "in_game" and run["season"] == season
        ]
        cohorts = []
        match = None
        for run in selected:
            frame = pl.read_parquet(
                root / run["prediction_path"],
                columns=[*PLAY_KEY, "target", "probability"],
            ).sort(PLAY_KEY)
            identity = frame.select(*PLAY_KEY, "target")
            if identity.n_unique(PLAY_KEY) != identity.height or (
                match is not None and not match.equals(identity)
            ):
                raise ValueError(f"Different pre-play evaluation rows for {run['id']}")
            match = identity
            p = pl.col("probability").cast(pl.Float64)
            y = pl.col("target")
            if not frame.select(p.is_between(0, 1).fill_null(False).all()).item():
                raise ValueError(f"Invalid probability for {run['id']}")
            safe = p.clip(1e-12, 1 - 1e-12)
            losses = (
                frame.join(context, on=PLAY_KEY, validate="1:1")
                .join(week, on=KEY, validate="m:1")
                .select(
                    pl.lit(run["model"]).alias("model"),
                    pl.col("game_id").cast(pl.String).alias("group_id"),
                    "block",
                    "period",
                    "remaining_seconds",
                    (pl.col("start_home_score") - pl.col("start_away_score"))
                    .abs()
                    .alias("absolute_lead"),
                    y.alias("actual"),
                    p.alias("estimated"),
                    (-y * safe.log() - (1 - y) * (1 - safe).log()).alias("log_loss"),
                    ((p - y) ** 2).alias("brier"),
                )
            )
            cohorts.append(
                losses.select("model", "group_id", "block", "log_loss", "brier")
            )
            run["situations"] = _situations(losses)
            run["calibration"], run["metrics"]["ece"] = _calibration(losses)
        report = zoo_stats.loss_report(
            pl.concat(cohorts),
            primary="log_loss",
            baseline="prior_logistic",
            seed=season,
        )
        for run in selected:
            scores = report[run["model"]]
            for name, value in scores["metrics"].items():
                if not np.isclose(value, run["metrics"][name], rtol=1e-6, atol=1e-8):
                    raise ValueError(f"Prediction metrics differ for {run['id']}")
            run.update(gain=scores["gain"], ci=scores["ci"])


def _situations(losses):
    groups = {
        "first_half": pl.col("period") <= 2,
        "second_half": pl.col("period") >= 3,
        "final_five_close": (pl.col("remaining_seconds") <= 300)
        & (pl.col("absolute_lead") <= 8),
    }
    result = {}
    for name, condition in groups.items():
        rows = losses.filter(condition)
        if rows.height:
            metrics = rows.group_by("group_id").agg(pl.col("log_loss", "brier").mean())
            result[name] = {
                "games": metrics.height,
                "plays": rows.height,
            } | metrics.select(pl.col("log_loss", "brier").mean()).row(0, named=True)
    return result


def _calibration(losses):
    weighted = losses.with_columns((1.0 / pl.len().over("group_id")).alias("weight"))
    bins = (
        weighted.group_by(
            (pl.col("estimated") * 10).floor().clip(0, 9).cast(pl.Int32).alias("bin")
        )
        .agg(
            pl.len().alias("count"),
            pl.col("weight").sum(),
            (pl.col("estimated") * pl.col("weight")).sum().alias("estimated"),
            (pl.col("actual") * pl.col("weight")).sum().alias("actual"),
        )
        .sort("bin")
        .with_columns(pl.col("estimated", "actual") / pl.col("weight"))
    )
    rows = bins.to_dicts()
    ece = (
        sum(row["weight"] * abs(row["estimated"] - row["actual"]) for row in rows)
        / bins["weight"].sum()
    )
    return rows, ece


def _summary(runs):
    groups = {}
    for run in runs:
        if not run.get("stress", run["season"] == research.STRESS):
            groups.setdefault((run["task"], run["model"], run["pool"]), []).append(run)
    summaries = []
    for (task, model, pool), group in sorted(groups.items()):
        metrics = set.intersection(*(set(row["metrics"]) for row in group))
        summaries.append(
            {
                "task": task,
                "model": model,
                "pool": pool,
                "seasons": sorted(row["season"] for row in group),
                "metrics": {
                    metric: mean(row["metrics"][metric] for row in group)
                    for metric in sorted(metrics)
                },
            }
        )
    return summaries


def publish(home):
    root = home / "batch2"
    tables = research.verified_tables(home)
    models, runs = {}, []
    for run, state in _sources(root):
        if (
            run["id"] in models
            or not run["train_seasons"]
            or max(run["train_seasons"]) >= run["season"]
        ):
            raise ValueError(f"Invalid Batch 2 run: {run['id']}")
        models[run["id"]] = state
        runs.append(run)
    if {run["season"] for run in runs if run["task"] == "in_game"} != set(EVALUATION):
        raise ValueError("Incomplete pre-play evaluation seasons")
    for model in {run["model"] for run in runs if run["task"] == "in_game"}:
        if {run["season"] for run in runs if run["model"] == model} != set(EVALUATION):
            raise ValueError(f"Incomplete model: {model}")
    _paired_metrics(root, runs, tables)
    destination = root / "zoo"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=root) as directory:
        stage = Path(directory) / "zoo"
        zoo.publish(
            stage,
            {
                "family": "batch2",
                "snapshot": tables.parent.name,
                "runs": runs,
                "summary": _summary(runs),
                "presnap_sha256": _checksum(root / "presnap.parquet"),
            },
            models,
        )
        stage.rename(destination)
    return runs


def verify(home):
    root = home / "batch2"
    catalog = zoo.verify(root / "zoo")
    if catalog["snapshot"] != research.verified_tables(home).parent.name:
        raise ValueError("Batch 2 archive version differs from the local dataset")
    if _checksum(root / "presnap.parquet") != catalog["presnap_sha256"]:
        raise ValueError("Batch 2 feature checksum mismatch")
    for run in catalog["runs"]:
        if _checksum(root / run["prediction_path"]) != run["predictions_sha256"]:
            raise ValueError(f"Batch 2 prediction checksum mismatch: {run['id']}")
    return catalog


def game_predictions(home, run_id, game_id):
    root = home / "batch2"
    catalog = zoo.read_catalog(root / "zoo")
    run = next((row for row in catalog["runs"] if row["id"] == run_id), None)
    if run is None or run["task"] != "in_game":
        raise KeyError("Unknown pre-play model run")
    path = root / run["prediction_path"]
    if _checksum(path) != run["predictions_sha256"]:
        raise ValueError("Batch 2 prediction checksum mismatch")
    data = pl.scan_parquet(path)
    columns = [
        name
        for name in (
            "game_play_number",
            "probability",
            "action_probabilities",
            "predicted_yards",
            "turnover_probability",
            "prediction_drives",
            "prediction_home_points",
            "prediction_away_points",
        )
        if name in data.collect_schema()
    ]
    rows = (
        data.filter(pl.col("game_id") == game_id)
        .select(columns)
        .sort("game_play_number")
        .collect()
    )
    return {"run": run_id, "game_id": game_id, "rows": rows.to_dicts()}


def replay(home, catalog):
    """Reload every fitted state and reproduce predictions for one full game per run."""
    from satlab.domains.cfb import batch2_sequences, batch2_tabular
    from satlab.models import portable

    root = home / "batch2"
    presnap = pl.scan_parquet(root / "presnap.parquet")
    passer = pl.scan_parquet(root / "players/passer.parquet")
    timings = {}
    for run in catalog["runs"]:
        data = pl.scan_parquet(root / run["prediction_path"])
        game = data.select(pl.col("game_id").first()).collect().item()
        expected = data.filter(pl.col("game_id") == game).collect()
        state = zoo.load(root / "zoo", run["id"])
        if run["family"] == "players":
            order = ["game_id", "team_id", "candidate_id"]
            rows = passer.filter(pl.col("game_id") == game).collect().sort(order)
            expected = expected.sort(order)
            before = perf_counter()
            result = {"prediction": portable.predict(state, rows)}
        else:
            rows = presnap.filter(pl.col("game_id") == game).collect().sort(PLAY_KEY)
            expected = expected.sort(PLAY_KEY)
            runner = (
                batch2_sequences.forecast
                if run["family"] == "sequence"
                else batch2_tabular.predict
            )
            before = perf_counter()
            result = runner(state, rows)
        elapsed = (perf_counter() - before) * 1000
        timings.setdefault(run["model"], []).append(elapsed)
        for key, value in result.items():
            wanted = expected[key].to_numpy()
            np.testing.assert_allclose(
                value, wanted, rtol=2e-5, atol=2e-5, err_msg=run["id"]
            )
    return {
        name: round(float(np.median(values)), 2)
        for name, values in sorted(timings.items())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["publish", "verify", "replay"])
    parser.add_argument("--home", type=Path, default=Path(".local"))
    args = parser.parse_args()
    if args.action == "publish":
        print(f"Published {len(publish(args.home))} Batch 2 runs.")
    else:
        catalog = verify(args.home)
        print(f"Verified {len(catalog['runs'])} Batch 2 runs.")
        if args.action == "replay":
            import torch

            torch.set_num_threads(2)
            from threadpoolctl import threadpool_limits

            with threadpool_limits(limits=2):
                print(
                    "Median CPU milliseconds per full game, including inference setup:",
                    replay(args.home, catalog),
                )


if __name__ == "__main__":
    main()
