"""Run the registered first batch against an immutable local research archive."""

import argparse
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
from scipy.optimize import nnls

from satlab.core import zoo, zoo_stats
from satlab.core.store import canonical_json
from satlab.domains.cfb import (
    cohorts,
    passers,
    possessions,
    research,
    scoring,
    strength,
)
from satlab.models import portable

SEED = 42
TASKS = {
    "margin": {"label": "Game margin", "primary": "mae", "baseline": "elo"},
    "pace": {
        "label": "Possessions & totals",
        "primary": "total_crps",
        "baseline": "d01_fixed_pace",
    },
    "drive": {
        "label": "Drive outcome",
        "primary": "log_loss",
        "baseline": "d02_field_empirical",
    },
    "passer": {"label": "Primary passer", "primary": "log_loss", "baseline": "carry"},
}
METRICS = {
    "mae": "Mean absolute error",
    "interconference_mae": "Interconference MAE",
    "log_loss": "Log loss",
    "brier": "Brier score",
    "accuracy": "Accuracy",
    "ece": "Calibration error",
    "total_mae": "Total points MAE",
    "total_crps": "Total points CRPS",
}
MEMBERS = ("elo", "linear", "t01b", "t01c", "t02")
CLASSES = {"margin": 0, "pace": 0, "drive": len(possessions.DRIVE_CLASSES), "passer": 2}


def variants():
    margin = strength.VARIANTS.copy()
    for name in ("t01b", "t01c"):
        algorithm, features = margin[name]
        margin[name + "_main"] = (
            algorithm,
            [c for c in features if "pass_rush" not in c],
        )
    return {
        "margin": margin,
        "pace": possessions.PACE_VARIANTS,
        "drive": possessions.DRIVE_VARIANTS,
        "passer": passers.VARIANTS,
    }


def _inner(frame):
    """Reserve the latest eligible training season for strictly forward predictions."""
    last = frame["season"].max()
    hold = frame.filter(pl.col("season") == last)
    fit = frame.filter(pl.col("season") < last)
    if not fit.height or fit["available_at"].max() >= hold["decision_at"].min():
        raise ValueError("invalid inner split")
    return fit, hold


def _stack(fitted, forward, hold):
    x = np.column_stack([forward[name] for name in MEMBERS])
    weights, _ = nnls(x, hold["target"].to_numpy())
    if not weights.sum():
        raise ValueError("degenerate ensemble")
    weights /= weights.sum()
    components = [fitted[name] for name in MEMBERS]
    columns = sorted({c for m in components for c in m["columns"]})
    return {
        "algorithm": "stack",
        "columns": columns,
        "classes": 0,
        "members": components,
        "weights": weights.tolist(),
        "parameters": {
            "method": "normalized nonnegative least squares",
            "weights": dict(zip(MEMBERS, weights.tolist(), strict=True)),
            "weight_season": hold["season"].max(),
        },
    }, x @ weights


def _rate(frame):
    return float(frame["regulation_total"].sum() / frame["target"].sum())


def train_models(task, train, custom=None):
    """Return final fits and isolated calibration estimates. No evaluation frame is accepted."""
    specs = variants()[task]
    if custom:
        control = TASKS[task]["baseline"]
        specs = {
            "custom": (custom["algorithm"], custom["features"]),
            control: specs[control],
        }
    models, timing, forward = {}, {}, {}
    if task in ("margin", "pace"):
        early, hold = _inner(train)
    for name, (algorithm, columns) in specs.items():
        start = perf_counter()
        if set(columns) & {
            "season",
            "game_id",
            "candidate_id",
            "team_id",
            "drive_id",
            "regulation_total",
            "target",
            "available_at",
        }:
            raise ValueError("forbidden estimator input")
        params = custom["parameters"] if name == "custom" else {}
        seed = custom["seed"] if name == "custom" else SEED
        state = portable.fit(
            train,
            algorithm,
            columns,
            classes=CLASSES[task],
            seed=seed,
            parameters=params,
        )
        if task == "passer":
            state["group_by"] = ["game_id", "team_id"]
            state["parameters"]["normalization"] = "within candidate set"
        if task == "drive":
            state["parameters"]["classes"] = list(possessions.DRIVE_CLASSES.values())
        if task in ("margin", "pace"):
            inner = portable.fit(
                early, algorithm, columns, seed=seed, parameters=params
            )
            estimate = portable.predict(inner, hold)
            if task == "pace":
                estimate = scoring.total_center(hold, estimate, _rate(early))
                state["rate"] = _rate(train)
            forward[name] = estimate
        models[name] = state
        timing[name] = perf_counter() - start
    if task == "margin" and not custom:
        start = perf_counter()
        models["stack"], forward["stack"] = _stack(models, forward, hold)
        timing["stack"] = perf_counter() - start + sum(timing[k] for k in MEMBERS)
    for name, estimate in forward.items():
        residual = (
            hold["regulation_total" if task == "pace" else "target"].to_numpy()
            - estimate
        )
        state = models[name]
        state["sigma"] = max(1.0, float(np.sqrt(np.mean(residual**2))))
        state["parameters"].update(
            sigma=state["sigma"], calibration_season=hold["season"].max()
        )
        if task == "pace":
            state["parameters"]["fallback_points_per_drive"] = state["rate"]
    return models, timing


def evaluate(task, season, pool, train, test, cutoff, output, custom=None):
    models, times = train_models(task, train, custom)
    table = TASKS[task]
    blocks = test.select(
        "game_id", pl.col("decision_at").dt.strftime("%G-W%V").alias("block")
    ).unique()
    records, states, losses = [], {}, []
    folder = output if custom else output / task / str(season) / pool
    folder.mkdir(parents=True, exist_ok=bool(custom))
    for name, state in models.items():
        run_id = f"{task}/{name}/{season}/{pool}"
        pred = portable.predict(state, test)
        per_row, diagnostics, saved = scoring.score(task, test, pred, state)
        row_loss = (
            per_row.drop("team_id", strict=False)
            .join(blocks, on="game_id", validate="m:1")
            .with_columns(
                pl.col("game_id").cast(pl.String).alias("group_id"),
                pl.lit(name).alias("model"),
            )
            .drop("game_id")
        )
        losses.append(row_loss)
        saved.write_parquet(folder / f"{name}.parquet")
        metrics = diagnostics["metrics"]
        records.append(
            {
                "id": run_id,
                "task": task,
                "model": name,
                "algorithm": state["algorithm"],
                "pool": pool,
                "season": season,
                "stress": season == research.STRESS,
                "train_seasons": sorted(set(train["season"])),
                "train_rows": train.height,
                "train_games": train["game_id"].n_unique(),
                "eval_rows": per_row.height,
                "predictions": f"{name}.parquet",
                "seed": custom["seed"] if name == "custom" else SEED,
                "eval_games": test["game_id"].n_unique(),
                "cutoff": cutoff.isoformat(),
                "features": state["columns"],
                "parameters": state["parameters"],
                "seconds": round(times[name], 6),
                "calibration": diagnostics["calibration"],
                "metrics": metrics,
            }
        )
        states[run_id] = state
    scores = zoo_stats.loss_report(
        pl.concat(losses, how="vertical_relaxed"),
        primary=table["primary"],
        baseline=table["baseline"],
        seed=SEED + season,
    )
    for run in records:
        score = scores[run["model"]]
        run["metrics"].update(score["metrics"])
        run.update(gain=score["gain"], ci=score["ci"], draws=score["draws"])
    return records, states


def summarize(runs):
    by_model = defaultdict(list)
    for run in runs:
        if not run["stress"]:
            by_model[run["task"], run["model"], run["pool"]].append(run)
    summary = []
    for (task, model, pool), parts in by_model.items():
        if sorted(r["season"] for r in parts) != list(research.EVALUATION):
            raise ValueError("incomplete historical folds")
        common = set.intersection(*(set(r["metrics"]) for r in parts))
        metrics = {
            key: float(np.mean([r["metrics"][key] for r in parts])) for key in common
        }
        gains = np.mean([r["draws"] for r in parts], axis=0)
        summary.append(
            {
                "task": task,
                "model": model,
                "pool": pool,
                "metrics": metrics,
                "gain": float(np.mean([r["gain"] for r in parts])),
                "ci": np.quantile(gains, [0.025, 0.975]).tolist(),
            }
        )
    for run in runs:
        del run["draws"]
    return summary


def _source():
    modules = [
        cohorts,
        passers,
        possessions,
        research,
        scoring,
        strength,
        zoo,
        zoo_stats,
        portable,
    ]
    sources = [Path(m.__file__) for m in modules] + [Path(__file__)]
    return zoo.checksum(
        canonical_json({p.name: p.read_text(encoding="utf8") for p in sources}).encode()
    )


def _catalog(snapshot, source, exclusions, delay_hours):
    return {
        "title": "Saturday Labs",
        "snapshot": snapshot,
        "seed": SEED,
        "tasks": TASKS,
        "source_sha256": source,
        "metrics": {
            k: {"label": label, "lower": k != "accuracy"}
            for k, label in METRICS.items()
        },
        "runtime": {
            name: version(name)
            for name in ["catboost", "numpy", "polars", "scikit-learn", "scipy"]
        },
        "exclusions": exclusions,
        "runs": [],
        "notes": [
            "Reconstructed FBS games. Historical analysis only.",
            f"Decisions 90 minutes before kickoff. Prior results assumed available {delay_hours} hours after kickoff.",
            "Drive outcomes are conditional on the observed start state. Regulation only for drives and totals.",
            "Passer targets use the first-half attempts leader, including an unseen candidate.",
            "Training uses earlier eligible seasons. Recent uses the last three. 2020 is a separate stress test.",
            "Gain is baseline loss minus model loss. Intervals use 2,000 paired weekly block resamples.",
            "Each game has equal weight within season. Each non-stress season has equal weight in the summary.",
            "Data: SportsDataverse (sportsdataverse.org), CC BY 4.0. https://github.com/sportsdataverse/sportsdataverse-data",
        ],
    }


def run(base: Path, output: Path, delay_hours: int = 12):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    source = _source()
    tables = research.verified_tables(base)
    inputs, membership, excluded = cohorts.build(
        tables, base / "data", delay_hours=delay_hours
    )
    catalog = _catalog(tables.parent.name, source, excluded, delay_hours)
    models = {}
    with TemporaryDirectory(dir=base) as scratch:
        local = Path(scratch)
        (local / "spec.json").write_text(
            canonical_json(
                {"variants": variants(), "stack": MEMBERS, "header": catalog}
            ),
            encoding="utf8",
        )
        catalog["input_sha256"] = {}
        for task, frame in inputs.items():
            path = local / f"{task}.parquet"
            frame.write_parquet(path)
            catalog["input_sha256"][task] = zoo.checksum(path.read_bytes())
        for year in sorted((*research.EVALUATION, research.STRESS)):
            cutoff = (
                inputs["margin"].filter(pl.col("season") == year)["decision_at"].min()
            )
            for pool in ("full", "recent"):
                for task in TASKS:
                    start = perf_counter()
                    train, test = cohorts.split(
                        inputs[task], membership, year, pool, cutoff
                    )
                    records, states = evaluate(
                        task, year, pool, train, test, cutoff, local / "predictions"
                    )
                    catalog["runs"].extend(records)
                    models.update(states)
                    print(
                        year,
                        pool,
                        task,
                        test.height,
                        round(perf_counter() - start, 2),
                        flush=True,
                    )
        catalog["summary"] = summarize(catalog["runs"])
        if source != _source():
            raise ValueError("training code changed during run")
        zoo.publish(local / "zoo", catalog, models)
        # Every exported model must independently reproduce its stored forecasts.
        replay(local)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            output.rmdir()
        local.rename(output)


def verify_inputs(output, catalog):
    for task in TASKS:
        if (
            zoo.checksum((output / f"{task}.parquet").read_bytes())
            != catalog["input_sha256"][task]
        ):
            raise ValueError(f"training frame changed: {task}")


def replay(output):
    directory = output / "zoo"
    data = zoo.verify(directory)
    verify_inputs(output, data)
    for task in data["tasks"]:
        frame = pl.read_parquet(output / f"{task}.parquet")
        for run in data["runs"]:
            if run["task"] != task:
                continue
            season = run["season"]
            state = zoo.load(directory, run["id"])
            test = frame.filter(pl.col("season") == season)
            pred = portable.predict(state, test)
            result = pl.read_parquet(
                output
                / "predictions"
                / task
                / str(season)
                / run["pool"]
                / (run["model"] + ".parquet")
            )
            if task == "drive":
                expected = result.select(
                    [f"probability_{i}" for i in range(len(possessions.DRIVE_CLASSES))]
                ).to_numpy()
            else:
                expected = result["prediction"].to_numpy()
            np.testing.assert_allclose(pred, expected, rtol=1e-10, atol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "replay", "verify"])
    parser.add_argument("--base", type=Path, default=Path(".local"))
    parser.add_argument("--output", type=Path, default=Path(".local/batch1"))
    parser.add_argument("--delay-hours", type=int, default=12)
    args = parser.parse_args()
    if args.action == "run":
        run(args.base, args.output, args.delay_hours)
    elif args.action == "replay":
        replay(args.output)
    else:
        print(len(zoo.verify(args.output / "zoo")["runs"]), "verified model runs")


if __name__ == "__main__":
    main()
