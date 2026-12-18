"""In-game win probability that starts from the archived spread.

Rows, seasons and controls are Batch 2's: the same pre-play states, the same
held-out seasons, and Batch 2's saved predictions restricted to games with a line.
"""

from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from satlab.core import zoo_stats
from satlab.domains.cfb import in_game, research
from satlab.domains.cfb.batch2_features import EVALUATION, KEY, PLAY_KEY
from satlab.models import portable

SEED = 42
LINE_FEATURES = ["line_remaining", "line_time"]
LOGISTIC_COLUMNS = [*in_game.FEATURES, *LINE_FEATURES]
TREE_COLUMNS = [
    *LOGISTIC_COLUMNS,
    "bayes_home_points",
    "bayes_away_points",
    "observed_plays_home",
    "observed_plays_away",
    "observed_yards_home",
    "observed_yards_away",
    "observed_drives_home",
    "observed_drives_away",
]
# Batch 2 runs scored again on the games that have a line.
CONTROLS = ("prior_logistic", "state_mlp", "calibrated_ensemble")


def rows(home: Path, lines: pl.DataFrame) -> pl.DataFrame:
    """Batch 2 pre-play states for games with an archived closing line."""
    line = pl.col("line_close")
    return (
        pl.scan_parquet(home / "batch2/presnap.parquet")
        .join(
            lines.lazy().select(*KEY, "line_close").filter(line.is_not_null()),
            on=KEY,
            how="inner",
        )
        .with_columns(
            # Expected remaining margin shrinks with the clock, like the Elo term.
            line_remaining=line / 10 * pl.col("time").sqrt(),
            line_time=line * pl.col("time") / 14,
        )
        .sort(PLAY_KEY)
        .collect()
    )


def _weights(frame):
    return frame.select(1.0 / pl.len().over(KEY)).to_series().to_numpy()


def fit_logistic(train, columns):
    x = train.select(columns).to_numpy().astype(float)
    scaler = StandardScaler().fit(x)
    state = {
        "algorithm": "logistic",
        "columns": columns,
        "classes": 2,
        "medians": np.median(x, axis=0).tolist(),
        "means": scaler.mean_.tolist(),
        "scales": scaler.scale_.tolist(),
        "indicators": [],
    }
    with threadpool_limits(limits=4):
        model = LogisticRegression(alpha=1.0, max_iter=300, tol=1e-6).fit(
            scaler.transform(x),
            train["target"].to_numpy(),
            sample_weight=_weights(train),
        )
    return state | {
        "weights": model.coef_.tolist(),
        "intercept": model.intercept_.tolist(),
        "parameters": {"alpha": 1.0, "weighting": "equal games"},
    }


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def fit_residual(train, base, columns, iterations=150):
    """Shallow trees that only correct the line logistic model.

    Game-level inputs and the target are constant within a game, so deep trees
    memorize training games. The logistic log odds are a fixed starting point.
    """
    from catboost import CatBoostClassifier, Pool

    parameters = {
        "iterations": iterations,
        "depth": 4,
        "learning_rate": 0.05,
        "l2_leaf_reg": 20,
        "random_seed": SEED,
        "loss_function": "Logloss",
    }
    weights = _weights(train)
    model = CatBoostClassifier(
        **parameters, thread_count=8, allow_writing_files=False, verbose=False
    )
    model.fit(
        Pool(
            train.select(columns).to_numpy().astype(float),
            train["target"].to_numpy(),
            weight=weights * train.height / weights.sum(),
            baseline=_logit(portable.predict(base, train)),
        )
    )
    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.cbm"
        model.save_model(str(path))
        return {
            "algorithm": "logistic_plus_trees",
            "base": base,
            "columns": columns,
            "parameters": parameters | {"weighting": "equal games"},
            "cbm": b64encode(path.read_bytes()).decode("ascii"),
        }


def predict(state, frame):
    if state["algorithm"] != "logistic_plus_trees":
        return portable.predict(state, frame)
    from base64 import b64decode

    from catboost import CatBoost
    from scipy.special import expit

    model = CatBoost()
    model.load_model(blob=b64decode(state["cbm"], validate=True))
    correction = model.predict(
        frame.select(state["columns"]).to_numpy().astype(float),
        prediction_type="RawFormulaVal",
        thread_count=4,
    )
    return expit(_logit(portable.predict(state["base"], frame)) + correction)


def _control(home, model, season, held):
    for family in ("sequence", "tabular"):
        path = home / f"batch2/{family}/predictions/batch2_{model}_{season}.parquet"
        if path.exists():
            frame = pl.read_parquet(path, columns=[*PLAY_KEY, "probability"])
            joined = held.select(*PLAY_KEY).join(
                frame, on=PLAY_KEY, how="left", validate="1:1", maintain_order="left"
            )
            if joined["probability"].null_count():
                raise ValueError(f"Batch 2 {model} {season} lacks evaluation rows")
            return joined["probability"].cast(pl.Float64).to_numpy()
    raise FileNotFoundError(f"Batch 2 predictions for {model} {season}")


def _losses(held, probabilities, blocks):
    y = held["target"].to_numpy().astype(float)
    frames = []
    for model, p in probabilities.items():
        p = np.asarray(p, dtype=np.float64)
        safe = np.clip(p, 1e-12, 1 - 1e-12)
        frames.append(
            held.select(pl.col("game_id").cast(pl.String).alias("group_id"), *KEY)
            .join(blocks, on=KEY, validate="m:1", maintain_order="left")
            .select(
                pl.lit(model).alias("model"),
                "group_id",
                "block",
                pl.Series("log_loss", -y * np.log(safe) - (1 - y) * np.log1p(-safe)),
                pl.Series("brier", (p - y) ** 2),
            )
        )
    return pl.concat(frames)


def run(home: Path, lines: pl.DataFrame, tables: Path):
    """Fit per held-out season and score against Batch 2 on identical rows."""
    data = rows(home, lines)
    blocks = pl.read_parquet(tables / "football/games.parquet").select(
        *KEY, pl.col("scheduled_utc").dt.strftime("%G-W%V").alias("block")
    )
    runs, states, predictions = [], {}, {}
    for season in EVALUATION:
        train = data.filter(
            pl.col("season").is_in([s for s in research.TRAIN if s < season])
        )
        held = data.filter(pl.col("season") == season)
        base = fit_logistic(train, LOGISTIC_COLUMNS)
        fitted = {
            "line_logistic": base,
            "line_residual_trees": fit_residual(train, base, TREE_COLUMNS),
        }
        probabilities = {name: predict(state, held) for name, state in fitted.items()}
        probabilities |= {
            model: _control(home, model, season, held) for model in CONTROLS
        }
        losses = _losses(held, probabilities, blocks)
        reports = {
            baseline: zoo_stats.loss_report(
                losses, primary="log_loss", baseline=baseline, seed=season
            )
            for baseline in ("prior_logistic", "calibrated_ensemble")
        }
        for model in probabilities:
            run_id = f"batch3_in_game_{model}_{season}"
            runs.append(
                {
                    "id": run_id,
                    "task": "in_game_line",
                    "model": model,
                    "season": season,
                    "stress": season == research.STRESS,
                    "train_seasons": sorted(train["season"].unique().to_list()),
                    "eval_games": held["game_id"].n_unique(),
                    "eval_rows": held.height,
                    "metrics": reports["prior_logistic"][model]["metrics"],
                    "gain_vs_prior_logistic": reports["prior_logistic"][model]["gain"],
                    "ci_vs_prior_logistic": reports["prior_logistic"][model]["ci"],
                    "gain_vs_calibrated_ensemble": reports["calibrated_ensemble"][
                        model
                    ]["gain"],
                    "ci_vs_calibrated_ensemble": reports["calibrated_ensemble"][model][
                        "ci"
                    ],
                    "control": model in CONTROLS,
                }
            )
            if model in fitted:
                states[run_id] = fitted[model]
        predictions[season] = held.select(*PLAY_KEY, "target").with_columns(
            **{name: pl.Series(p) for name, p in probabilities.items()}
        )
        print(
            season,
            {
                m: round(reports["prior_logistic"][m]["metrics"]["log_loss"], 4)
                for m in probabilities
            },
            flush=True,
        )
    return runs, states, predictions
