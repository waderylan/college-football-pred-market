"""Vectorized, serializable research estimators for tabular model comparisons."""

from base64 import b64decode, b64encode
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from satlab.core.model import model_columns


def _matrix(frame, columns):
    if not columns:
        return np.empty((frame.height, 0))
    x = frame.select(list(columns)).to_numpy().astype(float)
    if np.isinf(x).any():
        raise ValueError("infinite feature")
    return x


def _transform(x, state):
    missing = np.isnan(x)
    filled = np.where(missing, state["medians"], x)
    return np.column_stack(
        ((filled - state["means"]) / state["scales"], missing[:, state["indicators"]])
    )


def _trees(x, y, classes, seed, parameters):
    from catboost import CatBoostClassifier, CatBoostRegressor

    model_type = CatBoostClassifier if classes else CatBoostRegressor
    params = {
        "iterations": 70,
        "depth": 5,
        "learning_rate": 0.09,
        "random_seed": seed,
        "loss_function": ("MultiClass" if classes > 2 else "Logloss")
        if classes
        else "RMSE",
    }
    if parameters.keys() - {"iterations", "depth", "learning_rate"}:
        raise ValueError("unsupported tree parameter")
    params.update(parameters)
    model = model_type(
        **params, thread_count=4, allow_writing_files=False, verbose=False
    )
    model.fit(x, y)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.cbm"
        model.save_model(str(path))
        return {
            "parameters": params,
            "cbm": b64encode(path.read_bytes()).decode("ascii"),
        }


def fit(
    train: pl.DataFrame,
    algorithm: str,
    columns: list[str],
    *,
    classes: int = 0,
    seed: int = 42,
    parameters: dict | None = None,
) -> dict:
    """Fit on the supplied rows only. Class IDs must be contiguous from zero."""
    parameters = parameters or {}
    model_columns(columns)
    if "target" in columns or not train.height:
        raise ValueError("invalid training data")
    y = train["target"].to_numpy().astype(float)
    if not np.isfinite(y).all() or (
        classes and not np.array_equal(np.unique(y), np.arange(classes))
    ):
        raise ValueError("missing or invalid training targets")
    state = {
        "algorithm": algorithm,
        "columns": columns,
        "classes": classes,
        "parameters": {},
    }
    if algorithm == "mean":
        return state | {"constant": float(y.mean())}
    x = _matrix(train, columns)
    if algorithm == "carry":
        return state
    if algorithm == "empirical":
        if not classes or not np.isfinite(x).all():
            raise ValueError("invalid empirical table")

        def rates(target):
            counts = np.bincount(target.astype(int), minlength=classes) + 1
            return (counts / counts.sum()).tolist()

        return state | {
            "rates": {str(k): rates(y[x[:, 0] == k]) for k in np.unique(x[:, 0])},
            "fallback": rates(y),
            "parameters": {"smoothing": 1},
        }
    if algorithm == "catboost":
        return state | _trees(x, y, classes, seed, parameters)
    medians = [
        float(np.median(c[~np.isnan(c)])) if not np.isnan(c).all() else 0.0 for c in x.T
    ]
    scaler = StandardScaler().fit(np.where(np.isnan(x), medians, x))
    state.update(
        medians=medians,
        means=scaler.mean_.tolist(),
        scales=scaler.scale_.tolist(),
        indicators=np.flatnonzero(np.isnan(x).any(axis=0)).tolist(),
    )
    methods = {
        "ridge": (Ridge, {"alpha": 10.0}),
        "logistic": (
            LogisticRegression,
            {"alpha": 1.0, "max_iter": 500, "solver": "lbfgs"},
        ),
        "poisson": (PoissonRegressor, {"alpha": 0.1, "max_iter": 500}),
    }
    method, params = methods[algorithm]
    if parameters.keys() - {"alpha"}:
        raise ValueError("unsupported linear model parameter")
    params.update(parameters)
    with threadpool_limits(limits=1):
        model = method(**params).fit(_transform(x, state), y)
    state.update(
        weights=model.coef_.tolist(),
        intercept=np.asarray(model.intercept_).tolist(),
        parameters=params,
    )
    return state


def _predict(state, frame):
    algorithm = state["algorithm"]
    if algorithm == "player_embedding":
        from satlab.models import player_embedding

        return player_embedding.predict(state, frame)
    if algorithm == "mean":
        return np.full(frame.height, state["constant"])
    if algorithm == "stack":
        components = np.column_stack([predict(m, frame) for m in state["members"]])
        return components @ np.asarray(state["weights"])
    x = _matrix(frame, state["columns"])
    if algorithm == "carry":
        return x[:, 0]
    if algorithm == "empirical":
        return np.asarray(
            [state["rates"].get(str(k), state["fallback"]) for k in x[:, 0]]
        )
    if algorithm == "catboost":
        from catboost import CatBoost

        model = CatBoost()
        model.load_model(blob=b64decode(state["cbm"], validate=True))
        output = model.predict(
            x,
            prediction_type="Probability" if state["classes"] else "RawFormulaVal",
            thread_count=4,
        )
        return output[:, 1] if state["classes"] == 2 else output
    linear = _transform(x, state) @ np.asarray(state["weights"]).T + state["intercept"]
    if algorithm == "ridge":
        return linear
    if algorithm == "poisson":
        return np.exp(linear)
    if algorithm == "logistic":
        return expit(linear[:, 0]) if state["classes"] == 2 else softmax(linear, axis=1)
    raise ValueError("unsupported estimator")


def predict(state: dict, frame: pl.DataFrame) -> np.ndarray:
    """For grouped choice tasks supply all candidates of each group together."""
    values = _predict(state, frame)
    if not np.isfinite(values).all():
        raise ValueError("invalid model output")
    if state.get("group_by"):
        keys = state["group_by"]
        if any(frame.select(keys).null_count().row(0)):
            raise ValueError("missing group key")
        weights = np.maximum(values, 1e-12)
        total = (
            frame.select(keys)
            .with_columns(pl.Series("_p", weights))
            .select(pl.col("_p").sum().over(keys))
            .to_series()
            .to_numpy()
        )
        return weights / total
    return values
