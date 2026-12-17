"""Score frozen football predictions without refitting calibration state."""

import numpy as np
import polars as pl
from scipy.special import ndtr

from satlab.core.zoo_stats import binary_diagnostics

_RATES = [
    f"{side}_{metric}"
    for side in ("home", "away")
    for metric in ("points_per_drive", "allowed_per_drive")
]
_KEYS = ("season", "game_id", "decision_at")
_EPSILON = 1e-15


def _vector(values, size):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError("expected finite prediction or target vector")
    return vector


def _probability(values):
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("expected finite probabilities in [0, 1]")


def _mass(sums):
    if not np.allclose(sums, 1.0, rtol=0, atol=1e-8):
        raise ValueError("probability groups must sum to one")


def _classes(values, size, count):
    labels = _vector(values, size)
    if not np.isin(labels, np.arange(count)).all():
        raise ValueError("target outside allowed classes")
    return labels.astype(int)


def _sigma(state):
    sigma = float(state["sigma"])
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    return sigma


def _binary(report, actual, probability):
    diagnostics = binary_diagnostics(actual, probability)
    report["metrics"]["ece"] = diagnostics["ece"]
    report["calibration"] = diagnostics["calibration"]


def total_center(
    frame: pl.DataFrame, prediction: np.ndarray, rate: float
) -> np.ndarray:
    """Multiply projected regulation possessions by the mean prior scoring rate."""
    pace = _vector(prediction, frame.height)
    rate = float(rate)
    if not np.isfinite(rate) or rate < 0:
        raise ValueError("invalid fallback points per drive")
    rates = frame.select(pl.col(_RATES).cast(pl.Float64).fill_null(rate)).to_numpy()
    if not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("invalid prior points per drive")
    return _vector(pace * rates.mean(axis=1), frame.height)


def _margin(frame, predicted, report, state):
    target = _vector(frame["target"], frame.height)
    estimate = _vector(predicted, frame.height)
    absolute = np.abs(target - estimate)
    probability = ndtr(estimate / _sigma(state))
    won = target > 0
    observed_prob = np.where(won, probability, 1 - probability)
    _binary(report, won, probability)
    interconference = frame["interconference"].fill_null(False).to_numpy()
    if interconference.any():
        report["metrics"]["interconference_mae"] = float(
            absolute[interconference].mean()
        )
    return (
        {
            "mae": absolute,
            "log_loss": -np.log(observed_prob.clip(_EPSILON)),
            "brier": (won - probability) ** 2,
        },
        frame.select(*_KEYS, "target", "interconference").with_columns(
            pl.Series("prediction", estimate), pl.Series("win_probability", probability)
        ),
    )


def _pace(frame, predicted, state):
    target = _vector(frame["target"], frame.height)
    estimate = _vector(predicted, frame.height)
    actual = _vector(frame["regulation_total"], frame.height)
    center = total_center(frame, estimate, state["rate"])
    sigma = _sigma(state)
    z = (actual - center) / sigma
    crps = sigma * (
        z * (2 * ndtr(z) - 1)
        + np.sqrt(2 / np.pi) * np.exp(-(z**2) / 2)
        - 1 / np.sqrt(np.pi)
    )
    return (
        {
            "mae": np.abs(target - estimate),
            "total_crps": crps,
            "total_mae": np.abs(actual - center),
        },
        frame.select(*_KEYS, "target", "regulation_total").with_columns(
            pl.Series("prediction", estimate), pl.Series("total_prediction", center)
        ),
    )


def _drive(frame, predicted):
    target = _classes(frame["target"], frame.height, 8)
    if predicted.shape != (frame.height, 8):
        raise ValueError("drive probabilities require eight columns")
    _probability(predicted)
    _mass(predicted.sum(axis=1))
    actual_prob = predicted[np.arange(frame.height), target]
    keys = [*_KEYS, "drive_id"]
    if "team_id" in frame.columns:
        keys.append("team_id")
    return (
        {
            "log_loss": -np.log(actual_prob.clip(_EPSILON)),
            "brier": ((predicted - np.eye(8)[target]) ** 2).sum(axis=1),
        },
        frame.select(*keys, "target").with_columns(
            pl.Series(f"probability_{index}", predicted[:, index]) for index in range(8)
        ),
    )


def _passer(frame, predicted, report):
    target = _classes(frame["target"], frame.height, 2)
    probability = _vector(predicted, frame.height)
    _probability(probability)
    group_keys = ["game_id", "team_id"]
    keys = [*group_keys, "candidate_id"]
    if frame.select(keys).n_unique() != frame.height or any(
        frame.select(keys).null_count().row(0)
    ):
        raise ValueError("passer candidates require unique identities")
    stored = (
        frame.select(*_KEYS, "team_id", "candidate_id")
        .with_columns(pl.Series("target", target), pl.Series("prediction", probability))
        .sort(keys)
    )
    probability = stored["prediction"].to_numpy()
    target = stored["target"].to_numpy()
    group = stored.select(group_keys).to_numpy()
    starts = np.r_[0, np.flatnonzero((group[1:] != group[:-1]).any(axis=1)) + 1]
    ends = np.r_[starts[1:], stored.height]
    _mass(np.add.reduceat(probability, starts))
    if (np.add.reduceat(target, starts) != 1).any():
        raise ValueError("each passer group must have one positive candidate")
    best = np.array(
        [
            start + probability[start:end].argmax()
            for start, end in zip(starts, ends, strict=True)
        ]
    )
    correct = target[best]
    _binary(report, correct, probability[best])
    observed_prob = np.add.reduceat(target * probability, starts)
    losses = pl.DataFrame(
        {
            "game_id": group[starts, 0],
            "team_id": group[starts, 1],
            "log_loss": -np.log(observed_prob.clip(_EPSILON)),
            "brier": np.add.reduceat((probability - target) ** 2, starts),
            "accuracy": correct.astype(float),
        }
    )
    return losses, stored


def score(
    task: str, frame: pl.DataFrame, prediction: np.ndarray, state: dict
) -> tuple[pl.DataFrame, dict, pl.DataFrame]:
    """Compute per-observation losses, diagnostics and the local prediction table."""
    if (
        frame.is_empty()
        or frame.schema.get("game_id") != pl.Int64
        or frame["game_id"].null_count()
    ):
        raise ValueError("scoring requires nonempty Int64 game identities")
    predicted = np.asarray(prediction, dtype=float)
    report = {"metrics": {}, "calibration": []}
    match task:
        case "margin":
            values, stored = _margin(frame, predicted, report, state)
        case "pace":
            values, stored = _pace(frame, predicted, state)
        case "drive":
            values, stored = _drive(frame, predicted)
        case "passer":
            values, stored = _passer(frame, predicted, report)
        case _:
            raise ValueError(f"unknown score task {task!r}")
    losses = (
        values
        if isinstance(values, pl.DataFrame)
        else pl.DataFrame({"game_id": frame["game_id"], **values})
    )
    if not np.isfinite(
        losses.select(pl.exclude("game_id", "team_id")).to_numpy()
    ).all():
        raise ValueError("scoring produced nonfinite losses")
    return losses, report, stored
