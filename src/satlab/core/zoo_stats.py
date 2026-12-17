"""Paired game-weighted summaries for comparable model observations."""

import numpy as np
import polars as pl

_KEYS = ("model", "group_id", "block")
_REPLICATES = 2_000


def loss_report(
    frame: pl.DataFrame, *, primary: str, baseline: str, seed: int = 42
) -> dict[str, dict]:
    """Average observation losses within game, then bootstrap shared weekly blocks.

    Each bootstrap replicate samples the same number of blocks as the source.
    A selected block contributes all its games, preserving equal game weight.
    Inputs represent one evaluation cohort. Pool seasons from separate calls.
    """
    schema = frame.schema
    if any(schema.get(key) != pl.String for key in _KEYS):
        raise ValueError("model, group_id, and block must be string columns")
    losses = [column for column in schema if column not in _KEYS]
    if primary not in losses or any(
        not schema[column].is_numeric() for column in losses
    ):
        raise ValueError("loss columns must be numeric and include the primary loss")
    if (
        frame.is_empty()
        or frame.select(pl.any_horizontal(pl.all().is_null()).any()).item()
    ):
        raise ValueError("loss report requires complete observations")
    frame = frame.cast({column: pl.Float64 for column in losses})
    if frame.select(pl.any_horizontal(~pl.col(losses).is_finite()).any()).item():
        raise ValueError("loss columns must contain finite observations")

    count = "_observations"
    while count in schema:
        count = "_" + count
    grouped = (
        frame.sort([*_KEYS, *losses])
        .group_by(_KEYS, maintain_order=True)
        .agg(pl.len().alias(count), pl.col(losses).mean())
    )
    partitions = {
        part["model"][0]: part.drop("model")
        for part in grouped.partition_by("model", maintain_order=True)
    }
    if baseline not in partitions:
        raise ValueError("baseline model is absent")
    control = partitions[baseline]
    if control["group_id"].n_unique() != control.height:
        raise ValueError("each game must belong to one block")
    match_fields = ["group_id", "block", count]
    if any(
        not table.select(match_fields).equals(control.select(match_fields))
        for table in partitions.values()
    ):
        raise ValueError("model observations must match game, block, and count")

    _, block_codes, block_sizes = np.unique(
        control["block"].to_numpy(), return_inverse=True, return_counts=True
    )
    block_count = len(block_sizes)
    generator = np.random.default_rng(seed)
    indices = generator.integers(block_count, size=(_REPLICATES, block_count))
    denominators = block_sizes[indices].sum(axis=1)
    baseline_loss = control[primary].to_numpy()
    report = {}
    for model, table in partitions.items():
        improvement = baseline_loss - table[primary].to_numpy()
        block_gain = np.bincount(
            block_codes, weights=improvement, minlength=block_count
        )
        draws = block_gain[indices].sum(axis=1) / denominators
        report[model] = {
            "metrics": table.select(pl.col(losses).mean()).row(0, named=True),
            "gain": float(improvement.mean()),
            "ci": np.quantile(draws, [0.025, 0.975]).tolist(),
            "draws": draws,
        }
    return report


def binary_diagnostics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Return ten equal-width calibration bins and weighted absolute calibration error."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("binary diagnostics require matched nonempty vectors")
    if not np.isin(actual, [0, 1]).all():
        raise ValueError("binary outcomes must be zero or one")
    if not np.isfinite(predicted).all() or ((predicted < 0) | (predicted > 1)).any():
        raise ValueError("binary probabilities must be finite and in [0, 1]")
    bins = np.searchsorted(np.arange(1, 10) / 10, predicted, side="right")
    calibration = []
    error = 0.0
    for index in np.unique(bins):
        inside = bins == index
        expected = float(predicted[inside].mean())
        observed = float(actual[inside].mean())
        count = int(inside.sum())
        calibration.append({"predicted": expected, "observed": observed, "n": count})
        error += count * abs(expected - observed)
    return {"calibration": calibration, "ece": error / actual.size}
