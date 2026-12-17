from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from numbers import Real

import numpy as np

from satlab.core.contracts import ContractError, finite, unique_key

MODEL_VERSION = 1


def model_number(value: Real, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ContractError("invalid_number", key)
    return finite(value, key)


@dataclass(frozen=True, init=False)
class FeatureMatrix:
    """The exact feature names and order associated with numeric rows."""

    columns: tuple[str, ...]
    rows: tuple[tuple[float | None, ...], ...]

    def __init__(
        self,
        columns: Sequence[str],
        rows: Iterable[Sequence[Real | None]],
    ):
        if isinstance(columns, str):
            raise ContractError("invalid_feature_column", columns)
        names = tuple(columns)
        seen = set()
        for column in names:
            if not isinstance(column, str):
                raise ContractError("invalid_feature_column", str(column))
            unique_key(column, seen, "columns")
        prepared = []
        for index, row in enumerate(rows):
            if len(row) != len(names):
                raise ContractError("feature_width_mismatch", str(index))
            prepared.append(
                tuple(
                    None if value is None else model_number(value, column)
                    for column, value in zip(names, row, strict=True)
                )
            )
        object.__setattr__(self, "columns", names)
        object.__setattr__(self, "rows", tuple(prepared))

    def numeric(self) -> np.ndarray:
        return np.asarray(self.rows, dtype=np.float64).reshape(
            len(self.rows), len(self.columns)
        )


@dataclass(frozen=True)
class Preprocessing:
    medians: tuple[float, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    indicator_columns: tuple[str, ...]

    def transform(self, X: FeatureMatrix) -> np.ndarray:
        values = X.numeric()
        missing = np.isnan(values)
        with np.errstate(over="ignore", invalid="ignore"):
            numeric = (
                np.where(missing, self.medians, values) - self.means
            ) / self.scales
        if not np.isfinite(numeric).all():
            raise ContractError("invalid_transformed_features", "X")
        indicators = [X.columns.index(column) for column in self.indicator_columns]
        return np.column_stack((numeric, missing[:, indicators]))


@dataclass(frozen=True)
class FittedModel:
    estimator: str
    columns: tuple[str, ...]
    seed: int
    kind: str
    parameters: tuple[tuple[str, float], ...] = ()
    fit_status: str = "fitted"
    fallback: str | None = None
    constant: float | None = None
    intercept: float | None = None
    coefficients: tuple[float, ...] = ()
    preprocessing: Preprocessing | None = None

    def predict(self, X: FeatureMatrix) -> list[float]:
        if X.columns != self.columns:
            raise ContractError("feature_order_mismatch", self.estimator)
        if self.constant is not None:
            return [self.constant] * len(X.rows)
        if self.preprocessing is None or self.intercept is None:
            raise ContractError("invalid_model_state", self.estimator)
        values = self.preprocessing.transform(X)
        with np.errstate(over="ignore", invalid="ignore"):
            linear = self.intercept + (values * self.coefficients).sum(axis=1)
        if not np.isfinite(linear).all():
            raise ContractError("invalid_prediction", self.estimator)
        if self.kind == "binary":
            # This form of the sigmoid avoids exponential overflow for either sign.
            exp_negative = np.exp(-np.abs(linear))
            linear = np.where(
                linear >= 0,
                1 / (1 + exp_negative),
                exp_negative / (1 + exp_negative),
            )
        return linear.tolist()

    def to_dict(self) -> dict:
        state = asdict(self)
        state["version"] = MODEL_VERSION
        state["parameters"] = dict(self.parameters)
        return state
