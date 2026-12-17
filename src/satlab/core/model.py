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


def model_columns(value) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(column, str) for column in value
    ):
        raise ContractError("invalid_model_state", "columns", 4)
    return FeatureMatrix(value, ()).columns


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

    @classmethod
    def from_dict(cls, state: dict, columns: tuple[str, ...]) -> "Preprocessing":
        if not isinstance(state, dict) or state.keys() != {
            "medians",
            "means",
            "scales",
            "indicator_columns",
        }:
            raise ContractError("invalid_model_state", "preprocessing", 4)
        medians = _vector(state["medians"], len(columns), "medians")
        means = _vector(state["means"], len(columns), "means")
        scales = _vector(state["scales"], len(columns), "scales")
        indicators = model_columns(state["indicator_columns"])
        if (
            any(scale <= 0 for scale in scales)
            or tuple(column for column in columns if column in indicators) != indicators
        ):
            raise ContractError("invalid_model_state", "preprocessing", 4)
        return cls(medians, means, scales, indicators)


def _vector(value, size: int, key: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ContractError("invalid_model_state", key, 4)
    return tuple(model_number(item, key) for item in value)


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

    @classmethod
    def from_dict(cls, state: dict) -> "FittedModel":
        fields = cls.__dataclass_fields__.keys() | {"version"}
        if not isinstance(state, dict) or state.keys() != fields:
            raise ContractError("invalid_model_state", "schema", 4)
        if type(state["version"]) is not int or state["version"] != MODEL_VERSION:
            raise ContractError("unsupported_model_version", "version", 4)
        estimator = state["estimator"]
        kind, parameter = {
            "mean": ("regression", None),
            "ridge": ("regression", "alpha"),
            "prevalence": ("binary", None),
            "logistic": ("binary", "C"),
        }.get(estimator, (None, None))
        seed, params = state["seed"], state["parameters"]
        if (
            kind is None
            or kind != state["kind"]
            or type(seed) is not int
            or not 0 <= seed < 2**32
            or not isinstance(params, dict)
            or params.keys() != ({parameter} if parameter is not None else set())
        ):
            raise ContractError("invalid_model_state", "metadata", 4)
        parameters = tuple(
            (key, model_number(value, key)) for key, value in params.items()
        )
        if any(value <= 0 for _, value in parameters):
            raise ContractError("invalid_model_state", "parameters", 4)
        columns = model_columns(state["columns"])
        status, fallback = state["fit_status"], state["fallback"]
        constant_only = estimator in ("mean", "prevalence")
        use_fallback = (
            estimator == "logistic" and status == "fallback" and fallback == "one_class"
        )
        if not use_fallback and (status != "fitted" or fallback is not None):
            raise ContractError("invalid_model_state", "fit_status", 4)
        if constant_only or use_fallback:
            value = model_number(state["constant"], "constant")
            if (
                state["intercept"] is not None
                or state["preprocessing"] is not None
                or _vector(state["coefficients"], 0, "coefficients")
                or (kind == "binary" and not 0 <= value <= 1)
            ):
                raise ContractError("invalid_model_state", "constant", 4)
            return cls(
                estimator,
                columns,
                seed,
                kind,
                parameters,
                status,
                fallback,
                constant=value,
            )
        if not columns or state["constant"] is not None:
            raise ContractError("invalid_model_state", "linear", 4)
        prep = Preprocessing.from_dict(state["preprocessing"], columns)
        coefficients = _vector(
            state["coefficients"],
            len(columns) + len(prep.indicator_columns),
            "coefficients",
        )
        return cls(
            estimator,
            columns,
            seed,
            kind,
            parameters,
            intercept=model_number(state["intercept"], "intercept"),
            coefficients=coefficients,
            preprocessing=prep,
        )
