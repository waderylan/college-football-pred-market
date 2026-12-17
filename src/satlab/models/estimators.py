from collections.abc import Iterable
from numbers import Real
from statistics import median

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from satlab.core.contracts import ContractError
from satlab.core.model import FeatureMatrix, FittedModel, Preprocessing, model_number
from satlab.models.baselines import MeanRegressor
from satlab.models.catboost import FittedCatBoost, fit_catboost


def fit_preprocessing(X: FeatureMatrix) -> Preprocessing:
    values = X.numeric()
    missing = np.isnan(values)
    medians = tuple(
        float(median(column[~mask])) if not mask.all() else 0.0
        for column, mask in zip(values.T, missing.T, strict=True)
    )
    with np.errstate(over="ignore", invalid="ignore"):
        scaler = StandardScaler().fit(np.where(missing, medians, values))
    means, scales = scaler.mean_, scaler.scale_
    if not np.isfinite(means).all() or not np.isfinite(scales).all():
        raise ContractError("invalid_transformed_features", "X")
    indicators = tuple(
        column
        for column, has_missing in zip(X.columns, missing.any(axis=0), strict=True)
        if has_missing
    )
    return Preprocessing(
        medians, tuple(means.tolist()), tuple(scales.tolist()), indicators
    )


def _positive(value: float, key: str) -> float:
    number = model_number(value, key)
    if number <= 0:
        raise ContractError("invalid_model_parameter", key)
    return number


def fit_model(
    estimator: str,
    X: FeatureMatrix,
    y: Iterable[Real],
    *,
    seed: int = 42,
    alpha: float = 1.0,
    C: float = 1.0,
) -> FittedModel | FittedCatBoost:
    """Fit the named estimator using only the supplied training rows."""
    if estimator not in ("mean", "ridge", "prevalence", "logistic", "catboost"):
        raise ContractError("unknown_estimator", estimator)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ContractError("invalid_model_seed", "seed")
    targets = [model_number(value, "target") for value in y]
    if len(targets) != len(X.rows):
        raise ContractError("target_length_mismatch", estimator)
    if not targets:
        raise ContractError("empty_training", estimator, 3)

    binary = estimator in ("prevalence", "logistic")
    if binary and any(target not in (0.0, 1.0) for target in targets):
        raise ContractError("invalid_binary_target", estimator)
    kind = "binary" if binary else "regression"
    if estimator == "mean":
        return FittedModel(
            estimator, X.columns, seed, kind, constant=MeanRegressor.fit(targets).mean
        )

    parameters = ()
    if estimator == "logistic":
        C = _positive(C, "C")
        parameters = (("C", C),)
    if estimator == "prevalence" or (binary and len(set(targets)) == 1):
        fallback = "one_class" if estimator == "logistic" else None
        return FittedModel(
            estimator,
            X.columns,
            seed,
            kind,
            parameters=parameters,
            fit_status="fallback" if fallback else "fitted",
            fallback=fallback,
            constant=(sum(targets) + 1) / (len(targets) + 2),
        )

    if not X.columns:
        raise ContractError("empty_feature_columns", estimator)
    if estimator == "catboost":
        with threadpool_limits(limits=1):
            return fit_catboost(
                X, targets, seed=seed, preprocessing=fit_preprocessing(X)
            )
    if binary:
        model = LogisticRegression(
            alpha=model_number(1 / C, "C"),
            solver="lbfgs",
            max_iter=2000,
            random_state=seed,
        )
    else:
        alpha = _positive(alpha, "alpha")
        parameters = (("alpha", alpha),)
        model = Ridge(alpha=alpha, solver="svd", random_state=seed)

    with threadpool_limits(limits=1):
        preprocessing = fit_preprocessing(X)
        try:
            model.fit(preprocessing.transform(X), targets)
        except (ValueError, FloatingPointError) as exc:
            raise ContractError("invalid_model_fit", estimator) from exc
    if binary and model.classes_.tolist() != [0.0, 1.0]:
        raise ContractError("invalid_model_classes", estimator)
    coefficients = tuple(
        model_number(value, "coefficient") for value in np.ravel(model.coef_)
    )
    intercept = model_number(np.asarray(model.intercept_).item(), "intercept")
    return FittedModel(
        estimator,
        X.columns,
        seed,
        kind,
        parameters=parameters,
        intercept=intercept,
        coefficients=coefficients,
        preprocessing=preprocessing,
    )
