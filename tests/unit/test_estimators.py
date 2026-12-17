import json
import math

import pytest

from satlab.core.contracts import ContractError
from satlab.core.model import FeatureMatrix
from satlab.models.estimators import fit_model


def test_all_null_training_column_and_prediction_schema():
    columns = ("signal", "unseen")
    training = FeatureMatrix(columns, [(0, None), (2, None), (4, None)])
    fitted = fit_model("ridge", training, [0, 2, 4], alpha=1)
    state = json.loads(json.dumps(fitted.to_dict(), allow_nan=False))
    stats = state["preprocessing"]
    assert stats["medians"] == stats["means"] == [2, 0]
    assert stats["scales"] == pytest.approx([math.sqrt(8 / 3), 1])
    assert stats["indicator_columns"] == ["unseen"]

    query = FeatureMatrix(columns, [(6, None), (6, 10**6)])
    assert fitted.predict(query) == pytest.approx([5, 5])
    with pytest.raises(ContractError) as order:
        fitted.predict(FeatureMatrix(columns[::-1], [(None, 6)]))
    assert order.value.code == "feature_order_mismatch"


def test_logistic_class_one_probability_and_one_class_fallback():
    training = FeatureMatrix(("signal",), [(-2,), (-1,), (1,), (2,)])
    targets = [0, 0, 1, 1]
    query = FeatureMatrix(training.columns, [(-2,), (2,)])
    fitted = fit_model("logistic", training, targets)
    low, high = fitted.predict(query)
    assert 0 < low < 0.5 < high < 1
    assert low + high == pytest.approx(1)
    assert fitted.to_dict()["fit_status"] == "fitted"
    stronger = fit_model("logistic", training, targets, C=0.1).predict(query)[1]
    weaker = fit_model("logistic", training, targets, C=10).predict(query)[1]
    assert 0.5 < stronger < high < weaker < 1

    for observed, probability in [(0, 1 / 6), (1, 5 / 6)]:
        fallback = fit_model("logistic", training, [observed] * 4)
        assert fallback.predict(training) == [probability] * 4
        assert fallback.to_dict()["fit_status"] == "fallback"
        assert fallback.to_dict()["fallback"] == "one_class"
        assert fallback.to_dict()["preprocessing"] is None
