from collections.abc import Sequence
from statistics import mean

from .contracts import finite


def mae(actual: Sequence[float], predicted: Sequence[float]) -> float:
    if not actual or len(actual) != len(predicted):
        raise ValueError("MAE needs equally sized, non-empty inputs")
    return finite(mean(abs(a - p) for a, p in zip(actual, predicted)), "mae")
