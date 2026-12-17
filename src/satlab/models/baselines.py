from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean

from satlab.core.contracts import finite


@dataclass(frozen=True)
class MeanRegressor:
    mean: float

    @classmethod
    def fit(cls, targets: Sequence[float]):
        return cls(finite(mean(targets), "mean"))

    def predict(self, ids: Sequence[str]) -> dict[str, float]:
        return dict.fromkeys(ids, self.mean)
