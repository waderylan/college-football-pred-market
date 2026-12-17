"""CPU CatBoost regression with native model export."""

from __future__ import annotations

from base64 import b64encode
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from satlab.core.contracts import ContractError
from satlab.core.model import MODEL_VERSION, FeatureMatrix, Preprocessing, model_number

if TYPE_CHECKING:
    from catboost import CatBoostRegressor


@dataclass(frozen=True)
class FittedCatBoost:
    columns: tuple[str, ...]
    seed: int
    preprocessing: Preprocessing
    model: CatBoostRegressor

    def predict(self, X: FeatureMatrix) -> list[float]:
        from catboost import CatBoostError

        if X.columns != self.columns:
            raise ContractError("feature_order_mismatch", "catboost")
        if not X.rows:
            return []
        try:
            raw = self.model.predict(self.preprocessing.transform(X), thread_count=1)
        except CatBoostError as exc:
            raise ContractError("invalid_prediction", "catboost") from exc
        return [model_number(value, "prediction") for value in raw]

    def to_dict(self) -> dict:
        from catboost import CatBoostError

        try:
            with TemporaryDirectory(prefix="satlab-model-") as directory:
                path = Path(directory) / "model.cbm"
                self.model.save_model(str(path), format="cbm")
                encoded = b64encode(path.read_bytes()).decode("ascii")
        except (OSError, CatBoostError) as exc:
            raise ContractError("model_export_failed", "catboost", 4) from exc
        return {
            "version": MODEL_VERSION,
            "estimator": "catboost",
            "columns": self.columns,
            "seed": self.seed,
            "kind": "regression",
            "parameters": {"iterations": 50, "depth": 4, "learning_rate": 0.05},
            "fit_status": "fitted",
            "fallback": None,
            "preprocessing": asdict(self.preprocessing),
            "native_format": "cbm",
            "native_base64": encoded,
        }


def fit_catboost(
    X: FeatureMatrix, y: list[float], *, seed: int, preprocessing: Preprocessing
) -> FittedCatBoost:
    from catboost import CatBoostError, CatBoostRegressor

    model = CatBoostRegressor(
        iterations=50,
        depth=4,
        learning_rate=0.05,
        loss_function="RMSE",
        task_type="CPU",
        thread_count=1,
        random_seed=seed,
        allow_writing_files=False,
        allow_const_label=True,
        verbose=False,
    )
    try:
        model.fit(preprocessing.transform(X), y)
    except CatBoostError as exc:
        raise ContractError("invalid_model_fit", "catboost") from exc
    return FittedCatBoost(X.columns, seed, preprocessing, model)
