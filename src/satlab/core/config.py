"""Strict parsing and normalization for versioned experiment YAML."""

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from satlab.core.contracts import ContractError
from satlab.core.store import key_string, timestamp


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ContractError("invalid_yaml_key", "config")
            if key in result:
                raise ContractError("duplicate_yaml_key", key)
            result[key] = self.construct_object(value_node, deep=deep)
        return result


class ModelConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    id: str
    estimator: str
    columns: list[str] | None = None
    alpha: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    C: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @field_validator("id", "estimator")
    @classmethod
    def _key(cls, value: str) -> str:
        return key_string(value, "model")


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    version: int
    experiment: str
    variant: str
    domain: str
    task: str
    minutes_before: int
    features: list[str]
    models: list[ModelConfig] = Field(min_length=1)
    metric: str
    baseline: str
    windows: list[list[str]] = Field(min_length=1)
    score_as_of: str
    diagnostics: list[str] = Field(default_factory=list)
    seed: int = Field(default=42, ge=0, lt=2**32)

    @field_validator("version")
    @classmethod
    def _version(cls, value: int) -> int:
        if value != 1:
            raise ContractError("unsupported_config_version", "version")
        return value

    @field_validator("experiment", "variant")
    @classmethod
    def _experiment_key(cls, value: str) -> str:
        return key_string(value, "experiment")

    @field_validator("windows")
    @classmethod
    def _ordered_windows(cls, windows: list[list[str]]) -> list[list[str]]:
        result, previous_end = [], None
        for index, interval in enumerate(windows, 1):
            fold_id = f"fold-{index:02}"
            if len(interval) != 2:
                raise ContractError("invalid_window", fold_id)
            start, end = (timestamp(value, fold_id) for value in interval)
            if start >= end:
                raise ContractError("invalid_window", fold_id)
            if previous_end is not None and start < previous_end:
                raise ContractError("overlapping_windows", fold_id)
            result.append(
                [
                    start.isoformat(timespec="microseconds"),
                    end.isoformat(timespec="microseconds"),
                ]
            )
            previous_end = end
        return result

    @field_validator("score_as_of")
    @classmethod
    def _scoring_time(cls, value: str) -> str:
        return timestamp(value, "score_as_of").isoformat(timespec="microseconds")

    def fold_windows(self) -> list[dict]:
        return [
            {"fold_id": f"fold-{index:02}", "start": start, "end": end}
            for index, (start, end) in enumerate(self.windows, 1)
        ]


class StudyConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    version: int
    base: str
    challenger: str
    remove_groups: list[str] = Field(min_length=1)
    grid: dict[str, list[Annotated[float, Field(gt=0, allow_inf_nan=False)]]]
    max_trials: int = Field(gt=0)
    placebo_seed: int = Field(default=42, ge=0, lt=2**32)

    @field_validator("version")
    @classmethod
    def _version(cls, value: int) -> int:
        if value != 1:
            raise ContractError("unsupported_config_version", "version")
        return value

    @field_validator("base")
    @classmethod
    def _base_path(cls, value: str) -> str:
        return key_string(value, "base")


def load_config(path: Path) -> ExperimentConfig:
    return _load(path, ExperimentConfig)


def load_study_config(path: Path) -> StudyConfig:
    return _load(path, StudyConfig)


def _load[Config: BaseModel](path: Path, schema: type[Config]) -> Config:
    try:
        with path.open(encoding="utf-8-sig") as stream:
            raw = yaml.load(stream, Loader=_UniqueLoader)
    except OSError as exc:
        raise ContractError("read_failed", "config", 4) from exc
    except (UnicodeError, yaml.YAMLError, RecursionError) as exc:
        raise ContractError("invalid_yaml", "config") from exc

    try:
        return schema.model_validate(raw)
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_input=False)
        first = errors[0]
        location = first["loc"]
        key = ".".join(map(str, location)) or "config"
        cause = first.get("ctx", {}).get("error")
        if isinstance(cause, ContractError):
            raise cause from exc
        if first["type"] == "extra_forbidden":
            code = "unknown_config_key"
        elif location and location[-1] in ("alpha", "C"):
            code = "invalid_parameter"
        else:
            code = "invalid_config"
        raise ContractError(code, key) from exc
