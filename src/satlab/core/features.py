"""Point-in-time feature evaluation using declared, projected replay inputs."""

import hashlib
import inspect
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
from pathlib import Path
from types import MappingProxyType

from satlab.core import feature_cache, replay, store
from satlab.core.contracts import ContractError, unique_key
from satlab.core.feature_cache import read_partition, write_partition
from satlab.core.store import Snapshot, canonical_json, key_string, timestamp

FEATURE_SCHEMA_VERSION = 1
ROW_KEYS = {"row_id": str, "decision_at": datetime}
INPUT_DTYPES = {bool, str, int, float, datetime}
OUTPUT_DTYPES = {int, float}


@dataclass(frozen=True)
class FactInput:
    source: str
    fields: Mapping[str, type]
    exclude_key_field: str | None = None
    event_before_decision: bool = False
    nullable_fields: frozenset[str] = frozenset()


@dataclass(frozen=True)
class FeatureInputs:
    decision_fields: Mapping[str, type] = field(default_factory=dict)
    facts: Mapping[str, FactInput] = field(default_factory=dict)
    upstream: tuple[str, ...] = ()


@dataclass(frozen=True)
class VisibleFact:
    key: str
    revision: int
    event_at: datetime
    known_at: datetime
    fact_id: str
    provenance: str
    payload: Mapping


@dataclass(frozen=True)
class MissingValue:
    reason: str


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    version: str
    inputs: FeatureInputs
    outputs: Mapping[str, type]
    compute: Callable[[dict, Mapping[str, tuple[VisibleFact, ...]], dict], dict]


def _graph(
    names: Iterable[str], registry: Mapping[str, FeatureSpec]
) -> list[FeatureSpec]:
    resolved = {}
    visiting = set()

    def visit(name: str) -> None:
        if name in resolved:
            return
        if name in visiting:
            raise ContractError("feature_cycle", name)
        spec = registry.get(name)
        if not isinstance(spec, FeatureSpec) or spec.name != name:
            raise ContractError("unknown_feature", name)
        visiting.add(name)
        for dependency in sorted(spec.inputs.upstream):
            visit(dependency)
        visiting.remove(name)
        resolved[name] = spec

    for name in sorted({key_string(name, "feature") for name in names}):
        visit(name)
    return list(resolved.values())


def _schema(fields: Mapping[str, type], allowed: set[type], key: str) -> dict[str, str]:
    result = {}
    for name, dtype in fields.items():
        key_string(name, key)
        if not isinstance(dtype, type) or dtype not in allowed:
            raise ContractError("invalid_feature_dtype", f"{key}.{name}")
        result[name] = dtype.__name__
    return result


def _definition(spec: FeatureSpec) -> dict:
    inputs = spec.inputs
    key_string(spec.version, f"{spec.name}.version")
    groups = {}
    for label, view in inputs.facts.items():
        key_string(label, f"{spec.name}.input_group")
        if "." in label or "." in spec.name:
            raise ContractError("invalid_feature_group", f"{spec.name}.{label}")
        if view.nullable_fields - view.fields.keys():
            raise ContractError("invalid_nullable_field", f"{spec.name}.{label}")
        if (
            view.exclude_key_field
            and {**ROW_KEYS, **inputs.decision_fields}.get(view.exclude_key_field)
            is not str
        ):
            raise ContractError("invalid_exclusion_field", view.exclude_key_field)
        groups[label] = {
            "source": key_string(view.source, f"{spec.name}.{label}.source"),
            "fields": _schema(view.fields, INPUT_DTYPES, label),
            "exclude_key_field": view.exclude_key_field,
            "event_before_decision": view.event_before_decision,
            "nullable_fields": sorted(view.nullable_fields),
        }
    return {
        "name": spec.name,
        "version": spec.version,
        "decision_fields": _schema(inputs.decision_fields, INPUT_DTYPES, spec.name),
        "facts": groups,
        "upstream": sorted(inputs.upstream),
        "outputs": _schema(spec.outputs, OUTPUT_DTYPES, spec.name),
    }


def _typed(value, dtype: type, key: str, *, nullable: bool = False):
    if value is None and nullable:
        return None
    if dtype is datetime:
        return timestamp(value, key)
    if type(value) is not dtype or (dtype is float and not isfinite(value)):
        raise ContractError("invalid_feature_value", key)
    if dtype is str:
        key_string(value, key)
    return value


def _decisions(decisions: Iterable[dict], specs: list[FeatureSpec]) -> list[dict]:
    fields = ROW_KEYS.copy()
    for spec in specs:
        for name, dtype in spec.inputs.decision_fields.items():
            if fields.setdefault(name, dtype) is not dtype:
                raise ContractError("decision_field_conflict", name)
    seen = set()
    rows = []
    for decision in decisions:
        if not isinstance(decision, dict):
            raise ContractError("invalid_request", "row_id")
        row_id = unique_key(
            key_string(decision.get("row_id"), "row_id"), seen, "row_id"
        )
        rows.append(
            {
                name: _typed(decision.get(name), dtype, f"{row_id}.{name}")
                for name, dtype in fields.items()
            }
        )
    return sorted(rows, key=lambda row: row["row_id"])


def _output_types(specs: list[FeatureSpec]) -> dict[str, type]:
    outputs = {}
    for spec in specs:
        for output, dtype in spec.outputs.items():
            if output in outputs or output in ROW_KEYS:
                raise ContractError("feature_output_collision", output)
            outputs[output] = dtype
    return outputs


def _digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _implementation(specs: list[FeatureSpec], extra: str | None) -> dict:
    modules = {
        Path(__file__),
        Path(replay.__file__),
        Path(store.__file__),
        Path(feature_cache.__file__),
    }
    callbacks = []
    for spec in specs:
        callback = spec.compute
        try:
            source = inspect.getsourcefile(callback)
        except TypeError:
            source = None
        if source and Path(source).is_file():
            source_hash = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        elif extra is None:
            raise ContractError("missing_implementation_hash", spec.name)
        else:
            source_hash = extra
        callbacks.append(
            [
                spec.name,
                source_hash,
                getattr(callback, "__qualname__", type(callback).__qualname__),
                getattr(getattr(callback, "__code__", None), "co_firstlineno", None),
            ]
        )
    return {
        "modules": sorted(
            hashlib.sha256(path.read_bytes()).hexdigest() for path in modules
        ),
        "callbacks": callbacks,
        "extra": extra,
    }


def _history(decisions, snapshot, specs):
    sources = {view.source for spec in specs for view in spec.inputs.facts.values()}
    by_id = {
        fact["fact_id"]: fact for fact in snapshot.facts if fact["source"] in sources
    }
    update_ids = replay.revision_updates(by_id.values()).get_column("fact_id")
    updates = (by_id[fact_id] for fact_id in update_ids)
    visible = defaultdict(dict)
    pending = next(updates, None)
    for decision in sorted(
        decisions, key=lambda row: (row["decision_at"], row["row_id"])
    ):
        while pending is not None and pending["known_at"] <= decision["decision_at"]:
            visible[pending["source"]][pending["key"]] = pending
            pending = next(updates, None)
        yield decision, visible


def _facts(history, view: FactInput, at: datetime, excluded: str | None, group: str):
    facts = []
    known_at = None
    for raw in history.values():
        if raw["key"] == excluded:
            continue
        available = raw["known_at"]
        if available > at:
            raise ContractError("future_input", group)
        event = raw["event_at"]
        if view.event_before_decision and event >= at:
            continue
        known_at = available if known_at is None else max(known_at, available)
        if raw["tombstone"]:
            continue
        data = raw["payload"]
        if not isinstance(data, dict):
            raise ContractError("invalid_fact_payload", group)
        payload = MappingProxyType(
            {
                name: _typed(
                    data[name],
                    dtype,
                    f"{group}.{name}",
                    nullable=name in view.nullable_fields,
                )
                for name, dtype in sorted(view.fields.items())
                if name in data
            }
        )
        if payload.keys() != view.fields.keys():
            raise ContractError("missing_fact_field", group)
        facts.append(
            VisibleFact(
                raw["key"],
                raw["revision"],
                event,
                available,
                raw["fact_id"],
                raw["provenance"],
                payload,
            )
        )
    return tuple(facts), known_at


def _values(raw, outputs, at, key):
    if not isinstance(raw, dict) or raw.keys() != outputs.keys():
        raise ContractError("invalid_feature_outputs", key)
    result, reasons = {}, {}
    for output, dtype in sorted(outputs.items()):
        value = raw[output]
        if isinstance(value, VisibleFact) and timestamp(value.known_at, output) > at:
            raise ContractError("future_input", output)
        if isinstance(value, MissingValue):
            reasons[output] = key_string(value.reason, output)
            value = None
        else:
            reasons[output] = "missing_value" if value is None else None
        result[output] = _typed(value, dtype, output, nullable=True)
    return result, reasons


def _calculate(decisions, snapshot, specs, outputs):
    rows = []
    for decision, histories in _history(decisions, snapshot, specs):
        row_id, at = decision["row_id"], decision["decision_at"]
        lineage, computed, reasons = {}, {}, {}
        projected_views = {}
        for spec in specs:
            spec_fields = sorted(ROW_KEYS.keys() | spec.inputs.decision_fields.keys())
            projected = {field: decision[field] for field in spec_fields}
            inputs = {}
            for label, view in sorted(spec.inputs.facts.items()):
                group = f"{spec.name}.{label}"
                excluded = decision.get(view.exclude_key_field)
                signature = (
                    view.source,
                    tuple(sorted(view.fields.items())),
                    excluded,
                    view.event_before_decision,
                    tuple(sorted(view.nullable_fields)),
                )
                if signature not in projected_views:
                    projected_views[signature] = _facts(
                        histories[view.source], view, at, excluded, group
                    )
                inputs[label], lineage[group] = projected_views[signature]
            upstream = {
                key: value
                for dependency in sorted(spec.inputs.upstream)
                for key, value in computed[dependency].items()
            }
            values = spec.compute(projected, inputs, upstream)
            computed[spec.name], spec_reasons = _values(
                values, spec.outputs, at, spec.name
            )
            reasons.update(spec_reasons)
        values = {
            key: value for part in computed.values() for key, value in part.items()
        }
        rows.append(
            {
                "row_id": row_id,
                "decision_at": at,
                "values": values,
                "missing": {key: values[key] is None for key in outputs},
                "missing_reasons": reasons,
                "input_known_at": lineage,
            }
        )
    return sorted(rows, key=lambda row: row["row_id"])


def _validate_partition(rows, decisions, outputs, groups):
    if [row.get("row_id") for row in rows] != [row["row_id"] for row in decisions]:
        raise ContractError("invalid_feature_partition", "row_id", 4)
    for row, decision in zip(rows, decisions, strict=True):
        row_id, at = decision["row_id"], decision["decision_at"]
        if row.keys() != {
            "row_id",
            "decision_at",
            "values",
            "missing",
            "missing_reasons",
            "input_known_at",
        }:
            raise ContractError("invalid_feature_partition", row_id, 4)
        if timestamp(row["decision_at"], row_id) != at:
            raise ContractError("invalid_feature_partition", row_id, 4)
        row["decision_at"] = at
        values, _ = _values(row["values"], outputs, at, row_id)
        missing = row["missing"]
        if (
            not isinstance(missing, dict)
            or missing.keys() != outputs.keys()
            or any(missing[key] is not (values[key] is None) for key in outputs)
        ):
            raise ContractError("invalid_feature_partition", row_id, 4)
        reasons = row["missing_reasons"]
        if (
            not isinstance(reasons, dict)
            or reasons.keys() != outputs.keys()
            or any(
                reasons[key] is not None
                if not missing[key]
                else not isinstance(reasons[key], str) or not reasons[key].strip()
                for key in outputs
            )
        ):
            raise ContractError("invalid_feature_partition", row_id, 4)
        if (
            not isinstance(row["input_known_at"], dict)
            or row["input_known_at"].keys() != groups
        ):
            raise ContractError("invalid_feature_partition", row_id, 4)
        for key, value in row["input_known_at"].items():
            if value is not None:
                known = timestamp(value, key)
                if known > at:
                    raise ContractError("future_input", key, 4)
                row["input_known_at"][key] = known


def build_features(
    decisions: Iterable[dict],
    snapshot: Snapshot,
    names: Iterable[str],
    *,
    registry: Mapping[str, FeatureSpec],
    cache_home: Path | None = None,
    parameters: Mapping | None = None,
    implementation_hash: str | None = None,
    domain: str | None = None,
) -> dict:
    """Evaluate trusted callbacks on projected data, or reuse a checked partition."""
    requested = sorted({key_string(name, "feature") for name in names})
    specs = _graph(requested, registry)
    definitions = [_definition(spec) for spec in specs]
    outputs = _output_types(specs)
    decisions = _decisions(decisions, specs)
    groups = {f"{spec.name}.{label}" for spec in specs for label in spec.inputs.facts}
    descriptor = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "domain": key_string(domain, "domain") if domain is not None else None,
        "source_snapshot": snapshot.snapshot_id,
        "requested": requested,
        "specs": definitions,
        "decisions": decisions,
        "implementation": _implementation(specs, implementation_hash),
        "parameters": dict(parameters) if parameters is not None else {},
    }
    try:
        feature_id = _digest(descriptor)
    except (ValueError, TypeError, UnicodeError) as exc:
        raise ContractError("invalid_feature_parameters", "parameters") from exc
    provenance = snapshot.manifest.get("provenance", {})
    rows = (
        read_partition(cache_home, feature_id, snapshot.snapshot_id, provenance)
        if cache_home is not None
        else None
    )
    cache_hit = rows is not None
    if cache_hit:
        try:
            _validate_partition(rows, decisions, outputs, groups)
        except ContractError as exc:
            if exc.status == 4:
                raise
            raise ContractError("invalid_feature_partition", feature_id, 4) from exc
    else:
        rows = _calculate(decisions, snapshot, specs, outputs)
        if cache_home is not None:
            write_partition(
                cache_home, feature_id, snapshot.snapshot_id, provenance, rows
            )
    coverage = {}
    for key in outputs:
        missing = sum(row["missing"][key] for row in rows)
        coverage[key] = {"present": len(rows) - missing, "missing": missing}
    return {
        "feature_id": feature_id,
        "cache_hit": cache_hit,
        "rows": rows,
        "coverage": coverage,
        "provenance": provenance,
    }
