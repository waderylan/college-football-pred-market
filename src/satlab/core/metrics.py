from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from itertools import pairwise
from math import fsum, log, log1p
from numbers import Real
from random import Random
from statistics import mean

from .contracts import ContractError, finite, unique_key
from .store import key_string

_EPSILON = 1e-12
_BOOTSTRAP_REPLICATES = 2_000
_COMPARISON_FIELDS = ("group_id", "fold_id", "task", "horizon", "label_revision")


def mae(actual: Sequence[float], predicted: Sequence[float]) -> float:
    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("MAE needs equally sized, non-empty inputs")
    return finite(mean(abs(a - p) for a, p in zip(actual, predicted)), "mae")


def _number(value, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ContractError("invalid_number", key)
    return finite(value, key)


def _target(value, key: str, metric: str) -> float:
    target = _number(value, f"{key}.target")
    if metric in ("brier", "log_loss") and target not in (0.0, 1.0):
        raise ContractError("invalid_binary_target", key)
    return target


def _prediction(value, key: str, metric: str):
    if metric == "crps":
        if not isinstance(value, Iterable) or isinstance(value, (str, bytes, Mapping)):
            raise ContractError("invalid_draws", key)
        samples = sorted(_number(draw, f"{key}.draws") for draw in value)
        if not samples:
            raise ContractError("empty_draws", key)
        return samples
    binary = metric in ("brier", "log_loss")
    try:
        prediction = _number(value, f"{key}.prediction")
    except ContractError as exc:
        if binary:
            raise ContractError("invalid_probability", key) from exc
        raise
    if binary and not 0 <= prediction <= 1:
        raise ContractError("invalid_probability", key)
    return prediction


def _loss(actual: float, prediction, metric: str) -> float:
    if metric == "mae":
        return abs(actual - prediction)
    if metric == "brier":
        return (actual - prediction) ** 2
    if metric == "log_loss":
        clipped = min(max(prediction, _EPSILON), 1 - _EPSILON)
        return -log(clipped) if actual == 1 else -log1p(-clipped)
    size = len(prediction)
    # In the ordered pair sum each neighboring gap is crossed by i * (n-i)
    # pairs in each direction. The half factor cancels the second direction.
    half_pair_difference = fsum(
        (high - low) * (i / size) * ((size - i) / size)
        for i, (low, high) in enumerate(pairwise(prediction), 1)
    )
    return max(
        mean(abs(actual - draw) for draw in prediction) - half_pair_difference, 0.0
    )


def _binary(actual: Sequence[float], predicted: Sequence[float], metric: str) -> float:
    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Binary scoring needs equally sized, non-empty inputs")
    return mean(
        _loss(_target(a, str(i), metric), _prediction(p, str(i), metric), metric)
        for i, (a, p) in enumerate(zip(actual, predicted, strict=True))
    )


def brier(actual: Sequence[float], predicted: Sequence[float]) -> float:
    return _binary(actual, predicted, "brier")


def log_loss(actual: Sequence[float], predicted: Sequence[float]) -> float:
    return _binary(actual, predicted, "log_loss")


def crps(actual: float, draws: Iterable[float]) -> float:
    return finite(
        _loss(
            _target(actual, "crps", "crps"), _prediction(draws, "crps", "crps"), "crps"
        ),
        "crps",
    )


def _index(rows: Iterable[Mapping], kind: str) -> dict:
    seen = set()
    indexed = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ContractError("invalid_score_row", kind)
        row_id = unique_key(
            key_string(row.get("row_id"), f"{kind}.row_id"), seen, "row_id"
        )
        indexed[row_id] = row
    return indexed


def _groups(losses: dict[str, float], labels: dict) -> dict[str, float]:
    by_group = defaultdict(list)
    for row_id in sorted(losses):
        by_group[labels[row_id]["group_id"]].append(losses[row_id])
    return {group: mean(by_group[group]) for group in sorted(by_group)}


def _coverage(labels: dict, scored_ids: Collection[str]) -> dict:
    eligible_groups = len({row["group_id"] for row in labels.values()})
    scored_groups = len({labels[row_id]["group_id"] for row_id in scored_ids})
    return {
        "eligible_rows": len(labels),
        "scored_rows": len(scored_ids),
        "eligible_groups": eligible_groups,
        "scored_groups": scored_groups,
        "row_fraction": len(scored_ids) / len(labels),
        "group_fraction": scored_groups / eligible_groups,
    }


def _candidate(labels, targets, predictions, metric):
    extra = predictions.keys() - labels.keys()
    missing = labels.keys() - predictions.keys()
    if extra:
        raise ContractError("unexpected_prediction", min(extra))
    if missing:
        raise ContractError("missing_prediction", min(missing))

    losses, reasons = {}, {}
    for row_id, label in sorted(labels.items()):
        row = predictions[row_id]
        target = targets[row_id]
        if "target" in row and row["target"] != target:
            raise ContractError("target_mismatch", row_id)
        for name in _COMPARISON_FIELDS:
            if name in row and (name not in label or row[name] != label[name]):
                raise ContractError(f"{name}_mismatch", row_id)
        status = row.get("status", "ok")
        value = row.get("prediction")
        if status == "abstain":
            if value is not None:
                raise ContractError("invalid_abstention", row_id)
            reasons[row_id] = key_string(
                row.get("reason", "abstain"), f"{row_id}.reason"
            )
            continue
        if status != "ok" and (status != "unresolved" or target is not None):
            raise ContractError("invalid_prediction_status", row_id)
        prediction = _prediction(value, row_id, metric)
        if target is None:
            reasons[row_id] = "unresolved"
        else:
            losses[row_id] = finite(
                _loss(target, prediction, metric), f"{row_id}.{metric}"
            )
    group_losses = _groups(losses, labels)
    return {
        "loss": mean(group_losses.values()) if group_losses else None,
        "coverage": _coverage(labels, losses),
        "scored_ids": sorted(losses),
        "row_losses": losses,
        "exclusions": dict(Counter(reasons.values())),
    }


def _percentile(ordered: list[float], fraction: float) -> float:
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    mix = position - lower
    return ordered[lower] * (1 - mix) + ordered[min(lower + 1, len(ordered) - 1)] * mix


def _interval(differences: dict[str, float], blocks: Mapping[str, str] | None):
    if len(differences) < 2:
        return None, "insufficient_groups"
    rng = Random(42)
    if blocks is None:
        values = list(differences.values())
        size = len(values)
        replicates = [
            fsum(rng.choices(values, k=size)) / size
            for _ in range(_BOOTSTRAP_REPLICATES)
        ]
    else:
        block_differences = defaultdict(list)
        for group, difference in differences.items():
            if group not in blocks:
                raise ContractError("missing_block", group)
            block = key_string(blocks[group], f"{group}.block")
            block_differences[block].append(difference)
        size = len(block_differences)
        if size < 2:
            return None, "insufficient_blocks"
        pairs = [
            (fsum(block_differences[block]), len(block_differences[block]))
            for block in sorted(block_differences)
        ]
        replicates = []
        for _ in range(_BOOTSTRAP_REPLICATES):
            sampled = rng.choices(pairs, k=size)
            replicates.append(
                fsum(total for total, _ in sampled) / sum(count for _, count in sampled)
            )
    replicates.sort()
    return [_percentile(replicates, 0.025), _percentile(replicates, 0.975)], "ok"


def _paired(labels, targets, baseline, challenger, blocks):
    base_losses = baseline["row_losses"]
    next_losses = challenger["row_losses"]
    matched = sorted(base_losses.keys() & next_losses.keys())
    base_groups = _groups({key: base_losses[key] for key in matched}, labels)
    next_groups = _groups({key: next_losses[key] for key in matched}, labels)
    differences = {
        group: base_groups[group] - next_groups[group] for group in base_groups
    }
    interval, interval_status = _interval(differences, blocks)
    reasons = Counter()
    for row_id in sorted(labels.keys() - (base_losses.keys() & next_losses.keys())):
        if targets[row_id] is None:
            reasons["unresolved"] += 1
        elif row_id in base_losses:
            reasons["challenger_abstain"] += 1
        elif row_id in next_losses:
            reasons["baseline_abstain"] += 1
        else:
            reasons["both_abstain"] += 1
    return {
        "baseline_loss": mean(base_groups.values()) if base_groups else None,
        "challenger_loss": mean(next_groups.values()) if next_groups else None,
        "improvement": mean(differences.values()) if differences else None,
        "interval": interval,
        "interval_status": interval_status,
        "matched_ids": matched,
        "coverage": _coverage(labels, matched),
        "exclusions": dict(reasons),
    }


def evaluate(
    labels: Iterable[Mapping],
    predictions: Iterable[Mapping],
    *,
    metric: str,
    challenger: Iterable[Mapping] | None = None,
    blocks: Mapping[str, str] | None = None,
) -> dict:
    """Score group-weighted losses and compare candidates on identical rows.

    Labels supply row_id, group_id and target, with null targets for unresolved
    outcomes. Predictions supply row_id and prediction, or status='abstain' with
    an optional reason. A blocks mapping assigns group IDs to independent
    resampling units, such as UTC weeks.
    """
    if metric not in ("mae", "brier", "log_loss", "crps"):
        raise ContractError("invalid_metric", str(metric))
    label_rows = _index(labels, "labels")
    if not label_rows:
        raise ContractError("empty_evaluation", "labels", 3)
    targets = {}
    for row_id, label in sorted(label_rows.items()):
        key_string(label.get("group_id"), f"{row_id}.group_id")
        if "target" not in label:
            raise ContractError("missing_target", row_id)
        targets[row_id] = (
            None
            if label["target"] is None
            else _target(label["target"], row_id, metric)
        )
    for name in ("task", "horizon"):
        expected = next(iter(label_rows.values())).get(name)
        if any(row.get(name) != expected for row in label_rows.values()):
            raise ContractError(f"mixed_{name}", name)

    baseline_result = _candidate(
        label_rows, targets, _index(predictions, "predictions"), metric
    )
    challenger_result = None
    paired = None
    if challenger is not None:
        challenger_result = _candidate(
            label_rows, targets, _index(challenger, "challenger"), metric
        )
        paired = _paired(
            label_rows, targets, baseline_result, challenger_result, blocks
        )
    return {
        "metric": metric,
        "baseline": baseline_result,
        "challenger": challenger_result,
        "paired": paired,
    }
