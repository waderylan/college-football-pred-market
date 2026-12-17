"""Deterministic strategy choices for full-game binary winner contracts."""

from decimal import Decimal

from satlab.markets.contracts import probability

POLICIES = {
    "no_action": "Observe the available signals without placing simulated orders.",
    "fixed_edge": "Buy when the estimated chance exceeds the ask, fees and the minimum edge.",
    "agreement": "Use the lower estimate from two distinct models that favor the same side.",
}


def strategy_probability(policy, forecasts, side):
    if policy not in POLICIES:
        raise ValueError("Unknown simulation strategy")
    if policy == "no_action":
        return None, "strategy_no_action"
    if not forecasts or any(item.get("probability") is None for item in forecasts):
        return None, "missing_model_probability"
    if side not in ("home", "away"):
        return None, "unsupported_side"
    values = [
        probability(row["probability"], "forecast probability") for row in forecasts
    ]
    if side == "away":
        values = [1 - value for value in values]
    if policy == "agreement":
        if (
            len(values) != 2
            or len({row.get("model_digest") for row in forecasts}) != 2
            or any(not row.get("model_digest") for row in forecasts)
        ):
            return None, "distinct_models_required"
        if any(value <= Decimal("0.5") for value in values):
            return None, "models_disagree"
    return min(values), None
