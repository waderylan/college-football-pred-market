from pathlib import Path

from satlab.core.contracts import ContractError
from satlab.core.features import build_features
from satlab.core.store import read_snapshot


def materialize_task_features(
    home: Path, snapshot_id: str, task: str, names: list[str], minutes: int
) -> dict:
    if task != "pregame_margin":
        raise ContractError("unknown_task", task)

    from satlab.domains.cfb.decisions import pregame_decisions
    from satlab.domains.cfb.features import FEATURE_SPECS

    snapshot = read_snapshot(home, snapshot_id)
    result = build_features(
        pregame_decisions(snapshot, minutes),
        snapshot,
        names,
        registry=FEATURE_SPECS,
        cache_home=home,
    )
    return {
        "snapshot_id": snapshot_id,
        "feature_id": result["feature_id"],
        "cache_hit": result["cache_hit"],
        "coverage": result["coverage"],
        "provenance": result["provenance"],
    }
