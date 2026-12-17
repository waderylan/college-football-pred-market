import json
from pathlib import Path

from satlab.core.contracts import ContractError
from satlab.core.features import build_features
from satlab.core.store import canonical_json, read_snapshot, timestamp, write_snapshot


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


def materialize_cfb_folds(home: Path, snapshot_id: str, path: Path) -> dict:
    from satlab.core.splits import build_folds
    from satlab.domains.cfb.decisions import build_decisions

    try:
        configuration = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ContractError("read_failed", "windows", 4) from exc
    except (UnicodeError, ValueError) as exc:
        raise ContractError("invalid_json", "windows") from exc
    if not isinstance(configuration, dict) or not isinstance(
        configuration.get("windows"), list
    ):
        raise ContractError("invalid_windows", "windows")
    minutes = configuration.get("minutes", 90)
    if type(minutes) is not int:
        raise ContractError("invalid_horizon", "minutes")
    score_as_of = timestamp(configuration.get("score_as_of"), "score_as_of")
    snapshot = read_snapshot(home, snapshot_id)
    cohort = build_decisions(snapshot, minutes)
    folds = build_folds(
        cohort["decisions"], cohort["labels"], configuration["windows"], score_as_of
    )
    metadata = {
        "snapshot_id": snapshot.snapshot_id,
        "score_as_of": score_as_of,
        "minutes": minutes,
        "windows": [
            {
                "fold_id": window["fold_id"],
                "start": timestamp(window["start"], "start"),
                "end": timestamp(window["end"], "end"),
            }
            for window in configuration["windows"]
        ],
        "provenance": snapshot.manifest["provenance"],
    }
    facts = [_fold_fact("split.metadata", "config", score_as_of, metadata)]
    facts.extend(
        _fold_fact(
            f"split.{table}",
            canonical_json([row["fold_id"], row["row_id"]]),
            row["cutoff"],
            row,
        )
        for table, rows in folds.items()
        for row in rows
    )
    artifact = write_snapshot(
        home, facts, parser_version="split.1", parent_ids=[snapshot_id]
    )
    return {"split_id": artifact.snapshot_id, **metadata, **folds}


def _fold_fact(source, key, when, payload):
    return {
        "source": source,
        "key": key,
        "revision": 0,
        "event_at": when,
        "ready_at": when,
        "received_at": when,
        "provenance": "synthetic",
        "payload": payload,
    }
