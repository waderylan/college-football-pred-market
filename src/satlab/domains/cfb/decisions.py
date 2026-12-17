import hashlib
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from satlab.core.contracts import ContractError
from satlab.core.replay import as_of
from satlab.core.store import Snapshot, canonical_json, read_snapshot, timestamp
from satlab.domains.cfb.source import (
    IMPORT_SOURCE,
    OUTCOME_SOURCE,
    PARSER_VERSION,
    SCHEDULE_SOURCE,
)

HORIZONS = (4320, 1440, 90, 30, 5)
TASK = "pregame_margin"
WIN_TASK = "pregame_win"


def cfb_decisions(home: Path, snapshot_id: str, minutes: int) -> dict:
    return build_decisions(read_snapshot(home, snapshot_id), minutes)


def build_decisions(snapshot: Snapshot, minutes: int, *, task: str = TASK) -> dict:
    decisions, exclusions, latest = _cohort(snapshot, minutes, task)
    outcomes = defaultdict(list)
    for fact in snapshot.facts:
        if fact["source"] == OUTCOME_SOURCE and not fact["tombstone"]:
            outcomes[fact["key"]].append(fact)

    labels, statuses = [], {}
    for decision in decisions:
        row_id, game = decision["row_id"], decision["group_id"]
        terminal = latest[game]
        canceled = (
            not terminal["tombstone"] and terminal["payload"]["status"] == "canceled"
        )
        revisions = (
            []
            if canceled
            else _labels(
                row_id, decision["home_id"], decision["away_id"], outcomes[game], task
            )
        )
        labels.extend(revisions)
        status = "resolved" if revisions else "canceled" if canceled else "unresolved"
        statuses[row_id] = status
        if status != "resolved":
            exclusions[status] += 1
    return {
        "snapshot_id": snapshot.snapshot_id,
        "decisions": decisions,
        "labels": sorted(labels, key=lambda row: (row["row_id"], row["revision"])),
        "label_status": statuses,
        "exclusions": dict(exclusions),
        "provenance": snapshot.manifest["provenance"],
    }


def pregame_decisions(
    snapshot: Snapshot, minutes: int, *, task: str = TASK
) -> list[dict]:
    decisions, _, _ = _cohort(snapshot, minutes, task)
    return decisions


def shadow_labels(
    snapshot: Snapshot, task: str, forecasts: list[dict], as_of_at: datetime
):
    """Resolve later labels against issued participants even after a schedule change."""
    if snapshot.manifest["parser_version"] != PARSER_VERSION:
        raise ContractError("invalid_cfb_snapshot", snapshot.snapshot_id)
    decisions = {row["row_id"]: row["decision"] for row in forecasts}
    games = {row["group_id"] for row in decisions.values()}
    outcomes = defaultdict(list)
    schedule = {}
    for fact in snapshot.facts:
        if fact["key"] not in games:
            continue
        if fact["source"] == OUTCOME_SOURCE and not fact["tombstone"]:
            outcomes[fact["key"]].append(fact)
        if fact["source"] == SCHEDULE_SOURCE:
            schedule[fact["fact_id"]] = fact
    state = as_of(
        Snapshot(snapshot.snapshot_id, snapshot.manifest, tuple(schedule.values())),
        [
            {
                "row_id": game,
                "source": SCHEDULE_SOURCE,
                "key": game,
                "decision_at": as_of_at,
            }
            for game in sorted(games)
        ],
    )
    excluded = {}
    for match in state:
        fact = schedule.get(match["fact_id"])
        if fact is not None and (
            fact["tombstone"] or fact["payload"]["status"] == "canceled"
        ):
            excluded[match["key"]] = {
                "target": None,
                "revision": fact["revision"],
                "label_available_at": fact["known_at"],
                "provenance": fact["provenance"],
                "reason": "withdrawn_schedule" if fact["tombstone"] else "canceled",
            }
    result = {}
    for key, decision in decisions.items():
        game = decision["group_id"]
        result[key] = (
            [excluded[game]]
            if game in excluded
            else _labels(
                key, decision["home_id"], decision["away_id"], outcomes[game], task
            )
        )
    return result


def _cohort(
    snapshot: Snapshot, minutes: int, task: str = TASK
) -> tuple[list[dict], Counter, dict]:
    if minutes not in HORIZONS:
        raise ContractError("invalid_horizon", "minutes")
    metadata = [fact for fact in snapshot.facts if fact["source"] == IMPORT_SOURCE]
    if (
        snapshot.manifest["parser_version"] != PARSER_VERSION
        or len(metadata) != 1
        or metadata[0]["tombstone"]
    ):
        raise ContractError("invalid_cfb_snapshot", snapshot.snapshot_id)
    exclusions = Counter(metadata[0]["payload"]["exclusions"])
    schedule = [fact for fact in snapshot.facts if fact["source"] == SCHEDULE_SOURCE]
    latest = {}

    candidates, requests = {}, []
    for fact in schedule:
        game = fact["key"]
        if game not in latest or latest[game]["revision"] < fact["revision"]:
            latest[game] = fact
        if fact["tombstone"] or fact["payload"]["status"] == "canceled":
            continue
        kickoff = timestamp(fact["payload"]["kickoff_at"], f"{game}.kickoff_at")
        try:
            decision_at = kickoff - timedelta(minutes=minutes)
        except OverflowError:
            continue
        row_id = _row_id(fact, minutes, decision_at, task)
        candidates[row_id] = fact
        requests.append(
            {
                "row_id": row_id,
                "source": SCHEDULE_SOURCE,
                "key": game,
                "decision_at": decision_at,
            }
        )

    schedule_snapshot = Snapshot(
        snapshot.snapshot_id, snapshot.manifest, tuple(schedule)
    )
    decisions, has_checkpoint = [], set()
    for match in as_of(schedule_snapshot, requests):
        row_id = match["row_id"]
        fact = candidates[row_id]
        # Replay selects the highest revision visible at the checkpoint, including
        # a cancellation or tombstone that supersedes an earlier schedule.
        if match["fact_id"] != fact["fact_id"]:
            continue
        game, payload = match["key"], fact["payload"]
        has_checkpoint.add(game)
        reason = _division_exclusion(payload)
        if reason:
            exclusions[reason] += 1
            continue

        home, away, neutral = (
            payload[key] for key in ("home_id", "away_id", "neutral")
        )
        decisions.append(
            {
                "row_id": row_id,
                "group_id": game,
                "subject_id": home,
                "decision_at": match["decision_at"],
                "horizon": minutes,
                "task": task,
                "schedule_revision": fact["revision"],
                "home_id": home,
                "away_id": away,
                "neutral": neutral,
                "home_advantage": int(not neutral),
                "provenance": fact["provenance"],
            }
        )
    for game, fact in latest.items():
        if game in has_checkpoint or fact["tombstone"]:
            continue
        reason = (
            "canceled"
            if fact["payload"]["status"] == "canceled"
            else "missing_checkpoint"
        )
        exclusions[reason] += 1
    return sorted(decisions, key=lambda row: row["row_id"]), exclusions, latest


def _row_id(fact: dict, minutes: int, decision_at: datetime, task: str) -> str:
    identity = [
        "cfb",
        fact["key"],
        fact["payload"]["home_id"],
        task,
        minutes,
        fact["revision"],
        decision_at,
    ]
    return hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()


def _division_exclusion(payload: dict) -> str | None:
    divisions = {payload["home_division"], payload["away_division"]}
    if divisions & {None, "", "unknown", "UNKNOWN"}:
        return "unknown_division"
    if len(divisions) > 1:
        return "mixed_division"
    return "non_fbs" if divisions != {"FBS"} else None


def _labels(
    row_id: str, home: str, away: str, outcomes: list[dict], task: str
) -> list[dict]:
    labels = []
    for fact in outcomes:
        payload = fact["payload"]
        if (payload["home_id"], payload["away_id"]) != (home, away):
            continue
        margin = payload["home_score"] - payload["away_score"]
        if task == WIN_TASK:
            target = float(margin > 0) if margin else None
        else:
            target = float(margin)
        labels.append(
            {
                "row_id": row_id,
                "target": target,
                "label_available_at": fact["known_at"],
                "revision": fact["revision"],
                "provenance": fact["provenance"],
                **({"reason": "tie"} if target is None else {}),
            }
        )
    return labels
