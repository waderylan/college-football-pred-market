"""Ingest complete regulation possession histories and replay their scores."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

from satlab.core.contracts import ContractError
from satlab.core.replay import as_of
from satlab.core.store import Snapshot, canonical_json, key_string, timestamp

DRIVE_SOURCE = "cfb.drives"
REGULATION_SOURCE = "cfb.regulation"
DRIVE_FIELDS = {
    "drive_id",
    "possession_team_id",
    "start_field_position",
    "remaining_game_seconds",
    "drive_duration_seconds",
    "terminal_event",
    "home_points",
    "away_points",
    "next_field_position",
    "drive_complete",
}
DRIVE_POINTS = {
    "touchdown": frozenset({(6, 0), (7, 0), (8, 0), (6, 2)}),
    "field_goal": frozenset({(3, 0)}),
    "empty": frozenset({(0, 0)}),
    "defensive_score": frozenset({(0, 6), (0, 7), (0, 8), (2, 6)}),
    "safety": frozenset({(0, 2)}),
    "expiration": frozenset({(0, 0)}),
}
DRIVE_OUTCOMES = tuple(DRIVE_POINTS)
_CLOCK_FIELDS = ("received_at", "ready_at", "published_at", "assumed_available_at")


@dataclass(frozen=True)
class Drive:
    game_id: str
    drive_id: str
    home_id: str
    away_id: str
    possession_id: str
    field_position: int
    remaining: int
    period: int
    home_score: int
    away_score: int
    outcome: str
    home_points: int
    away_points: int
    duration: int
    next_position: int
    known_at: datetime
    kickoff_at: datetime
    neutral: bool


def _number(raw, field, key, low, high):
    value = raw.get(field)
    if type(value) is not int or not low <= value <= high:
        raise ContractError("invalid_drive", f"{key}.{field}")
    return value


def _drive(play, schedule):
    payload, game_id = play["payload"], play["payload"]["game_id"]
    raw = payload["raw"]
    if any(raw.get(field) is None for field in DRIVE_FIELDS - {"drive_complete"}):
        raise ContractError("incomplete_drive", game_id)
    complete = raw.get("drive_complete")
    if (
        complete is not None
        and complete is not True
        and str(complete).lower() not in ("true", "1")
    ):
        raise ContractError("incomplete_drive", game_id)
    drive_id = raw["drive_id"]
    if type(drive_id) is int:
        drive_id = str(drive_id)
    drive_id = key_string(drive_id, f"{game_id}.drive_id")
    key = f"{game_id}/{drive_id}"
    home, away = payload["home_id"], payload["away_id"]
    possession = raw["possession_team_id"]
    reverse = str(raw.get("reverse_participants", False)).lower() in ("true", "1")
    if str(possession) == str(raw["homeTeamId"]):
        owner = away if reverse else home
    elif str(possession) == str(raw["awayTeamId"]):
        owner = home if reverse else away
    else:
        raise ContractError("invalid_drive_possession", key)
    period = payload["period"]
    remaining = _number(raw, "remaining_game_seconds", key, 1, 3600)
    duration = _number(raw, "drive_duration_seconds", key, 1, 1800)
    boundary = 1800 if period <= 2 else 0
    ending = remaining - duration
    outcome = raw["terminal_event"]
    if (
        period != 1 + (3600 - remaining) // 900
        or ending < boundary
        or outcome not in DRIVE_OUTCOMES
        or (outcome == "expiration" and duration != (remaining - 1) % 900 + 1)
    ):
        raise ContractError("invalid_drive", key)
    home_points = _number(raw, "home_points", key, 0, 8)
    away_points = _number(raw, "away_points", key, 0, 8)
    if reverse:
        home_points, away_points = away_points, home_points
    offense = home_points if owner == home else away_points
    defense = away_points if owner == home else home_points
    if (offense, defense) not in DRIVE_POINTS[outcome]:
        raise ContractError("invalid_drive_scoring", key)
    return {
        "game_id": game_id,
        "drive_id": drive_id,
        "home_id": home,
        "away_id": away,
        "possession_id": owner,
        "remaining": remaining,
        "period": period,
        "field_position": _number(raw, "start_field_position", key, 1, 99),
        "outcome": outcome,
        "home_points": home_points,
        "away_points": away_points,
        "duration": duration,
        "next_position": _number(raw, "next_field_position", key, 1, 99),
        "kickoff_at": schedule["kickoff_at"],
        "neutral": schedule["neutral"],
    }


def _scored_history(plays, schedule, counts):
    seen = {}
    invalid = False
    for play in plays:
        if play["payload"]["period"] > 4:
            counts["overtime_drive"] += 1
            continue
        try:
            drive = _drive(play, schedule)
        except ContractError as exc:
            counts[exc.code] += 1
            invalid = True
            continue
        previous = seen.setdefault(drive["drive_id"], (drive, play))
        if previous[0] != drive:
            counts["conflicting_drive"] += 1
            invalid = True
        elif previous[0] is not drive:
            counts["duplicate_drive"] += 1
            if _archive_order(play) > _archive_order(previous[1]):
                seen[drive["drive_id"]] = (drive, play)
    if invalid:
        return []
    ordered = sorted(
        seen.values(), key=lambda pair: (-pair[0]["remaining"], pair[0]["drive_id"])
    )
    remaining, home_score, away_score = 3600, 0, 0
    previous = None
    for drive, _ in ordered:
        if drive["remaining"] != remaining:
            counts["invalid_drive_clock_chain"] += 1
            return []
        if previous is not None and remaining != 1800:
            same_team = previous["possession_id"] == drive["possession_id"]
            retains = previous["outcome"] in ("defensive_score", "expiration")
            if (
                previous["next_position"] != drive["field_position"]
                or same_team != retains
            ):
                counts["invalid_drive_transition"] += 1
                return []
        drive["home_score"], drive["away_score"] = home_score, away_score
        home_score += drive["home_points"]
        away_score += drive["away_points"]
        remaining -= drive["duration"]
        previous = drive
    return ordered if remaining == 0 and previous["period"] == 4 else []


def _archive_order(play):
    known = max(
        timestamp(play[field], field)
        for field in _CLOCK_FIELDS
        if play.get(field) is not None
    )
    return known, timestamp(play["event_at"], "wallclock")


def _fact(source, key, revision, event, clock, payload):
    return {
        "source": source,
        "key": key,
        "revision": revision,
        "event_at": event,
        "provenance": clock["provenance"],
        "payload": payload,
        **{field: clock[field] for field in _CLOCK_FIELDS if field in clock},
    }


def build_drive_facts(plays, outcomes, schedules) -> tuple[list[dict], dict]:
    """Map optional possession summaries in validated play archives.

    Regulation scores come from a continuous four-quarter scoring history.
    Outcome clocks establish completion and archive readiness only.
    """
    by_game = defaultdict(list)
    for fact in plays:
        payload, revision = fact["payload"], fact["revision"]
        by_game[payload["game_id"], revision].append(fact)
    schedule_by_version = {
        (fact["key"], fact["revision"]): fact["payload"] for fact in schedules
    }
    counts = Counter()
    facts = []
    for outcome in outcomes:
        game_id, revision = outcome["key"], outcome["revision"]
        records = by_game[game_id, revision]
        if not any(
            any(
                record["payload"]["raw"].get(field) is not None
                for field in DRIVE_FIELDS
            )
            for record in records
        ):
            continue
        selection = outcome["payload"]["schedule_revision"]
        schedule = schedule_by_version[game_id, selection]
        ordered = _scored_history(records, schedule, counts)
        if not ordered:
            counts["incomplete_regulation"] += 1
            continue
        for drive, play in ordered:
            key = canonical_json([game_id, drive["drive_id"]])
            facts.append(
                _fact(DRIVE_SOURCE, key, revision, play["event_at"], play, drive)
            )
        final, last_play = ordered[-1]
        facts.append(
            _fact(
                REGULATION_SOURCE,
                game_id,
                revision,
                last_play["event_at"],
                outcome,
                {
                    "game_id": game_id,
                    "home_id": final["home_id"],
                    "away_id": final["away_id"],
                    "home_score": final["home_score"] + final["home_points"],
                    "away_score": final["away_score"] + final["away_points"],
                    "kickoff_at": final["kickoff_at"],
                    "period": "regulation",
                    "drive_count": len(ordered),
                },
            )
        )
    return facts, dict(counts)


def regulation_labels(snapshot: Snapshot) -> list[dict]:
    """Return period-4 scores as versioned label candidates."""
    return [
        {
            **fact["payload"],
            "group_id": fact["key"],
            "label_available_at": fact["known_at"],
            "revision": fact["revision"],
            "provenance": fact["provenance"],
        }
        for fact in snapshot.facts
        if fact["source"] == REGULATION_SOURCE and not fact["tombstone"]
    ]


def drive_exclusions(snapshot: Snapshot) -> dict:
    return next(
        (
            fact["payload"].get("drive_exclusions", {})
            for fact in snapshot.facts
            if fact["source"] == "cfb.import" and not fact["tombstone"]
        ),
        {},
    )


def training_drives(
    snapshot: Snapshot, cutoff: datetime, *, game_ids=None
) -> list[Drive]:
    """Read complete prior games using the newest completed regulation vintage."""
    cutoff = timestamp(cutoff, "cutoff")
    try:
        before = cutoff - timedelta(microseconds=1)
    except OverflowError:
        return []
    ids = (
        set(game_ids)
        if game_ids is not None
        else {label["game_id"] for label in regulation_labels(snapshot)}
    )
    requests = [
        {
            "row_id": game,
            "source": REGULATION_SOURCE,
            "key": game,
            "decision_at": before,
        }
        for game in sorted(ids)
    ]
    matches = {
        row["key"]: row for row in as_of(snapshot, requests) if row["reason"] is None
    }
    score_facts = {
        fact["fact_id"]: fact
        for fact in snapshot.facts
        if fact["source"] == REGULATION_SOURCE
    }
    selected = {
        game: (
            score_facts[row["fact_id"]]["revision"],
            row["payload"]["drive_count"],
            row["known_at"],
        )
        for game, row in matches.items()
        if timestamp(row["payload"]["kickoff_at"], game) < cutoff
    }
    histories = defaultdict(list)
    for fact in snapshot.facts:
        if (
            fact["source"] != DRIVE_SOURCE
            or fact["tombstone"]
            or fact["known_at"] >= cutoff
        ):
            continue
        raw = fact["payload"]
        game = raw["game_id"]
        if game in selected and fact["revision"] == selected[game][0]:
            histories[game].append(
                Drive(
                    **{**raw, "kickoff_at": timestamp(raw["kickoff_at"], game)},
                    known_at=selected[game][2],
                )
            )
    drives = [
        drive
        for game, (_, count, _) in selected.items()
        if len(histories[game]) == count
        for drive in histories[game]
    ]
    return sorted(
        drives,
        key=lambda drive: (
            drive.kickoff_at,
            drive.game_id,
            -drive.remaining,
            drive.drive_id,
        ),
    )
