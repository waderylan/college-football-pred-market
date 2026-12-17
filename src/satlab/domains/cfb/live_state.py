"""Reduce one visible journal prefix to a regulation pre-snap football state."""

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

from satlab.core.store import timestamp

_CLOCK = re.compile(r"([0-9]{1,2}):([0-9]{2})")
_NON_SCRIMMAGE = re.compile(
    r"kickoff|extra point|two[ -]point|conversion|review|challenge|timeout|end (?:of |period)|coin toss|administrative",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LiveState:
    game_id: str
    lifecycle: str | None = None
    reason: str | None = None
    home_id: str | None = None
    away_id: str | None = None
    home_team: str | None = None
    away_team: str | None = None
    season: int | None = None
    kickoff: datetime | None = None
    forecast_eligible: bool = False
    neutral_site: bool | None = None
    home_score: int | None = None
    away_score: int | None = None
    period: int | None = None
    clock: str | None = None
    seconds_remaining: int | None = None
    possession_id: str | None = None
    offense_home: bool | None = None
    down: int | None = None
    distance: int | None = None
    yards_to_goal: int | None = None
    spot: int | None = None
    drive_id: str | None = None
    snap_id: str | None = None
    known_at: datetime | None = None
    seq: int | None = None
    parent_seqs: tuple[int, ...] = ()
    last_play: dict | None = None
    received_at: datetime | None = None
    published_at: datetime | None = None


def _optional_time(value, field):
    return timestamp(value, field) if value is not None else None


def _bounded(value, low, high):
    return type(value) is int and low <= value <= high


def _remaining(period, clock):
    if not _bounded(period, 1, 4) or not isinstance(clock, str):
        return None
    match = _CLOCK.fullmatch(clock)
    if match is None:
        return None
    minutes, seconds = map(int, match.groups())
    clock_seconds = 60 * minutes + seconds
    if seconds >= 60 or clock_seconds > 900:
        return None
    return (4 - period) * 900 + clock_seconds


def _known_at(row):
    return timestamp(row["known_at"], "known_at"), row["seq"]


def _revision(row):
    return row["revision"], row["seq"]


def _state_rows(events, game_id, at):
    visible = {}
    for row in events:
        if row.get("game_id") != game_id or row.get("kind") not in {
            "game",
            "game_state",
            "play",
        }:
            continue
        boundary = _known_at(row)
        if at is not None and boundary[0] > at:
            continue
        key = (row["source"], row["kind"], row["entity_key"])
        if key not in visible or _revision(row) > _revision(visible[key]):
            visible[key] = row
    return sorted(visible.values(), key=_known_at)


def _play_sort(row):
    seq = str(row.get("upstream_seq") or "")
    return (
        int(seq) if seq.isascii() and seq.isdecimal() and len(seq) <= 40 else -1,
        row["seq"],
    )


def _last_play(data, play_rows):
    situation = data.get("situation") or {}
    embedded = data.get("last_play")
    last_id = situation.get("last_play_id")
    if last_id:
        row = play_rows.get(last_id)
        if row and row["tombstone"]:
            return None, None
        if embedded is not None:
            return embedded, row["seq"] if row and row["payload"] == embedded else None
        if row:
            return row["payload"], row["seq"]
    visible = [row for row in play_rows.values() if not row["tombstone"]]
    if visible:
        row = max(visible, key=_play_sort)
        return row["payload"], row["seq"]
    return None, None


def _position(situation, last, state):
    down = situation.get("down")
    distance = situation.get("distance")
    yards = situation.get("yards_to_goal")
    if (
        situation.get("direct")
        and down is not None
        and distance is not None
        and yards is not None
    ):
        return (down, distance, yards), None
    if not last:
        return None, "missing_situation"
    end = last.get("end") or {}
    team = end.get("team")
    end_team = (
        str(team["id"])
        if isinstance(team, dict) and team.get("id") is not None
        else None
    )
    if (
        not state.drive_id
        or last.get("drive_id") != state.drive_id
        or last.get("period") != state.period
        or last.get("clock") != state.clock
        or last.get("home_score") != state.home_score
        or last.get("away_score") != state.away_score
        or end_team != state.possession_id
    ):
        return None, "conflicting_play_end"
    if last.get("scoring_play") or _NON_SCRIMMAGE.search(last.get("play_type") or ""):
        return None, "non_scrimmage"
    result = (end.get("down"), end.get("distance"), end.get("yardsToEndzone"))
    if any(
        value is not None and value != end_value
        for value, end_value in zip((down, distance, yards), result, strict=True)
    ):
        return None, "conflicting_play_end"
    return result, None


def _active_state(state, situation, same_response_play):
    if state.period is not None and state.period > 4:
        return replace(state, reason="overtime")
    if not all(
        _bounded(score, 0, 150) for score in (state.home_score, state.away_score)
    ):
        return replace(state, reason="missing_score")
    if not state.seconds_remaining:
        return replace(state, reason="invalid_clock")
    if situation.get("in_review") or _NON_SCRIMMAGE.search(
        situation.get("snap_type") or ""
    ):
        return replace(state, reason="non_scrimmage")
    if situation.get("conflicting"):
        return replace(state, reason="conflicting_situation")
    if not state.possession_id or state.possession_id not in (
        state.home_id,
        state.away_id,
    ):
        return replace(state, reason="missing_possession")
    position, reason = _position(situation, same_response_play, state)
    if reason:
        return replace(state, reason=reason)
    down, distance, yards = position
    if type(distance) is int and distance == 0 and situation.get("goal_to_go"):
        distance = yards
    if (
        not _bounded(down, 1, 4)
        or not _bounded(distance, 1, 99)
        or not _bounded(yards, 1, 99)
    ):
        return replace(state, reason="invalid_position")
    snap = situation.get("confirmed_snap_id")
    last = situation.get("last_play_id")
    if not snap and state.drive_id:
        if last:
            snap = f"{state.drive_id}:after:{last}"
        elif situation.get("drive_start"):
            snap = f"{state.drive_id}:start"
    if not snap:
        return replace(state, reason="missing_snap_identity")
    home = state.possession_id == state.home_id
    return replace(
        state,
        offense_home=home,
        down=down,
        distance=distance,
        yards_to_goal=yards,
        spot=100 - yards if home else yards,
        snap_id=f"{state.game_id}:{snap}",
    )


def reduce_game(
    events: Iterable[dict],
    game_id: str,
    *,
    at: datetime | None = None,
    latest_receipt: datetime | None = None,
    feed_reason: str | None = None,
) -> LiveState:
    """Use only visible observations. A health receipt renews age, without changing state."""
    at = _optional_time(at, "state cutoff")
    latest_receipt = _optional_time(latest_receipt, "latest healthy receipt")
    rows = _state_rows(events, game_id, at)
    details = [
        row for row in rows if row["kind"] == "game_state" and not row["tombstone"]
    ]
    schedules = [row for row in rows if row["kind"] == "game" and not row["tombstone"]]
    if not details and not schedules:
        return LiveState(game_id=game_id, reason="unknown_game")
    observation = (details or schedules)[-1]
    if (
        schedules
        and _known_at(schedules[-1]) > _known_at(observation)
        and (
            schedules[-1]["payload"].get("lifecycle")
            in {"final", "postponed", "cancelled", "halftime", "suspended"}
        )
    ):
        observation = schedules[-1]
    data = observation["payload"]
    known_at, seq = _known_at(observation)
    lifecycle = data.get("lifecycle")
    received_at = _optional_time(observation.get("received_at"), "state receipt")
    if latest_receipt and (at is None or latest_receipt <= at):
        received_at = max(latest_receipt, received_at or latest_receipt)
    play_rows = {
        row["entity_key"].split(":", 1)[-1]: row
        for row in rows
        if row["kind"] == "play"
    }
    last, last_seq = _last_play(data, play_rows)
    embedded = data.get("last_play")
    situation = data.get("situation") or {}
    period = data.get("period")
    clock = data.get("clock")
    state = LiveState(
        game_id=game_id,
        lifecycle=lifecycle,
        home_id=data.get("home_id"),
        away_id=data.get("away_id"),
        home_team=data.get("home_team"),
        away_team=data.get("away_team"),
        season=data.get("season"),
        kickoff=_optional_time(data.get("kickoff"), "scheduled kickoff"),
        forecast_eligible=data.get("forecast_eligible") is True,
        neutral_site=data.get("neutral_site"),
        home_score=data.get("home_score"),
        away_score=data.get("away_score"),
        period=period,
        clock=clock,
        seconds_remaining=_remaining(period, clock),
        possession_id=situation.get("possession_id"),
        drive_id=situation.get("drive_id"),
        known_at=known_at,
        seq=seq,
        parent_seqs=(seq, last_seq)
        if embedded and last_seq is not None and last_seq < seq
        else (seq,),
        last_play=last,
        received_at=received_at,
        published_at=_optional_time(
            observation.get("published_at"), "source publication"
        ),
    )
    if lifecycle not in {"active", "scheduled"}:
        return replace(state, reason=lifecycle or "missing_lifecycle")
    if not state.forecast_eligible:
        return replace(state, reason="unverified_fbs_participants")
    if lifecycle == "scheduled":
        reason = feed_reason or (
            "awaiting_live_state"
            if at and state.kickoff and at >= state.kickoff
            else None
        )
        return replace(state, reason=reason)
    if not details:
        return replace(state, reason=feed_reason or "missing_summary")
    state = _active_state(state, situation, embedded if last is not None else None)
    if state.reason == "overtime":
        return state
    if feed_reason:
        return replace(state, reason=feed_reason)
    if (
        at is not None
        and received_at is not None
        and at - received_at > timedelta(seconds=15)
    ):
        return replace(state, reason="stale_response")
    return state
