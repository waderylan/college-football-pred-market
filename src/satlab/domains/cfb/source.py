"""Import projected football records from local files.

Normalized schedules without a receipt column attest availability at ready_at.
The archive contains final scores, so plays enter replay once the completed
result and the play itself are ready. Results with missing receipts use an
explicit reconstruction delay from the latest supplied kickoff.
"""

from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

from satlab.core.contracts import ContractError
from satlab.core.store import canonical_json, key_string, timestamp, write_snapshot
from satlab.domains.cfb.drives import DRIVE_FIELDS, build_drive_facts
from satlab.domains.cfb.identity import ALIAS_FIELDS, AliasIndex

SCHEDULE_SOURCE = "cfb.schedule"
OUTCOME_SOURCE = "cfb.outcomes"
PLAY_SOURCE = "cfb.plays"
IMPORT_SOURCE = "cfb.import"
PROVIDER = "sportsdataverse"
PARSER_VERSION = "cfb.1"
PLAY_FIELDS = {
    "game_id",
    "game_play_number",
    "homeTeamId",
    "awayTeamId",
    "homeFinalScore",
    "awayFinalScore",
    "period",
    "wallclock",
}
PLAY_OPTIONAL = DRIVE_FIELDS | {
    "provider",
    "reverse_participants",
    "received_at",
    "ready_at",
    "published_at",
}
SCHEDULE_FIELDS = {
    "game_id",
    "revision",
    "ready_at",
    "kickoff_at",
    "home_id",
    "away_id",
    "home_division",
    "away_division",
    "neutral",
    "status",
}
STATUSES = {
    "scheduled": "scheduled",
    "postponed": "scheduled",
    "in_progress": "scheduled",
    "completed": "completed",
    "final": "completed",
    "canceled": "canceled",
    "cancelled": "canceled",
}


def _read(path: Path, kind: str, required: set[str]) -> list[dict]:
    try:
        frame = (
            pl.read_parquet(path, glob=False)
            if kind == "plays"
            else pl.read_csv(path, infer_schema=False, glob=False)
        )
    except OSError as exc:
        raise ContractError("read_failed", kind, 4) from exc
    except pl.exceptions.PolarsError as exc:
        raise ContractError("invalid_input_file", kind) from exc
    missing = required - set(frame.columns)
    if missing:
        raise ContractError("missing_columns", f"{kind}.{min(missing)}")
    if kind == "plays":
        frame = frame.select(sorted((required | PLAY_OPTIONAL) & set(frame.columns)))
    return frame.to_dicts()


def _raw_id(value, key: str) -> str:
    return key_string(str(value) if type(value) is int else value, key)


def _integer(value, code: str, key: str) -> int:
    if type(value) is not int:
        if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
            raise ContractError(code, key)
        try:
            value = int(value)
        except ValueError as exc:
            raise ContractError(code, key) from exc
    if not 0 <= value < 2**64:
        raise ContractError(code, key)
    return value


def _boolean(value, key: str) -> bool:
    text = str(value).lower()
    if text in ("true", "1"):
        return True
    if text in ("false", "0"):
        return False
    raise ContractError("invalid_boolean", key)


def _provider(row: dict) -> str:
    return key_string(row.get("provider") or PROVIDER, "provider")


def _status(row, default, key):
    value = STATUSES.get((row.get("status") or default).lower())
    if value is None:
        raise ContractError("invalid_status", key)
    return value


def _provenance(row: dict) -> str:
    value = row.get("provenance") or "observed"
    if value not in ("observed", "synthetic"):
        raise ContractError("invalid_provenance", str(value))
    return value


def _visibility(fact: dict) -> datetime:
    return max(
        timestamp(fact[field], field)
        for field in ("ready_at", "published_at", "assumed_available_at")
        if fact.get(field) is not None
    )


def _clock(row: dict, key: str, *, normalized_schedule=False) -> dict:
    ready = row.get("ready_at")
    received = row.get("received_at", ready if normalized_schedule else None)
    if not received:
        raise ContractError("missing_receipt", key)
    if not ready:
        raise ContractError("missing_ready", key)
    if timestamp(ready, f"{key}.ready_at") < timestamp(received, f"{key}.received_at"):
        raise ContractError("invalid_availability", key)
    published = row.get("published_at") or None
    if published is not None:
        timestamp(published, f"{key}.published_at")
    return {"received_at": received, "ready_at": ready, "published_at": published}


def _teams(aliases, provider, raw_home, raw_away, at, key) -> tuple[str, str]:
    home = aliases.resolve(provider, _raw_id(raw_home, f"{key}.home_id"), at)
    away = aliases.resolve(provider, _raw_id(raw_away, f"{key}.away_id"), at)
    if home == away:
        raise ContractError("duplicate_participant", key)
    return home, away


def _division(value) -> str | None:
    text = (value or "").strip().upper()
    return (
        None if text in ("", "UNKNOWN", "NA", "N/A", "NULL", "UNCLASSIFIED") else text
    )


def _deduplicate(facts, counts, kind) -> list[dict]:
    by_key = {}
    for fact in facts:
        key = (fact["key"], fact["revision"])
        previous = by_key.setdefault(key, fact)
        if previous != fact:
            raise ContractError("revision_conflict", f"{kind}/{key[0]}/{key[1]}", 4)
        if previous is not fact:
            counts[f"duplicate_{kind}"] += 1
    return list(by_key.values())


def _schedule(rows, aliases, counts) -> list[dict]:
    facts = []
    for row in rows:
        game = _raw_id(row["game_id"], "schedule.game_id")
        key = f"schedule/{game}"
        kickoff = timestamp(row["kickoff_at"], f"{key}.kickoff_at")
        provider = _provider(row)
        payload = {
            "kickoff_at": row["kickoff_at"],
            "home_division": _division(row["home_division"]),
            "away_division": _division(row["away_division"]),
            "neutral": _boolean(row["neutral"], f"{key}.neutral"),
            "status": _status(row, "", key),
            "provider": provider,
            "raw_home_id": row["home_id"],
            "raw_away_id": row["away_id"],
        }
        try:
            payload["home_id"], payload["away_id"] = _teams(
                aliases,
                provider,
                row["home_id"],
                row["away_id"],
                kickoff,
                key,
            )
        except ContractError as exc:
            counts[exc.code] += 1
            payload = None
        facts.append(
            dict(
                source=SCHEDULE_SOURCE,
                key=game,
                revision=_integer(row["revision"], "invalid_revision", key),
                event_at=row["kickoff_at"],
                provenance=_provenance(row),
                payload=payload,
                **_clock(row, key, normalized_schedule=True),
            )
        )
    return _deduplicate(facts, counts, "schedule")


def _play_inputs(rows, schedules, counts):
    by_identity = defaultdict(Counter)
    original_rows = {}
    conflicts = set()
    for row in rows:
        try:
            game = _raw_id(row["game_id"], "play.game_id")
            number = _integer(row["game_play_number"], "missing_play_field", game)
        except ContractError:
            counts["missing_play_field"] += 1
            continue
        if game not in schedules:
            counts["missing_schedule"] += 1
            continue
        key = (game, _provider(row), number)
        try:
            data = canonical_json(row)
        except (TypeError, ValueError):
            counts["invalid_play_value"] += 1
            conflicts.add(game)
            continue
        by_identity[key][data] += 1
        original_rows[key, data] = row
    plays = defaultdict(list)
    for key, versions in sorted(by_identity.items()):
        game = key[0]
        duplicates = sum(versions.values()) - len(versions)
        if duplicates:
            counts["duplicate_play"] += duplicates
        if len(versions) > 1:
            counts["conflicting_play"] += 1
            conflicts.add(game)
        else:
            plays[game].append(original_rows[key, next(iter(versions))])
    return plays, conflicts


def _verified_teams(row, aliases, raw_home, raw_away, schedule, at, key):
    actual = _teams(aliases, _provider(row), raw_home, raw_away, at, key)
    expected = schedule["home_id"], schedule["away_id"]
    reverse = _boolean(
        row.get("reverse_participants") or False, f"{key}.reverse_participants"
    )
    if reverse:
        actual = actual[::-1]
    if actual != expected:
        code = (
            "reversed_participants"
            if actual == expected[::-1]
            else "participant_mismatch"
        )
        raise ContractError(code, key)
    return reverse


def _scores(home, away, key):
    if home in (None, "") and away in (None, ""):
        return None
    if type(home) is float and home.is_integer():
        home = int(home)
    if type(away) is float and away.is_integer():
        away = int(away)
    return (
        _integer(home, "invalid_final", f"{key}.home_score"),
        _integer(away, "invalid_final", f"{key}.away_score"),
    )


def _parse_plays(rows, outcome, aliases, schedule, counts):
    archive, pairs, invalid = [], set(), False
    for row in rows:
        game = outcome["key"]
        number = _integer(row["game_play_number"], "missing_play_field", game)
        provider = _provider(row)
        key = f"{provider}/{game}/{number}"
        if any(
            row[name] in (None, "")
            for name in ("homeTeamId", "awayTeamId", "period", "wallclock")
        ):
            counts["missing_play_field"] += 1
            invalid = True
            continue
        try:
            at = timestamp(row["wallclock"], f"{key}.wallclock")
            period = _integer(row["period"], "invalid_period", key)
            reverse = _verified_teams(
                row,
                aliases,
                row["homeTeamId"],
                row["awayTeamId"],
                schedule,
                at,
                key,
            )
            pair = _scores(row["homeFinalScore"], row["awayFinalScore"], key)
            availability = {
                field: outcome[field]
                for field in (
                    "received_at",
                    "ready_at",
                    "published_at",
                    "assumed_available_at",
                )
                if field in outcome
            }
            if row.get("received_at") or row.get("ready_at"):
                play_clock = _clock(row, key)
                archive_ready = max(_visibility(outcome), _visibility(play_clock))
                if outcome["provenance"] == "reconstructed":
                    availability["assumed_available_at"] = archive_ready
                else:
                    availability["received_at"] = play_clock["received_at"]
                    availability["ready_at"] = archive_ready
            if at > _visibility(availability):
                raise ContractError("early_outcome", game)
        except ContractError as exc:
            counts[exc.code] += 1
            invalid = True
            continue
        if pair is not None:
            pairs.add(pair[::-1] if reverse else pair)
        archive.append(
            dict(
                source=PLAY_SOURCE,
                key=canonical_json([provider, game, number]),
                revision=outcome["revision"],
                event_at=row["wallclock"],
                payload={
                    "game_id": game,
                    "play_number": number,
                    "period": period,
                    "home_id": schedule["home_id"],
                    "away_id": schedule["away_id"],
                    "raw": row,
                },
                provenance=outcome["provenance"],
                **availability,
            )
        )
    return archive, pairs, invalid


def _outcome_clock(row, schedules, delay, key):
    if row.get("received_at") or delay is None:
        return _provenance(row), _clock(row, key)
    latest = max(schedules, key=lambda fact: fact["revision"])
    kickoff = timestamp(latest["event_at"], f"{key}.kickoff_at")
    try:
        assumed = kickoff + delay
    except OverflowError as exc:
        raise ContractError("invalid_delay", key) from exc
    bounds = [assumed, _visibility(latest)]
    for field in ("published_at", "ready_at"):
        if row.get(field):
            bounds.append(timestamp(row[field], f"{key}.{field}"))
    return "reconstructed", {
        "assumed_available_at": max(bounds),
        "published_at": row.get("published_at") or None,
    }


def _outcomes(rows, schedules, plays, conflicted, aliases, counts, delay):
    outcomes, archive = [], []
    for row in rows:
        game = _raw_id(row["game_id"], "outcome.game_id")
        key = f"outcome/{game}"
        if game not in schedules:
            counts["missing_schedule"] += 1
            continue
        if _status(row, "final", key) != "completed" or game in conflicted:
            continue
        revision = _integer(row.get("revision") or "0", "invalid_revision", key)
        try:
            provenance, clock = _outcome_clock(row, schedules[game], delay, key)
        except ContractError as exc:
            counts[exc.code] += 1
            continue
        at = _visibility(clock)
        scheduled = max(
            (item for item in schedules[game] if _visibility(item) <= at),
            key=lambda fact: fact["revision"],
            default=None,
        )
        if scheduled is None or scheduled["payload"] is None:
            counts["missing_schedule"] += 1
            continue
        schedule = scheduled["payload"]
        if schedule["status"] == "canceled":
            counts["outcome_for_canceled"] += 1
            continue
        kickoff = timestamp(scheduled["event_at"], f"{key}.kickoff_at")
        event = row.get("event_at") or scheduled["event_at"]
        if timestamp(event, f"{key}.event_at") > at or kickoff > at:
            counts["early_outcome"] += 1
            continue
        fact = dict(
            source=OUTCOME_SOURCE,
            key=game,
            revision=revision,
            event_at=event,
            provenance=provenance,
            **clock,
        )
        play_rows = plays.get(game, ())
        if not play_rows:
            counts["missing_plays"] += 1
        parsed, pairs, invalid = _parse_plays(
            play_rows, fact, aliases, schedule, counts
        )
        if invalid:
            continue
        try:
            supplied = _scores(row.get("home_score"), row.get("away_score"), key)
            if row.get("home_id") or row.get("away_id"):
                reverse = _verified_teams(
                    row,
                    aliases,
                    row.get("home_id"),
                    row.get("away_id"),
                    schedule,
                    kickoff,
                    key,
                )
                if reverse and supplied is not None:
                    supplied = supplied[::-1]
        except ContractError as exc:
            counts[exc.code] += 1
            continue
        if supplied is not None:
            pairs.add(supplied)
        if len(pairs) > 1:
            counts["conflicting_final"] += 1
            continue
        if not pairs or (not play_rows and provenance != "reconstructed"):
            counts["missing_final"] += 1
            continue
        home_score, away_score = pairs.pop()
        # The final pair is derived from the play source. Respect any later play
        # receipt or processing bound before making that pair available.
        if parsed:
            latest_play = max(parsed, key=_visibility)
            if _visibility(latest_play) > at:
                field = (
                    "assumed_available_at"
                    if provenance == "reconstructed"
                    else "ready_at"
                )
                fact[field] = _visibility(latest_play)
        fact["payload"] = {
            "home_id": schedule["home_id"],
            "away_id": schedule["away_id"],
            "home_score": home_score,
            "away_score": away_score,
            "schedule_revision": scheduled["revision"],
        }
        outcomes.append(fact)
        archive.extend(parsed)
    return _deduplicate(outcomes, counts, "outcome"), _deduplicate(
        archive, counts, "archive"
    )


def import_cfb(
    home: Path,
    *,
    plays: Path,
    schedule: Path,
    outcomes: Path,
    aliases: Path,
    reconstructed: bool = False,
    delay_minutes: int | None = None,
) -> dict:
    """Import local files. Reconstruction delay is measured from scheduled kickoff."""
    if reconstructed != (delay_minutes is not None):
        raise ContractError("invalid_reconstruction", "delay_minutes")
    delay = None
    if delay_minutes is not None:
        if type(delay_minutes) is not int or delay_minutes <= 0:
            raise ContractError("invalid_delay", "delay_minutes")
        try:
            delay = timedelta(minutes=delay_minutes)
        except OverflowError as exc:
            raise ContractError("invalid_delay", "delay_minutes") from exc
    counts = Counter()
    alias_index = AliasIndex(_read(aliases, "aliases", ALIAS_FIELDS))
    schedule_facts = _schedule(
        _read(schedule, "schedule", SCHEDULE_FIELDS), alias_index, counts
    )
    by_game = defaultdict(list)
    for fact in schedule_facts:
        by_game[fact["key"]].append(fact)
    play_rows, conflicts = _play_inputs(
        _read(plays, "plays", PLAY_FIELDS), by_game, counts
    )
    outcome_facts, play_facts = _outcomes(
        _read(outcomes, "outcomes", {"game_id"}),
        by_game,
        play_rows,
        conflicts,
        alias_index,
        counts,
        delay,
    )
    drive_facts, drive_exclusions = build_drive_facts(
        play_facts, outcome_facts, schedule_facts
    )
    report_time = datetime(1970, 1, 1, tzinfo=UTC)
    report = {
        "exclusions": dict(counts),
        "reconstruction_delay_minutes": delay_minutes,
    }
    if drive_exclusions:
        report["drive_exclusions"] = drive_exclusions
    report_fact = {
        "source": IMPORT_SOURCE,
        "key": "summary",
        "revision": 0,
        "payload": report,
        "event_at": report_time,
        "received_at": report_time,
        "ready_at": report_time,
        "provenance": "synthetic",
    }
    snapshot = write_snapshot(
        home,
        [*schedule_facts, *outcome_facts, *play_facts, *drive_facts, report_fact],
        parser_version=PARSER_VERSION,
    )
    return {
        "snapshot_id": snapshot.snapshot_id,
        **report,
        "provenance": snapshot.manifest["provenance"],
    }
