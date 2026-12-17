"""Translate ESPN college football requests and packets into recorder events."""

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from urllib.parse import urlencode
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from satlab.core.contracts import ContractError
from satlab.core.journal import Event
from satlab.core.store import timestamp

BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/football/college-football"
SOURCE = "espn"
PARSER_VERSION = "espn-cfb-1"
_ID = re.compile(r"[0-9]{1,32}")
_INTEGER = re.compile(r"-?[0-9]{1,10}")
_DIVISION_GROUP = {"80": "FBS", "81": "FCS"}
# ESPN's conference_parent_id in the SportsDataverse team archives for these seasons.
_VERIFIED_FBS_CONFERENCES = frozenset(
    {"1", "4", "5", "8", "9", "12", "15", "17", "18", "37", "151"}
)
_VERIFIED_CONFERENCE_SEASONS = range(2024, 2027)


@dataclass(frozen=True)
class EspnRequest:
    url: str
    group: int | None = None
    utc_date: date | None = None
    local_date: date | None = None
    timezone: str = "America/Denver"
    limit: int = 200


@dataclass(frozen=True)
class Game:
    game_id: str
    home_id: str
    away_id: str
    home_team: str
    away_team: str
    kickoff: datetime
    season: int
    lifecycle: str
    home_score: int | None = None
    away_score: int | None = None
    period: int | None = None
    clock: str | None = None
    home_division: str | None = None
    away_division: str | None = None

    @property
    def forecast_eligible(self) -> bool:
        return self.home_division == self.away_division == "FBS"


@dataclass(frozen=True)
class Summary:
    game: Game
    plays: tuple[Event, ...]
    complete: bool
    removed: frozenset[str]
    situation: dict


def _zone(name):
    try:
        return ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ContractError("invalid_timezone", name) from exc


def scoreboard_requests(
    local_date: date, timezone: str = "America/Denver", limit: int = 200
) -> tuple[EspnRequest, ...]:
    if type(limit) is not int or not 1 <= limit <= 200:
        raise ContractError("invalid_scoreboard_limit", str(limit))
    zone = _zone(timezone)
    start = datetime.combine(local_date, time.min, zone).astimezone(UTC)
    end = datetime.combine(local_date + timedelta(days=1), time.min, zone).astimezone(
        UTC
    )
    dates = sorted({local_date, start.date(), (end - timedelta(microseconds=1)).date()})
    return tuple(
        EspnRequest(
            f"{BASE_URL}/scoreboard?"
            + urlencode(
                {"dates": utc_date.strftime("%Y%m%d"), "groups": group, "limit": limit}
            ),
            group,
            utc_date,
            local_date,
            timezone,
            limit,
        )
        for utc_date in dates
        for group in (80, 81)
    )


def summary_request(game: Game) -> EspnRequest:
    return EspnRequest(f"{BASE_URL}/summary?event={_id(game.game_id, 'game ID')}")


def _object(value, field):
    if not isinstance(value, dict):
        raise ContractError("malformed_espn", field)
    return value


def _objects(value, field):
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ContractError("malformed_espn", field)
    return value


def _id(value, field):
    if type(value) is int:
        value = str(value)
    if not isinstance(value, str) or not _ID.fullmatch(value) or not value.strip("0"):
        raise ContractError("malformed_espn", field)
    return value


def _integer(value, field, *, minimum=0):
    if isinstance(value, str) and _INTEGER.fullmatch(value):
        value = int(value)
    if value is not None and (type(value) is not int or value < minimum):
        raise ContractError("malformed_espn", field)
    return value


def _text(value, field):
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ContractError("malformed_espn", field)
    return value


def _kickoff(value):
    return timestamp(value, "ESPN kickoff")


def _division(team, season):
    groups = _object(team.get("groups") or {}, "team groups")
    parent = groups.get("parent")
    parent_id = parent.get("id") if isinstance(parent, dict) else parent
    for group in (groups.get("id"), parent_id):
        if str(group) in _DIVISION_GROUP:
            return _DIVISION_GROUP[str(group)]
    if (
        season in _VERIFIED_CONFERENCE_SEASONS
        and str(team.get("conferenceId")) in _VERIFIED_FBS_CONFERENCES
    ):
        return "FBS"
    return None


def _competitors(event, season):
    rows = _objects(event.get("competitors"), "competitors")
    if len(rows) != 2 or {
        row.get("homeAway") for row in rows if isinstance(row.get("homeAway"), str)
    } != {"home", "away"}:
        raise ContractError("malformed_espn", "participant sides")
    participants = {}
    for row in rows:
        team = _object(row.get("team"), "participant team")
        provider_id = _id(team.get("id"), "team ID")
        if "id" in row and _id(row["id"], "participant ID") != provider_id:
            raise ContractError("espn_identity_mismatch", "participant ID")
        name = _text(team.get("displayName") or team.get("name"), "team name")
        participants[row["homeAway"]] = (
            provider_id,
            name,
            _division(team, season),
            _integer(row.get("score"), "score"),
        )
    home, away = participants["home"], participants["away"]
    if home[0] == away[0]:
        raise ContractError("espn_identity_mismatch", "duplicate participant")
    return home, away


def _lifecycle(status):
    dtype = _object(status.get("type"), "status type")
    name = _text(dtype.get("name"), "status name") or ""
    state = dtype.get("state")
    special = {
        "STATUS_HALFTIME": "halftime",
        "STATUS_POSTPONED": "postponed",
        "STATUS_CANCELED": "cancelled",
        "STATUS_CANCELLED": "cancelled",
        "STATUS_DELAYED": "delayed",
        "STATUS_SUSPENDED": "suspended",
    }
    if name in special:
        return special[name]
    if (
        name.startswith("STATUS_FINAL")
        or dtype.get("completed") is True
        or state == "post"
    ):
        return "final"
    if name == "STATUS_IN_PROGRESS" or state == "in":
        return "active"
    if name == "STATUS_SCHEDULED" or state == "pre":
        return "scheduled"
    raise ContractError("malformed_espn", "game lifecycle")


def _parse_game(event, *, fallback: Game | None = None):
    game_id = _id(event.get("id"), "event ID")
    competitions = _objects(event.get("competitions"), "competitions")
    if len(competitions) != 1:
        raise ContractError("malformed_espn", "expected one competition")
    (competition,) = competitions
    if _id(competition.get("id"), "competition ID") != game_id:
        raise ContractError("espn_identity_mismatch", "competition ID")
    kickoff = _kickoff(competition.get("date") or event.get("date"))
    if event.get("date") is not None and _kickoff(event["date"]) != kickoff:
        raise ContractError("espn_identity_mismatch", "kickoff")
    season_data = _object(event.get("season", {}), "season")
    season = _integer(season_data.get("year"), "season year", minimum=1900)
    home, away = _competitors(competition, fallback.season if fallback else season)
    if fallback is not None:
        if (game_id, home[0], away[0], kickoff) != (
            fallback.game_id,
            fallback.home_id,
            fallback.away_id,
            fallback.kickoff,
        ) or (season is not None and season != fallback.season):
            raise ContractError(
                "espn_identity_mismatch",
                "summary game, participants, kickoff or season",
            )
        season = fallback.season
    if season is None:
        raise ContractError("malformed_espn", "missing football season")
    status = _object(competition.get("status") or event.get("status"), "status")
    lifecycle = _lifecycle(status)
    scores_known = lifecycle not in {"scheduled", "postponed", "cancelled"}
    return Game(
        game_id=game_id,
        home_id=home[0],
        away_id=away[0],
        home_team=home[1] or (fallback.home_team if fallback else home[0]),
        away_team=away[1] or (fallback.away_team if fallback else away[0]),
        kickoff=kickoff,
        season=season,
        lifecycle=lifecycle,
        home_score=home[3] if scores_known else None,
        away_score=away[3] if scores_known else None,
        period=_integer(status.get("period"), "period") if scores_known else None,
        clock=_text(status.get("displayClock"), "clock") if scores_known else None,
        home_division=home[2] or (fallback.home_division if fallback else None),
        away_division=away[2] or (fallback.away_division if fallback else None),
    )


def parse_scoreboard(payload, request: EspnRequest) -> tuple[Game, ...]:
    payload = _object(payload, "scoreboard")
    events = _objects(payload.get("events"), "scoreboard events")
    total = _integer(payload.get("count", payload.get("total")), "scoreboard count")
    pages = _integer(payload.get("pageCount"), "scoreboard page count")
    if (
        len(events) >= request.limit
        or (total is not None and total > len(events))
        or (pages is not None and pages > 1)
        or payload.get("hasMore") is True
    ):
        raise ContractError("truncated_scoreboard", request.url)
    zone = _zone(request.timezone)
    games = (_parse_game(event) for event in events)
    return tuple(
        game
        for game in games
        if game.kickoff.astimezone(zone).date() == request.local_date
    )


def reconcile_scoreboards(groups: Iterable[Iterable[Game]]) -> tuple[Game, ...]:
    unique: dict[str, Game] = {}
    divisions: dict[str, set[str]] = {}
    for games in groups:
        for game in games:
            for team, division in (
                (game.home_id, game.home_division),
                (game.away_id, game.away_division),
            ):
                if division is not None:
                    divisions.setdefault(team, set()).add(division)
            old = unique.get(game.game_id)
            if old and (old.home_id, old.away_id, old.kickoff, old.season) != (
                game.home_id,
                game.away_id,
                game.kickoff,
                game.season,
            ):
                raise ContractError("espn_identity_mismatch", game.game_id)
            if (
                old is None
                or game.lifecycle in {"final", "postponed", "cancelled"}
                or (old.lifecycle == "scheduled" and game.lifecycle != "scheduled")
            ):
                unique[game.game_id] = game
    verified = {
        team: next(iter(values))
        for team, values in divisions.items()
        if len(values) == 1
    }
    return tuple(
        replace(
            game,
            home_division=verified.get(game.home_id),
            away_division=verified.get(game.away_id),
        )
        for game in sorted(
            unique.values(), key=lambda game: (game.kickoff, game.game_id)
        )
    )


def _game_payload(game):
    return asdict(game) | {
        "kickoff": game.kickoff.isoformat(),
        "forecast_eligible": game.forecast_eligible,
    }


def game_event(game: Game) -> Event:
    return Event(
        "game",
        game.game_id,
        _game_payload(game),
        game_id=game.game_id,
        event_at=game.kickoff,
    )


def _team_id(value, game, field):
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("id")
    team = _id(value, field)
    if team not in {game.home_id, game.away_id}:
        raise ContractError("espn_identity_mismatch", field)
    return team


def _position(value, game, field):
    if value is None:
        return None
    position = _object(value, field).copy()
    for key in ("down", "distance", "yardLine", "yardsToEndzone"):
        if key in position:
            position[key] = _integer(position[key], f"{field}.{key}", minimum=-100)
    _team_id(position.get("team"), game, f"{field} team")
    return position


def _optional_time(value, field):
    return None if value is None else timestamp(value, field)


def _play_event(row, play_id, game):
    period = _object(row.get("period", {}), "play period")
    clock = _object(row.get("clock", {}), "play clock")
    kind = _object(row.get("type", {}), "play type")
    seq = row.get("sequenceNumber")
    if type(seq) is int:
        seq = str(seq)
    seq = _text(seq, "play sequence")
    payload = {
        "play_id": play_id,
        "game_id": game.game_id,
        "text": _text(row.get("text"), "play text"),
        "play_type": _text(kind.get("text"), "play type text"),
        "play_type_id": kind.get("id"),
        "team_id": _team_id(row.get("team"), game, "play team"),
        "period": _integer(period.get("number"), "play period"),
        "clock": _text(clock.get("displayValue"), "play clock"),
        "start": _position(row.get("start"), game, "play start"),
        "end": _position(row.get("end"), game, "play end"),
        "home_score": _integer(row.get("homeScore"), "play home score"),
        "away_score": _integer(row.get("awayScore"), "play away score"),
        "yards": _integer(row.get("statYardage"), "play yards", minimum=-200),
        "scoring_play": row.get("scoringPlay"),
    }
    return Event(
        "play",
        f"{game.game_id}:{play_id}",
        payload,
        game_id=game.game_id,
        event_at=_optional_time(row.get("wallclock"), "play occurrence"),
        published_at=_optional_time(row.get("publishedAt"), "play publication"),
        upstream_seq=seq,
    )


def parse_summary(payload, game: Game) -> Summary:
    payload = _object(payload, "summary")
    header = _object(payload.get("header"), "summary header")
    normalized = _parse_game(header, fallback=game)
    competition = header["competitions"][0]
    drives = _object(payload.get("drives", {}), "summary drives")
    previous = _objects(drives.get("previous", []), "previous drives")
    current = drives.get("current")
    available_drives = (
        previous if current is None else [*previous, _object(current, "current drive")]
    )
    raw_removals = drives.get("removedPlayIds", [])
    if not isinstance(raw_removals, list):
        raise ContractError("malformed_espn", "removed play IDs")
    removed = {_id(value, "removed play ID") for value in raw_removals}
    plays = {}
    for drive in available_drives:
        _team_id(drive.get("team"), normalized, "drive team")
        for row in _objects(drive.get("plays", []), "drive plays"):
            play_id = _id(row.get("id"), "play ID")
            if row.get("removed") is True:
                removed.add(play_id)
            else:
                # The current drive can repeat a completed drive with revised content.
                plays[play_id] = _play_event(row, play_id, normalized)
    situation = _object(
        payload.get("situation") or competition.get("situation") or {}, "game situation"
    )
    possession = situation.get("possession")
    if possession is None and current:
        possession = current.get("team")
    state = {
        "possession_id": _team_id(possession, normalized, "possession team"),
        "down": _integer(situation.get("down"), "current down", minimum=-1),
        "distance": _integer(situation.get("distance"), "current distance", minimum=-1),
        "yard_line": _integer(
            situation.get("yardLine"), "current yard line", minimum=-1
        ),
    }
    # ESPN windows with no explicit completeness evidence cannot remove a play by omission.
    complete = (
        drives.get("complete") is True
        and "previous" in drives
        and all("plays" in drive for drive in available_drives)
    )
    return Summary(
        normalized,
        tuple(event for play_id, event in plays.items() if play_id not in removed),
        complete,
        frozenset(removed),
        state,
    )


def summary_events(
    summary: Summary, previous: dict[str, int] | None = None
) -> tuple[tuple[Event, ...], dict[str, int]]:
    """Return normalized events and the per-game cursor to commit with this packet."""
    game = summary.game
    state = Event(
        "game_state",
        game.game_id,
        _game_payload(game) | {"situation": summary.situation},
        game_id=game.game_id,
    )
    events = [state, *summary.plays]
    present = {play.payload["play_id"] for play in summary.plays}
    history = dict.fromkeys(present, 0)
    history_before = (previous or {}) | dict.fromkeys(
        summary.removed - (previous or {}).keys(), 0
    )
    for play_id, misses in sorted(history_before.items()):
        if play_id in present:
            continue
        misses += int(summary.complete)
        if play_id in summary.removed or misses >= 2:
            events.append(
                Event(
                    "play",
                    f"{game.game_id}:{play_id}",
                    None,
                    game_id=game.game_id,
                    tombstone=True,
                )
            )
        else:
            history[play_id] = misses
    return tuple(events), history
