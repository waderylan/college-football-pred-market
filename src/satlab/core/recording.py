"""Receipt-time scheduling for bounded local recording sessions."""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from random import Random
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

from satlab.core.contracts import ContractError
from satlab.core.journal import Issue, Journal, Packet

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_HOSTS = {
    "site.api.espn.com",
    "external-api.kalshi.com",
    "gamma-api.polymarket.com",
    "clob.polymarket.com",
}


@dataclass(frozen=True)
class Settings:
    timezone: str = "America/Denver"
    poll_seconds: int = 5
    discovery_seconds: int = 60
    concurrency: int = 4
    timeout_seconds: int = 10
    response_bytes: int = 4_194_304
    disk_bytes: int = 1_073_741_824
    game_ids: tuple[str, ...] = ()
    espn: bool = True
    kalshi: bool = False
    polymarket: bool = False
    retain_espn: bool = False
    espn_permission: str = ""
    market_mappings: tuple[dict, ...] = ()
    team_crosswalk: dict | None = None
    market_tolerance_minutes: int = 30
    # Stop this long after every tracked game is final, even with markets on.
    stop_after_final_minutes: int | None = None

    @classmethod
    def load(cls, path):
        data = yaml.safe_load(Path(path).read_text(encoding="utf8"))
        if not isinstance(data, dict) or set(data) - cls.__dataclass_fields__.keys():
            raise ContractError("invalid_recording_config", "fields")
        if "game_ids" in data:
            if not isinstance(data["game_ids"], list):
                raise ContractError("invalid_recording_config", "game_ids")
            data["game_ids"] = tuple(data["game_ids"])
        if "market_mappings" in data:
            if not isinstance(data["market_mappings"], list):
                raise ContractError("invalid_recording_config", "market_mappings")
            data["market_mappings"] = tuple(data["market_mappings"])
        return cls(**data)

    def __post_init__(self):
        try:
            ZoneInfo(self.timezone)
        except (TypeError, ValueError, ZoneInfoNotFoundError) as exc:
            raise ContractError("invalid_recording_config", "timezone") from exc
        for field, lo, hi in (
            ("poll_seconds", 5, 300),
            ("discovery_seconds", 30, 3600),
            ("concurrency", 1, 4),
            ("timeout_seconds", 1, 30),
            ("response_bytes", 1024, 16_777_216),
            ("disk_bytes", 1024, 10_737_418_240),
            ("market_tolerance_minutes", 0, 180),
        ) + (
            (("stop_after_final_minutes", 0, 240),)
            if self.stop_after_final_minutes is not None
            else ()
        ):
            value = getattr(self, field)
            if type(value) is not int or not lo <= value <= hi:
                raise ContractError("invalid_recording_config", field)
        for name in ("espn", "kalshi", "polymarket", "retain_espn"):
            if type(getattr(self, name)) is not bool:
                raise ContractError("invalid_recording_config", name)
        if not self.espn or not all(
            isinstance(g, str) and g.isascii() and g.isdecimal() for g in self.game_ids
        ):
            raise ContractError("invalid_recording_config", "espn or game_ids")
        if not isinstance(self.espn_permission, str) or len(self.espn_permission) > 500:
            raise ContractError("invalid_recording_config", "espn_permission")
        if any(not isinstance(item, dict) for item in self.market_mappings):
            raise ContractError("invalid_recording_config", "market_mappings")
        if self.team_crosswalk is not None and not isinstance(
            self.team_crosswalk, dict
        ):
            raise ContractError("invalid_recording_config", "team_crosswalk")


def utc_now():
    return datetime.now(UTC)


def recording_id(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ContractError("invalid_recording_id", "id")
    return value


def offline():
    return os.environ.get("SATLAB_OFFLINE") == "1"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class FeedFailure(Exception):
    def __init__(self, reason, retry_after=0):
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after


def http_get(url, settings):
    if offline():
        raise FeedFailure("offline")
    endpoint = urlsplit(url)
    if endpoint.scheme != "https" or endpoint.netloc not in _HOSTS:
        raise FeedFailure("disallowed_endpoint")
    opener = build_opener(_NoRedirect())
    try:
        request = Request(url, headers={"Accept": "application/json"})
        with opener.open(request, timeout=settings.timeout_seconds) as response:
            body = response.read(settings.response_bytes + 1)
    except HTTPError as exc:
        retry = exc.headers.get("Retry-After", "")
        if retry.isdecimal():
            retry_after = int(retry)
        else:
            from email.utils import parsedate_to_datetime

            try:
                retry_after = max(
                    0, int((parsedate_to_datetime(retry) - utc_now()).total_seconds())
                )
            except (ValueError, TypeError, OverflowError):
                retry_after = 0
        raise FeedFailure(
            "rate_limited" if exc.code == 429 else "http_error", retry_after
        ) from exc
    except (TimeoutError, URLError, OSError) as exc:
        underlying = getattr(exc, "reason", exc)
        reason = (
            "timeout" if isinstance(underlying, TimeoutError) else "transport_failure"
        )
        raise FeedFailure(reason) from exc
    if len(body) > settings.response_bytes:
        raise FeedFailure("oversized_response")
    return body


class Recorder:
    """One writer, a replaceable transport and a replaceable monotonic clock."""

    def __init__(
        self,
        home,
        key,
        settings,
        *,
        fetch=http_get,
        now=utc_now,
        monotonic=time.monotonic,
        sleep=time.sleep,
        kalshi_trade_min_ts=None,
    ):
        self.journal = Journal(home, recording_id(key))
        self.settings = settings
        self.fetch = fetch
        self.now = now
        self.monotonic = monotonic
        self.sleep = sleep
        self.kalshi_trade_min_ts = kalshi_trade_min_ts
        self._next = {}
        self._failures = {}
        self._random = Random(key)
        self._disk_full = False
        self._disk_bytes = 0

    def _packet(
        self,
        request_key,
        raw,
        received,
        status,
        *,
        source="espn",
        provenance="observed",
        connection_id=None,
    ):
        return Packet(
            source=source,
            request_id=request_key,
            raw=raw,
            received_at=received,
            ready_at=self.now(),
            status=status,
            retain_raw=self.settings.retain_espn and source == "espn",
            provenance=provenance,
            rights=self.settings.espn_permission
            if source == "espn" and provenance == "observed"
            else None,
            connection_id=connection_id,
        )

    def _commit(
        self,
        writer,
        request_key,
        raw,
        received,
        events=(),
        *,
        issue=None,
        issues=(),
        cursor=None,
        source="espn",
        provenance="observed",
        connection_id=None,
    ):
        if raw is not None and self._disk_bytes + len(raw) > self.settings.disk_bytes:
            self._disk_full = True
            issue, raw, events, cursor = "disk_budget", None, (), None
        if raw is not None:
            self._disk_bytes += len(raw)
        packet = self._packet(
            request_key,
            raw,
            received,
            issue or "ok",
            source=source,
            provenance=provenance,
            connection_id=connection_id,
        )
        return writer.record(
            packet,
            events,
            (*issues, Issue(issue, detail=request_key)) if issue else issues,
            cursor,
        )

    def _fetch(self, key, url):
        try:
            raw = self.fetch(url, self.settings)
            received = self.now()
        except FeedFailure as exc:
            return key, None, self.now(), exc
        if not isinstance(raw, bytes) or len(raw) > self.settings.response_bytes:
            return key, None, received, FeedFailure("oversized_response")
        return key, raw, received, None

    def _failure(self, writer, key, failure, received, raw=None):
        attempts = self._failures.get(key, 0) + 1
        self._failures[key] = attempts
        self._next[key] = self.monotonic() + max(
            failure.retry_after, min(120, 2 ** min(7, attempts)) + self._random.random()
        )
        self._commit(writer, key, raw, received, issue=failure.reason)

    def run(self, slate, *, max_cycles=None, on_cycle=None):
        from satlab.domains.cfb import espn

        if offline() and self.fetch is http_get:
            raise ContractError("recording_offline", self.journal.status()["id"])
        if self.fetch is http_get and not self.settings.espn_permission.strip():
            raise ContractError("recording_source_permission_missing", "espn")
        config = asdict(self.settings) | {"date": slate.isoformat()}
        boards = espn.scoreboard_requests(slate, self.settings.timezone)
        descriptors = {
            "scoreboard-" + str(i): request for i, request in enumerate(boards)
        }
        games, listed = {}, {}
        histories = {}
        final_polls = {}
        lifecycle = {}
        finished_at = None
        cycles = 0
        status = self.journal.status()
        self._disk_bytes = status.get("bytes", 0)
        with ExitStack() as stack:
            writer = stack.enter_context(self.journal.writer(config))
            workers = stack.enter_context(
                ThreadPoolExecutor(max_workers=self.settings.concurrency)
            )
            if self.settings.kalshi or self.settings.polymarket:
                from satlab.markets.feeds import close_market

                stack.callback(close_market, self, writer)
            while not writer.should_stop() and not self._disk_full:
                tick = self.monotonic()
                active = {}
                if self.settings.kalshi or self.settings.polymarket:
                    self._market_step(writer, games, tick)
                for key, game in games.items():
                    if (
                        self.settings.game_ids
                        and game.game_id not in self.settings.game_ids
                    ):
                        continue
                    state = lifecycle.get(key, game.lifecycle)
                    if (
                        state in ("cancelled", "postponed")
                        or final_polls.get(key, 0) >= 2
                    ):
                        continue
                    if state == "scheduled" and game.kickoff > self.now() + timedelta(
                        minutes=30
                    ):
                        continue
                    active[key] = espn.summary_request(game)
                requests = active | descriptors
                due = sorted(
                    (key for key in requests if self._next.get(key, 0) <= tick),
                    key=lambda key: (self._next.get(key, 0), key not in active, key),
                )
                for key, raw, received, problem in workers.map(
                    lambda key, current=requests: self._fetch(key, current[key].url),
                    due[: self.settings.concurrency],
                ):
                    if problem:
                        self._failure(writer, key, problem, received)
                        continue
                    try:
                        payload = json.loads(raw)
                        if key in active:
                            game = games[key]
                            summary = espn.parse_summary(payload, game)
                            history = histories.get(key)
                            if history is None:
                                persisted = writer.cursor("espn")
                                history = (persisted or {}).get("history", {}).get(key)
                            events, updated = espn.summary_events(summary, history)
                            prior = (writer.cursor("espn") or {}).get("history", {})
                            self._commit(
                                writer,
                                key,
                                raw,
                                received,
                                events,
                                cursor={"history": prior | {key: updated}},
                            )
                            if not self._disk_full:
                                histories[key] = updated
                                lifecycle[key] = summary.game.lifecycle
                            delay = self.settings.poll_seconds
                            if summary.game.lifecycle in ("scheduled", "pregame"):
                                delay = self.settings.discovery_seconds
                            if summary.game.lifecycle == "final":
                                final_polls[key] = final_polls.get(key, 0) + 1
                                delay = 60 if final_polls[key] == 1 else 300
                        else:
                            batch = espn.parse_scoreboard(payload, descriptors[key])
                            proposed = listed | {key: batch}
                            found = espn.reconcile_scoreboards(proposed.values())
                            events = [espn.game_event(game) for game in found]
                            self._commit(writer, key, raw, received, events)
                            listed = proposed
                            games.update({game.game_id: game for game in found})
                            delay = self.settings.discovery_seconds
                    except (ContractError, ValueError, TypeError, KeyError) as exc:
                        reason = (
                            exc.code
                            if isinstance(exc, ContractError)
                            else "malformed_provider"
                        )
                        self._failure(writer, key, FeedFailure(reason), received, raw)
                        continue
                    self._next[key] = self.monotonic() + delay
                    self._failures.pop(key, None)
                cycles += 1
                if on_cycle is not None and not on_cycle():
                    break
                if max_cycles is not None and cycles >= max_cycles:
                    break
                finished = (
                    listed.keys() == descriptors.keys()
                    and games
                    and all(
                        lifecycle.get(key, game.lifecycle) in ("postponed", "cancelled")
                        or final_polls.get(key, 0) >= 2
                        for key, game in games.items()
                        if not self.settings.game_ids or key in self.settings.game_ids
                    )
                )
                markets = self.settings.kalshi or self.settings.polymarket
                linger = self.settings.stop_after_final_minutes
                if finished and finished_at is None:
                    finished_at = self.now()
                if finished and (
                    not markets
                    or (
                        linger is not None
                        and self.now() - finished_at >= timedelta(minutes=linger)
                    )
                ):
                    break
                self.sleep(0.25)
        return self.journal.status()

    def _market_step(self, writer, games, tick):
        from satlab.markets.feeds import market_step

        market_step(self, writer, games, tick)


def listings(home):
    folder = Path(home) / "recordings"
    if not folder.is_dir():
        return []
    return [
        status(Journal(home, p.name))
        for p in sorted(folder.iterdir())
        if p.is_dir() and not p.is_symlink() and _ID.fullmatch(p.name)
    ]


def status(journal):
    snapshot = journal.status()
    if snapshot["state"] == "missing":
        return snapshot
    states, latest = (
        {},
        journal.latest(
            kinds=("game", "game_state", "market_match"),
            as_of=(utc_now(), snapshot["last_seq"]),
        ),
    )
    for event in latest:
        if event["kind"] in ("game", "game_state"):
            previous = states.get(event["game_id"], (0, None))
            if event["seq"] > previous[0]:
                states[event["game_id"]] = (
                    event["seq"],
                    event["payload"].get("lifecycle"),
                )
    return snapshot | {
        "active_games": sum(
            state in ("active", "halftime") for _, state in states.values()
        ),
        "matched_markets": sum(event["kind"] == "market_match" for event in latest),
    }
