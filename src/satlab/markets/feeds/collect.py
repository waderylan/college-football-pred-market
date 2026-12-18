"""Schedule configured market mappings through the recorder's writer."""

import json
import os
from collections import Counter
from dataclasses import replace
from itertools import count
from queue import Empty, Full, Queue
from threading import Event as Signal
from threading import Thread
from time import monotonic
from uuid import uuid4

from websockets.exceptions import WebSocketException

from satlab.core.journal import Event, Issue
from satlab.markets.feeds import kalshi, polymarket
from satlab.markets.matching import match_market


def _invalidate_kalshi(match):
    ticker = match.contract_id
    return Event(
        "book",
        ticker,
        {
            "status": "gap",
            "actionable": False,
            "yes": {"bids": [], "asks": []},
            "no": {"bids": [], "asks": []},
        },
        game_id=match.game_id,
        contract_id=ticker,
    )


def _kalshi_step(recorder, writer, match, tick):
    ticker = match.contract_id
    request_id = f"kalshi:{ticker}:status"
    request_id, raw, received, failure = recorder._fetch(
        request_id, kalshi.market_url(ticker)
    )
    if failure:
        _rest_failure(
            recorder,
            writer,
            match,
            request_id,
            raw,
            received,
            failure.reason,
            failure.retry_after,
        )
        return
    try:
        events = kalshi.parse_market(ticker, json.loads(raw), game_id=match.game_id)
        market = events[0].payload
        real_rules = "\n".join(
            item
            for item in (market["rules_primary"], market["rules_secondary"])
            if item
        )
        if market["event_ticker"] != match.payload["group_id"] or " ".join(
            real_rules.split()
        ) != " ".join(match.payload["rules_text"].split()):
            recorder._commit(
                writer,
                request_id,
                raw,
                received,
                [replace(match, tombstone=True), _invalidate_kalshi(match)],
                issue="market_evidence_conflict",
                source="kalshi",
            )
            recorder._next[f"kalshi:{ticker}"] = (
                tick + recorder.settings.discovery_seconds
            )
            return
        status = market["status"]
        recorder._commit(
            writer, request_id, raw, received, [match, *events], source="kalshi"
        )
        if status != "open":
            recorder._commit(
                writer,
                f"kalshi:{ticker}:book-status",
                None,
                received,
                [_invalidate_kalshi(match)],
                source="kalshi",
            )
        else:
            request_id, raw, received, failure = recorder._fetch(
                f"kalshi:{ticker}:book", kalshi.book_url(ticker)
            )
            if failure:
                _rest_failure(
                    recorder,
                    writer,
                    match,
                    request_id,
                    raw,
                    received,
                    failure.reason,
                    failure.retry_after,
                )
                return
            book = kalshi.parse_book(
                ticker, json.loads(raw), game_id=match.game_id, status=status
            )
            recorder._commit(writer, request_id, raw, received, [book], source="kalshi")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        _rest_failure(
            recorder,
            writer,
            match,
            request_id,
            raw,
            received,
            getattr(exc, "code", "malformed_market"),
        )
        return
    recorder._failures.pop(f"kalshi:{ticker}", None)
    recorder._next[f"kalshi:{ticker}"] = recorder.monotonic() + (
        recorder.settings.poll_seconds
        if status == "open"
        else recorder.settings.discovery_seconds
    )
    _trades_step(recorder, writer, match)


def _rest_failure(
    recorder, writer, match, request_id, raw, received, reason, retry_after=0
):
    key = f"kalshi:{match.contract_id}"
    attempts = recorder._failures.get(key, 0) + 1
    recorder._failures[key] = attempts
    now = recorder.monotonic()
    recorder._next[key] = now + max(retry_after, min(120, 2 ** min(7, attempts)))
    if retry_after or reason == "rate_limited":
        recorder._next["kalshi:host"] = now + max(2, retry_after)
    recorder._commit(
        writer,
        request_id,
        raw,
        received,
        [_invalidate_kalshi(match)],
        issue=reason,
        source="kalshi",
    )


def _trades_step(recorder, writer, match):
    ticker = match.contract_id
    key = f"kalshi:{ticker}:trades"
    saved = writer.cursor("kalshi") or {}
    previous = saved.get(ticker, {})
    min_ts = previous.get("min_ts", recorder.kalshi_trade_min_ts)
    _, raw, received, failure = recorder._fetch(
        key, kalshi.trades_url(ticker, previous.get("cursor"), min_ts=min_ts)
    )
    if failure:
        if failure.reason == "rate_limited":
            recorder._next["kalshi:host"] = recorder.monotonic() + max(
                2, failure.retry_after
            )
        recorder._commit(
            writer, key, raw, received, issue=failure.reason, source="kalshi"
        )
        return
    try:
        payload = json.loads(raw)
        trades = kalshi.parse_trades(ticker, payload, game_id=match.game_id)
        cursor = payload.get("cursor")
        if cursor is not None and not isinstance(cursor, str):
            raise ValueError("invalid trade cursor")
        latest = max((int(trade.event_at.timestamp()) for trade in trades), default=0)
        high_water = max(latest, previous.get("high_water", 0))
        updated = (
            {"min_ts": min_ts, "cursor": cursor, "high_water": high_water}
            if cursor
            else {"min_ts": max(high_water, min_ts or 0) or None}
        )
    except (ValueError, TypeError, KeyError):
        recorder._commit(
            writer, key, raw, received, issue="malformed_market_trades", source="kalshi"
        )
        return
    recorder._commit(
        writer,
        key,
        raw,
        received,
        trades,
        cursor=saved | {ticker: updated},
        source="kalshi",
    )


class _Stream:
    def __init__(self, recorder, bindings):
        self.bindings = bindings
        self.book = polymarket.PolymarketBook(bindings)
        self.queue = Queue(maxsize=32)
        self.packet_numbers = count(1)
        self.stop = Signal()
        self.thread = Thread(
            target=self._listen, args=(recorder,), daemon=True, name="satlab-polymarket"
        )
        self.thread.start()

    def _emit(self, item):
        try:
            self.queue.put_nowait(item)
            return True
        except Full:
            while not self.stop.is_set():
                try:
                    self.queue.put(
                        (item[0], item[1], None, "backpressure"), timeout=0.25
                    )
                    break
                except Full:
                    continue
            return False

    def _listen(self, recorder):
        if os.getenv("SATLAB_OFFLINE") == "1":
            self._emit((None, recorder.now(), None, "offline"))
            return
        pause = 1
        while not self.stop.is_set():
            connection_id = uuid4().hex
            reason = "disconnect"
            retry_after = 0
            try:
                with polymarket.open_stream(
                    self.bindings, recorder.settings.timeout_seconds
                ) as connection:
                    deadline = monotonic() + 10
                    last_frame = monotonic()
                    while not self.stop.is_set():
                        now = monotonic()
                        if now - last_frame >= 10 + recorder.settings.timeout_seconds:
                            reason = "timeout"
                            break
                        if now >= deadline:
                            connection.send("PING")
                            deadline = now + 10
                        try:
                            raw = polymarket.read_stream(connection, timeout=0.25)
                        except TimeoutError:
                            continue
                        last_frame = monotonic()
                        pause = 1
                        if raw != b"PONG" and not self._emit(
                            (connection_id, recorder.now(), raw, None)
                        ):
                            break
            except (WebSocketException, OSError) as exc:
                response = getattr(exc, "response", None)
                if getattr(response, "status_code", None) == 429:
                    reason = "rate_limited"
                    retry = response.headers.get("Retry-After", "")
                    retry_after = int(retry) if retry.isdecimal() else 0
                elif isinstance(exc, TimeoutError):
                    reason = "timeout"
            if not self.stop.is_set():
                self._emit((connection_id, recorder.now(), None, reason))
                self.stop.wait(max(pause, retry_after))
                pause = min(120, pause * 2)

    def drain(self, recorder, writer):
        for _ in range(self.queue.maxsize):
            try:
                connection, received, raw, reason = self.queue.get_nowait()
            except Empty:
                return
            if reason:
                events, issues = self.book.invalidate(reason)
            else:
                try:
                    events, issues = self.book.apply(json.loads(raw))
                except (ValueError, TypeError):
                    events, issues = self.book.invalidate("malformed_book")
            recorder._commit(
                writer,
                f"polymarket:stream:{next(self.packet_numbers)}",
                raw,
                received,
                events,
                source="polymarket",
                issues=issues,
                connection_id=connection,
            )
            if issues and not reason:
                # Reopen immediately so a missing level cannot leave the source
                # waiting indefinitely for another exchange snapshot.
                return True
        return False


def close_market(recorder, writer):
    stream = getattr(recorder, "_market_stream", None)
    if stream is None:
        return
    stream.stop.set()
    stream.thread.join(timeout=1.5)
    events, issues = stream.book.invalidate("stream_stopped")
    recorder._commit(
        writer,
        "polymarket:stop",
        None,
        recorder.now(),
        events,
        source="polymarket",
        issues=issues,
    )
    recorder._market_stream = None


def _polymarket_status(recorder, writer, match, key):
    _, raw, received, failure = recorder._fetch(
        key, polymarket.market_url(match.payload["group_id"])
    )
    status = "unverified"
    delay = recorder.settings.discovery_seconds
    if failure:
        delay = max(delay, failure.retry_after)
        if failure.reason == "rate_limited":
            recorder._next["polymarket:host"] = recorder.monotonic() + delay
        recorder._commit(
            writer, key, raw, received, issue=failure.reason, source="polymarket"
        )
    else:
        try:
            event = polymarket.parse_market(match, json.loads(raw))
        except (ValueError, TypeError, KeyError, AttributeError):
            recorder._commit(
                writer,
                key,
                raw,
                received,
                [replace(match, tombstone=True)],
                issue="market_evidence_conflict",
                source="polymarket",
            )
        else:
            status = event.payload["status"]
            recorder._commit(
                writer, key, raw, received, [match, event], source="polymarket"
            )
    recorder._next[key] = recorder.monotonic() + delay
    return status


def market_step(recorder, writer, games, tick):
    if not games:
        return
    settings = recorder.settings
    mappings = settings.market_mappings
    enabled = {"kalshi": settings.kalshi, "polymarket": settings.polymarket}
    bindings = {}
    if not hasattr(recorder, "_polymarket_status"):
        recorder._polymarket_status = {}
    ids = Counter(
        (str(candidate.get("venue")), str(candidate.get("contract_id")))
        for candidate in mappings
    )
    kalshi_due = []
    polymarket_due = []
    for index, candidate in enumerate(mappings):
        venue, ticker = str(candidate.get("venue")), str(candidate.get("contract_id"))
        if not enabled.get(venue):
            continue
        key = f"mapping:{index}"
        if ids[venue, ticker] != 1:
            match, issue = None, Issue("duplicate_market_mapping", contract_id=ticker)
        else:
            match, issue = match_market(
                games,
                candidate,
                settings.team_crosswalk or {},
                tolerance_minutes=getattr(settings, "market_tolerance_minutes", 30),
            )
        if issue:
            if tick >= recorder._next.get(key, 0):
                recorder._commit(
                    writer,
                    key,
                    None,
                    recorder.now(),
                    source=venue,
                    issues=[issue],
                )
                recorder._next[key] = tick + settings.discovery_seconds
            continue
        if venue == "kalshi":
            due = recorder._next.get(f"kalshi:{ticker}", 0)
            if tick >= max(due, recorder._next.get("kalshi:host", 0)):
                kalshi_due.append((due, ticker, match))
        else:
            due = recorder._next.get(key, 0)
            if tick >= max(due, recorder._next.get("polymarket:host", 0)):
                polymarket_due.append((due, key, match))
            if recorder._polymarket_status.get(ticker) == "open":
                bindings[ticker] = (match.payload["group_id"], match.game_id)
    if polymarket_due:
        _, key, match = min(polymarket_due)
        ticker = match.contract_id
        status = _polymarket_status(recorder, writer, match, key)
        recorder._polymarket_status[ticker] = status
        if status == "open":
            bindings[ticker] = (match.payload["group_id"], match.game_id)
        else:
            bindings.pop(ticker, None)
    stream = getattr(recorder, "_market_stream", None)
    if stream is not None and (
        stream.bindings != bindings or stream.drain(recorder, writer)
    ):
        close_market(recorder, writer)
        stream = None
    if bindings and stream is None:
        recorder._market_stream = _Stream(recorder, bindings)
    if kalshi_due:
        _kalshi_step(recorder, writer, min(kalshi_due)[2], tick)
