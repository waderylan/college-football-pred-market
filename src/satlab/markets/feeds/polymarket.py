"""Polymarket public market WebSocket and an outcome-level book reducer."""

import hashlib
import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from urllib.parse import urlencode

from satlab.core.journal import Event, Issue
from satlab.core.store import canonical_json, key_string
from satlab.markets.contracts import decimal_text, decimal_value, probability

URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
GAMMA_MARKETS = "https://gamma-api.polymarket.com/markets"
MAX_FRAME = 1_000_000
EMPTY = {"bids": [], "asks": []}


def market_url(condition_id):
    query = urlencode(
        {
            "condition_ids": key_string(condition_id, "condition_id"),
            "closed": "any",
            "limit": 2,
        }
    )
    return f"{GAMMA_MARKETS}?{query}"


def parse_market(match, payload):
    if not isinstance(payload, list) or len(payload) != 1:
        raise ValueError("Polymarket condition lookup is not unique")
    market = payload[0]
    condition_id = match.payload["group_id"]
    if market["conditionId"] != condition_id:
        raise ValueError("Polymarket condition mismatch")
    assets = market.get("positionIds") or json.loads(market["clobTokenIds"])
    if (
        not isinstance(assets, list)
        or len(assets) != 2
        or match.contract_id not in assets
    ):
        raise ValueError("Polymarket outcome mismatch")
    description = key_string(market["description"], "description")
    if " ".join(description.split()) != " ".join(match.payload["rules_text"].split()):
        raise ValueError("Polymarket rules mismatch")
    status = "closed" if market.get("closed") is True else "suspended"
    if (
        market.get("active") is True
        and market.get("acceptingOrders") is True
        and status != "closed"
    ):
        status = "open"
    return Event(
        "market_status",
        match.contract_id,
        {
            "status": status,
            "market": condition_id,
            "description": description,
            "resolution_source": market.get("resolutionSource"),
            "denomination_token": market.get("denominationToken"),
            "resolution_status": market.get("umaResolutionStatus"),
        },
        game_id=match.game_id,
        contract_id=match.contract_id,
        published_at=market.get("updatedAt") or None,
    )


@contextmanager
def open_stream(assets, timeout=10):
    if os.getenv("SATLAB_OFFLINE") == "1":
        raise RuntimeError("offline_transport")
    from websockets.sync.client import connect

    with connect(
        URL, open_timeout=timeout, close_timeout=1, max_size=MAX_FRAME, max_queue=8
    ) as connection:
        connection.send(
            json.dumps(
                {
                    "assets_ids": list(assets),
                    "type": "market",
                    "custom_feature_enabled": True,
                }
            )
        )
        yield connection


def read_stream(connection, timeout=10):
    return connection.recv(timeout=timeout, decode=False)


def _time(message):
    value = message.get("timestamp")
    if value is None:
        return None
    if not isinstance(value, (str, int)) or not str(value).isdigit():
        raise ValueError("invalid Polymarket millisecond timestamp")
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=int(value))


def _snapshot(rows):
    if not isinstance(rows, list):
        raise TypeError("invalid Polymarket depth array")
    levels = {}
    for row in rows:
        price = probability(row["price"], "price")
        size = decimal_value(row["size"], "size")
        if price in levels or size <= 0:
            raise ValueError("invalid or duplicate Polymarket price level")
        levels[price] = size
    return levels


def _levels(asset, side, levels):
    return [
        {
            "price": decimal_text(price),
            "size": decimal_text(levels[price]),
            "offer_id": f"{asset}:{side}:{decimal_text(price)}",
        }
        for price in sorted(levels, reverse=side == "bids")
    ]


class PolymarketBook:
    def __init__(self, bindings):
        self.bindings = dict(bindings)
        self._books = {}
        self._sequence = {}
        self._status = {}
        self._timestamps = {}

    def _event(self, kind, asset, payload, *, when=None, seq=None, key=None):
        market, game_id = self.bindings[asset]
        return Event(
            kind,
            key or asset,
            {"market": market, **payload},
            game_id=game_id,
            contract_id=asset,
            event_at=when,
            published_at=when,
            upstream_seq=seq,
        )

    def invalidate(self, reason, assets=None):
        events, issues = [], []
        for asset in self.bindings if assets is None else assets:
            self._books.pop(asset, None)
            self._sequence.pop(asset, None)
            self._timestamps.pop(asset, None)
            game_id = self.bindings[asset][1]
            events.append(
                self._event(
                    "book", asset, {**EMPTY, "actionable": False, "status": "gap"}
                )
            )
            issues.append(Issue(reason, game_id=game_id, contract_id=asset))
        return events, issues

    def apply(self, payload):
        """Accept a frame's decoded object or array, including initial snapshots."""
        events, issues = [], []
        for message in payload if isinstance(payload, list) else [payload]:
            try:
                next_events, next_issues = self._apply(message)
            except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
                next_events, next_issues = self.invalidate("malformed_book")
            events.extend(next_events)
            issues.extend(next_issues)
        return events, issues

    def _apply(self, message):
        event_type = message["event_type"]
        market = message["market"]
        when = _time(message)
        if event_type in {"market_resolved", "market_status"}:
            return self._lifecycle(event_type, market, message, when), []
        if event_type in {"tick_size_change", "new_market"}:
            return [], []
        if event_type == "price_change":
            changes = {}
            for row in message["price_changes"]:
                asset = key_string(row["asset_id"], "asset_id")
                changes.setdefault(asset, []).append(row)
            return self._updates(market, message, when, changes)
        asset = key_string(message["asset_id"], "asset_id")
        if asset not in self.bindings:
            return [], []
        if market != self.bindings[asset][0]:
            return self.invalidate("market_identity_mismatch", [asset])
        if event_type == "last_trade_price":
            return [self._trade(asset, message, when)], []
        if event_type == "best_bid_ask":
            if asset in self._books and not self._best_matches(
                self._books[asset], message
            ):
                return self.invalidate("book_checksum_gap", [asset])
            return [], []
        if event_type != "book":
            return self.invalidate("unknown_book_message", [asset])
        return self._updates(market, message, when, {asset: None})

    def _trade(self, asset, message, when):
        size = message.get("size")
        payload = {
            "price": decimal_text(probability(message["price"], "price")),
            "size": decimal_text(decimal_value(size, "size"))
            if size is not None
            else None,
            "side": message["side"],
            "transaction_hash": message.get("transaction_hash"),
            "displayed_depth": False,
        }
        key = (
            message.get("trade_id")
            or hashlib.sha256(canonical_json(message).encode()).hexdigest()
        )
        return self._event("trade", asset, payload, when=when, key=f"{asset}:{key}")

    def _lifecycle(self, event_type, market, message, when):
        events = []
        for asset, (condition, _) in self.bindings.items():
            if market != condition:
                continue
            if event_type == "market_resolved":
                status = "closed"
                events.append(
                    self._event(
                        "settlement",
                        asset,
                        {
                            "winning_asset_id": message.get("winning_asset_id"),
                            "winning_outcome": message.get("winning_outcome"),
                            "resolution_id": message.get("id"),
                        },
                        when=when,
                    )
                )
            else:
                status = (
                    "open" if message["status"] in {"active", "open"} else "suspended"
                )
            self._status[asset] = status
            self._books.pop(asset, None)
            events.append(
                self._event("market_status", asset, {"status": status}, when=when)
            )
            events.append(
                self._event(
                    "book",
                    asset,
                    {**EMPTY, "status": status, "actionable": False},
                    when=when,
                )
            )
        return events

    @staticmethod
    def _best_matches(book, row):
        for field, expected in (
            ("best_bid", max(book["bids"], default=0)),
            ("best_ask", min(book["asks"], default=1)),
        ):
            if (
                row.get(field) not in (None, "")
                and probability(row[field], field) != expected
            ):
                return False
        return True

    def _updates(self, market, message, when, changes):
        events, issues = [], []
        seq = message.get("sequence", message.get("seq"))
        if seq is not None and (type(seq) is not int or seq < 0):
            raise ValueError("invalid Polymarket sequence")
        for asset, rows in changes.items():
            if asset not in self.bindings:
                continue
            reason = self._gap(asset, market, rows, seq, when)
            if reason is None:
                event, reason = self._update(asset, message, rows, seq, when)
                if event is not None:
                    events.append(event)
            if reason is not None:
                gap_events, gap_issues = self.invalidate(reason, [asset])
                events.extend(gap_events)
                issues.extend(gap_issues)
        return events, issues

    def _gap(self, asset, market, rows, seq, when):
        if market != self.bindings[asset][0]:
            return "market_identity_mismatch"
        if rows is None:
            return None
        if asset not in self._books:
            return "snapshot_required"
        previous_seq = self._sequence.get(asset)
        if previous_seq is not None and seq != previous_seq + 1:
            return "book_sequence_gap"
        previous_time = self._timestamps.get(asset)
        if when is not None and previous_time is not None and when < previous_time:
            return "book_timestamp_regression"
        return None

    def _update(self, asset, message, rows, seq, when):
        if rows is None:
            book = {side: _snapshot(message[side]) for side in EMPTY}
            source_hash = message.get("hash")
        else:
            book = {side: levels.copy() for side, levels in self._books[asset].items()}
            source_hash = None
            for row in rows:
                side = {"BUY": "bids", "SELL": "asks"}[row["side"]]
                price = probability(row["price"], "price")
                size = decimal_value(row["size"], "size")
                if size < 0:
                    raise ValueError("invalid Polymarket absolute size")
                if size == 0:
                    book[side].pop(price, None)
                else:
                    book[side][price] = size
                source_hash = row.get("hash") or source_hash
            # Polymarket publishes current best prices but no documented
            # recomputable WS hash or mandatory sequence on these wire frames.
            best = {
                key: next(
                    (
                        row[key]
                        for row in reversed(rows)
                        if row.get(key) not in (None, "")
                    ),
                    None,
                )
                for key in ("best_bid", "best_ask")
            }
            if not self._best_matches(book, best):
                return None, "book_checksum_gap"
        if book["bids"] and book["asks"] and max(book["bids"]) >= min(book["asks"]):
            return None, "crossed_book"
        self._books[asset] = book
        self._sequence[asset] = seq
        self._timestamps[asset] = when
        status = self._status.get(asset, "open")
        result = {
            **{side: _levels(asset, side, rows) for side, rows in book.items()},
            "provider_hash": source_hash,
            "status": status,
            "actionable": status == "open",
        }
        return self._event("book", asset, result, when=when, seq=seq), None
