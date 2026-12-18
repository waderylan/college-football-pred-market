import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from satlab.core.recording import FeedFailure, Recorder, Settings
from satlab.markets.feeds import kalshi, market_step, polymarket
from satlab.markets.feeds.collect import _Stream


def _candidate():
    return {
        "venue": "kalshi",
        "contract_id": "SAMPLE",
        "group_id": "EVENT",
        "home_id": "K-1",
        "away_id": "K-2",
        "team_id": "K-1",
        "side": "home",
        "season": 2026,
        "kickoff": "2026-12-12T18:00:00Z",
        "period": "full_game",
        "overtime_policy": "include",
        "push_terms": "none",
        "void_terms": "refund",
        "currency": "USD",
        "settlement_authority": "NCAA official result",
        "rules_source": "https://kalshi.com/markets/sample",
        "rules_text": "The home team must win. Overtime counts. Voids are refunded.",
        "mapping_revision": "r1",
    }


def test_kalshi_recorder_checks_rules_and_invalidates_on_rate_limit(tmp_path):
    when = datetime(2026, 12, 12, 18, tzinfo=UTC)
    start_ts = int(when.timestamp())
    candidate = _candidate()
    market = {
        "ticker": "SAMPLE",
        "event_ticker": "EVENT",
        "market_type": "binary",
        "status": "active",
        "rules_primary": "Changed terms.",
    }
    state = {"tick": 0, "calls": [], "limit": False}

    def fetch(url, settings):
        state["calls"].append(url)
        if url == kalshi.market_url("SAMPLE"):
            return json.dumps({"market": market}).encode()
        if url == kalshi.book_url("SAMPLE"):
            if state["limit"]:
                raise FeedFailure("rate_limited", 90)
            return b'{"orderbook_fp":{"yes_dollars":[],"no_dollars":[["0.42","3"]]}}'
        return b'{"trades":[],"cursor":""}'

    settings = Settings(
        kalshi=True,
        market_mappings=(candidate,),
        team_crosswalk={
            "kalshi": {"K-1": "alpha", "K-2": "beta"},
            "espn": {"E-1": "alpha", "E-2": "beta"},
        },
    )
    recorder = Recorder(
        tmp_path,
        "market-capture",
        settings,
        fetch=fetch,
        now=lambda: when + timedelta(seconds=state["tick"]),
        monotonic=lambda: state["tick"],
        kalshi_trade_min_ts=start_ts,
    )
    game = SimpleNamespace(
        game_id="cfb-1", home_id="E-1", away_id="E-2", season=2026, kickoff=when
    )
    with recorder.journal.writer() as writer:
        market_step(recorder, writer, {"cfb-1": game}, state["tick"])
        assert state["calls"] == [kalshi.market_url("SAMPLE")]
        assert recorder.journal.status()["reason_counts"] == {
            "market_evidence_conflict": 1
        }
        state["tick"] = 60
        market["rules_primary"] = candidate["rules_text"]
        market_step(recorder, writer, {"cfb-1": game}, state["tick"])
        assert kalshi.trades_url("SAMPLE", min_ts=start_ts) in state["calls"]
        valid = next(row for row in recorder.journal.latest() if row["kind"] == "book")
        assert valid["payload"]["yes"]["asks"] == [
            {"offer_id": "SAMPLE:no:bid:0.42", "price": "0.58", "size": "3"},
        ]
        assert valid["event_at"] is None
        state["tick"] = 65
        state["limit"] = True
        market_step(recorder, writer, {"cfb-1": game}, state["tick"])
        invalid = next(
            row for row in recorder.journal.latest() if row["kind"] == "book"
        )
        assert invalid["payload"]["actionable"] is False
        assert invalid["payload"]["yes"]["asks"] == []
        calls = state["calls"].copy()
        state["tick"] = 154
        market_step(recorder, writer, {"cfb-1": game}, state["tick"])
        assert state["calls"] == calls


def test_polymarket_retains_distinct_frames_received_at_the_same_time(
    tmp_path, monkeypatch
):
    when = datetime(2026, 12, 12, 18, tzinfo=UTC)
    monkeypatch.setattr(_Stream, "_listen", lambda self, recorder: None)
    recorder = Recorder(tmp_path, "same-receipt-time", Settings())
    stream = _Stream(recorder, {"101": ("0x1", "cfb-1")})
    frame = {
        "market": "0x1",
        "timestamp": "1797098400000",
        "event_type": "book",
        "asset_id": "101",
        "bids": [],
        "asks": [],
    }
    stream._emit(("connection", when, json.dumps(frame).encode(), None))
    frame["bids"] = [{"price": "0.42", "size": "3"}]
    stream._emit(("connection", when, json.dumps(frame).encode(), None))
    with recorder.journal.writer() as writer:
        stream.drain(recorder, writer)
    assert recorder.journal.status()["sources"]["polymarket"]["packet_count"] == 2
    current = next(row for row in recorder.journal.latest() if row["kind"] == "book")
    assert current["payload"]["bids"][0]["price"] == "0.42"


def test_polymarket_trade_does_not_repair_invalidated_depth():
    book = polymarket.PolymarketBook({"101": ("0x1", "cfb-1")})
    common = {"market": "0x1", "timestamp": "1797098400000"}
    snapshot = {
        **common,
        "event_type": "book",
        "asset_id": "101",
        "bids": [{"price": "0.42", "size": "3"}],
        "asks": [],
        "sequence": 10,
    }
    events, issues = book.apply([snapshot])
    assert not issues and events[0].payload["actionable"]
    change = {
        **common,
        "event_type": "price_change",
        "sequence": 12,
        "price_changes": [
            {"asset_id": "101", "side": "BUY", "price": "0.42", "size": "0"}
        ],
    }
    events, issues = book.apply(change)
    assert issues[0].reason == "book_sequence_gap"
    assert events[0].payload["actionable"] is False
    trade = {
        **common,
        "event_type": "last_trade_price",
        "asset_id": "101",
        "side": "BUY",
        "price": "0.42",
        "size": "5",
    }
    events, issues = book.apply(trade)
    assert not issues and [event.kind for event in events] == ["trade"]
    assert events[0].payload["displayed_depth"] is False
    events, issues = book.apply({**change, "sequence": 13})
    assert issues[0].reason == "snapshot_required"
    assert events[0].payload["bids"] == []
    events, issues = book.apply({**snapshot, "sequence": 14})
    assert not issues and events[0].payload["actionable"]
    events, issues = book.apply({**change, "sequence": 15})
    assert not issues and events[0].payload["bids"] == []
