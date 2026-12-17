import json
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from threading import Thread
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

import pytest
from playwright.sync_api import expect, sync_playwright

from satlab import lab
from satlab.core.journal import Event, Journal, Packet
from satlab.core.recording import FeedFailure, Recorder, Settings
from satlab.domains.cfb.recording_demo import (
    ANCHOR,
    SLATE,
    demo,
    game_rows,
    play_packet,
)
from satlab.markets.feeds.kalshi import parse_book
from satlab.markets.feeds.polymarket import PolymarketBook
from satlab.markets.matching import match_market


def test_live_record_slate(tmp_path):
    result = demo(tmp_path, "slate")
    assert result["reason_counts"] == {"rate_limited": 1}
    observations = Journal(tmp_path, "slate").latest()
    games = [row["payload"] for row in observations if row["kind"] == "game"]
    assert len({g["game_id"] for g in games}) == len(games) == 13
    assert {g["season"] for g in games} == {2025}
    assert sum(g["forecast_eligible"] for g in games) == 12
    assert any(g["kickoff"].startswith("2026-01-02") for g in games)
    assert sum(row["kind"] == "play" for row in observations) == 1
    game = min(games, key=lambda g: g["game_id"])
    candidate = {
        "venue": "kalshi",
        "contract_id": "TEST-MIA",
        "group_id": "TEST",
        "home_id": "a",
        "away_id": "b",
        "team_id": "a",
        "side": "home",
        "kickoff": game["kickoff"],
        "season": game["season"],
        "period": "full_game",
        "overtime_policy": "include",
        "push_terms": "none",
        "void_terms": "refund",
        "currency": "USD",
        "settlement_authority": "Official results",
        "rules_source": "https://kalshi.com/markets/test",
        "rules_text": "Full game winner",
        "mapping_revision": "1",
    }
    crosswalk = {
        "espn": {game["home_id"]: "home", game["away_id"]: "away"},
        "kalshi": {"a": "home", "b": "away"},
    }
    event, missing = match_market(games, candidate, crosswalk)
    assert missing is None and event.game_id == game["game_id"]
    flipped, reason = match_market(
        games, candidate | {"home_id": "b", "away_id": "a", "team_id": "b"}, crosswalk
    )
    assert flipped is None and reason is not None
    assert demo(tmp_path, "slate")["event_count"] == result["event_count"]


def test_live_record_books(tmp_path):
    kalshi = parse_book(
        "TEST",
        {
            "orderbook_fp": {
                "yes_dollars": [["0.40", "2"]],
                "no_dollars": [["0.42", "3"]],
            }
        },
    )
    top = kalshi.payload["yes"]["asks"][0]
    assert top["price"] == "0.58" and top["size"] == "3"
    book = PolymarketBook({"asset": ("condition", "game")})
    raw = {
        "event_type": "book",
        "market": "condition",
        "asset_id": "asset",
        "timestamp": "1760000000000",
        "bids": [{"price": "0.42", "size": "3"}],
        "asks": [],
    }
    (snapshot,), issues = book.apply(raw)
    assert not issues and snapshot.payload["actionable"]
    change = {
        "event_type": "price_change",
        "market": "condition",
        "timestamp": "1760000001000",
        "price_changes": [
            {
                "asset_id": "asset",
                "side": "BUY",
                "price": "0.42",
                "size": "0",
                "best_bid": "0",
                "best_ask": "1",
            }
        ],
    }
    (update,), issues = book.apply(change)
    assert not issues and update.payload["bids"] == []
    (gap,), issues = book.invalidate("disconnect")
    assert gap.payload["actionable"] is False and issues[0].reason == "disconnect"
    events, issues = book.apply(change | {"timestamp": "1760000002000"})
    assert not any(event.payload.get("actionable") for event in events)
    (resync,), issues = book.apply(raw | {"timestamp": "1760000003000"})
    assert not issues and resync.payload["actionable"]
    with Journal(tmp_path, "books").writer() as writer:
        for index, event in enumerate((kalshi, snapshot, update, gap, resync)):
            observed = (ANCHOR + timedelta(seconds=index)).isoformat()
            writer.record(
                Packet(
                    "kalshi" if not index else "polymarket",
                    str(index),
                    observed,
                    observed,
                    provenance="synthetic",
                ),
                [event],
            )
    timeline = Journal(tmp_path, "books").events()
    assert [r["payload"]["actionable"] for r in timeline[1:]] == [
        True,
        True,
        False,
        True,
    ]


def _clocked_failure(tmp_path):
    rows = game_rows()[:2]
    elapsed = 0.0
    summary_calls = 0

    def transport(url, settings):
        nonlocal summary_calls
        parsed = urlsplit(url)
        values = parse_qs(parsed.query)
        if parsed.path.endswith("/summary"):
            summary_calls += 1
            if summary_calls == 1:
                raise FeedFailure("rate_limited", 10)
            if summary_calls == 2:
                raise FeedFailure("timeout")
            game = next(g for g in rows if g["id"] == values["event"][0])
            return json.dumps(play_packet(game)).encode()
        games = (
            rows
            if values["groups"] == ["80"] and values["dates"] == ["20260101"]
            else []
        )
        return json.dumps({"events": games}).encode()

    def wait(seconds):
        nonlocal elapsed
        elapsed += seconds

    run = Recorder(
        tmp_path,
        "failures",
        Settings(),
        fetch=transport,
        now=lambda: ANCHOR + timedelta(seconds=elapsed),
        monotonic=lambda: elapsed,
        sleep=wait,
    )
    result = run.run(SLATE, max_cycles=145)
    assert (
        result["reason_counts"]["rate_limited"]
        == result["reason_counts"]["timeout"]
        == 1
    )
    assert result["running"] is False
    states = Journal(tmp_path, "failures").latest()
    assert any(row["kind"] == "game_state" for row in states)
    return result


@contextmanager
def _server(home):
    with lab.serve(lab.DemoLab(home), 0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


def test_live_record_dashboard(tmp_path, monkeypatch):
    monkeypatch.setenv("SATLAB_OFFLINE", "1")
    failed = _clocked_failure(tmp_path / "network")
    assert failed["event_count"] > 2
    with pytest.raises(FeedFailure, match="offline"):
        from satlab.core.recording import http_get

        http_get("https://site.api.espn.com/public", Settings())
    with sync_playwright() as playwright, playwright.chromium.launch() as browser:
        for width, height in ((1360, 900), (375, 812)):
            root = tmp_path / str(width)
            with (
                _server(root) as origin,
                browser.new_context(
                    viewport={"width": width, "height": height}
                ) as context,
            ):
                errors, external = [], []

                def route(request, external=external):
                    if request.request.url.startswith(origin + "/"):
                        request.continue_()
                    else:
                        external.append(request.request.url)
                        request.abort()

                context.route("**/*", route)
                first, second = context.new_page(), context.new_page()
                for page in (first, second):
                    page.on(
                        "pageerror",
                        lambda error, errors=errors: errors.append(str(error)),
                    )
                    page.goto(origin)
                    page.get_by_role("button", name="Feed status").click()
                first.get_by_role("button", name="Start recording").click()
                expect(second.locator("#recordingRows")).to_contain_text(
                    "13 active games · 1 matched markets", timeout=8000
                )
                expect(second.locator("#recordingRows")).to_contain_text(
                    "POLYMARKET · Provider rate limit"
                )
                forbidden = second.request.post(
                    origin + "/api/recordings/start",
                    data={},
                    headers={"Origin": "https://example.test"},
                )
                assert forbidden.status == 403
                token = second.request.get(origin + "/api/meta").json()["token"]
                headers = {"X-Lab-Token": token}
                conflict = second.request.post(
                    origin + "/api/recordings/start", data={}, headers=headers
                )
                assert conflict.status == 400
                assert (
                    second.request.post(
                        origin + "/api/recordings/start",
                        data={"url": "https://example.test"},
                        headers=headers,
                    ).status
                    == 400
                )
                second.get_by_role("button", name="Stop recording").click()
                expect(first.locator("#recordingRows")).to_contain_text(
                    "Stopped", timeout=8000
                )
                assert first.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
                first.keyboard.press("Escape")
                expect(first.get_by_role("button", name="Feed status")).to_be_focused()
                assert not errors and not external
            with (
                _server(root) as origin,
                urlopen(origin + "/api/recordings", timeout=5) as result,
            ):
                stored = json.load(result)["sessions"]
                assert len(stored) == 1 and stored[0]["state"] == "stopped"
                assert (
                    stored[0]["active_games"] == 13 and stored[0]["packet_count"] == 8
                )


def test_live_record_recovery(tmp_path):
    journal = Journal(tmp_path, "recovery")
    first_time = "2026-12-12T18:00:00Z"
    second_time = "2026-12-12T18:00:01Z"
    correction_time = "2026-12-12T18:00:02Z"
    packet = Packet("feed", "first", first_time, first_time, provenance="synthetic")
    play = Event("play", "game1/play1", {"yards": 3}, game_id="game1")

    with journal.writer() as writer:
        (first,) = writer.record(packet, [play], cursor={"window": 1})
        duplicate = replace(
            packet,
            request_id="duplicate",
            received_at=second_time,
            ready_at=second_time,
        )
        assert writer.record(duplicate, [play], cursor={"window": 2}) == []
        writer.record(replace(duplicate, request_id="partial"), cursor={"window": 3})
    assert journal.latest(game_id="game1")[0]["payload"] == {"yards": 3}

    script = """
import os
import sys
from satlab.core.journal import Event, Journal, Packet
with Journal(sys.argv[1], "recovery").writer() as writer:
    packet = Packet("feed", "correction", sys.argv[2], sys.argv[2], provenance="synthetic")
    play = Event("play", "game1/play1", {"yards": 5}, game_id="game1")
    writer.record(packet, [play], cursor={"window": 4}, before_cursor=lambda: os._exit(47))
"""
    crashed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), correction_time],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert crashed.returncode == 47, crashed.stderr
    assert journal.status()["state"] == "interrupted"
    assert journal.status()["packet_count"] == 3
    assert journal.status()["cursors"] == {"feed": {"window": 3}}
    assert journal.latest(game_id="game1")[0]["payload"] == {"yards": 3}

    correction = replace(
        packet,
        request_id="correction",
        received_at=correction_time,
        ready_at=correction_time,
    )
    with journal.writer() as writer:
        assert writer.cursor("feed") == {"window": 3}
        (second,) = writer.record(
            correction, [replace(play, payload={"yards": 5})], cursor={"window": 4}
        )
    assert [row["seq"] for row in journal.events()] == [1, 2]
    assert journal.latest(as_of=(first["known_at"], first["seq"]))[0]["payload"] == {
        "yards": 3
    }
    assert journal.latest(as_of=(second["known_at"], second["seq"]))[0]["payload"] == {
        "yards": 5
    }
    assert journal.status()["cursors"] == {"feed": {"window": 4}}
