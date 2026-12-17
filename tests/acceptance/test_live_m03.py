import re
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from threading import Thread

import pytest
from playwright.sync_api import expect, sync_playwright

from satlab import lab
from satlab.core.journal import Event, Journal, Packet
from satlab.core.sealing import load, seal
from satlab.core.timeline import Timeline, reduce_revisions
from satlab.domains.cfb import espn
from satlab.domains.cfb.recording_demo import ANCHOR, SLATE, game_rows, play_packet

T = datetime(2026, 1, 1, 18, tzinfo=UTC)


def _fixture():
    row = game_rows()[0]
    (game,) = espn.parse_scoreboard(
        {"events": [row]}, espn.scoreboard_requests(SLATE)[0]
    )
    return game, play_packet(row)


def _write(writer, game, packet, index, history=None):
    observed = ANCHOR + timedelta(seconds=index)
    events, history = espn.summary_events(espn.parse_summary(packet, game), history)
    writer.record(
        Packet("espn", game.game_id, observed, observed, provenance="synthetic"), events
    )
    return history


def _event(seq, score, *, seconds=0, revision=None, tombstone=False):
    return {
        "seq": seq,
        "known_at": T + timedelta(seconds=seconds),
        "source": "example",
        "kind": "score",
        "entity_key": "game",
        "revision": revision or seq,
        "payload": score,
        "tombstone": tombstone,
    }


def test_live_replay_ties():
    rows = (
        _event(10, [7, 3]),
        _event(11, [6, 3]),
        _event(12, None, seconds=1, tombstone=True),
        _event(13, [7, 3], seconds=2, revision=10),
    )
    dispatch = Timeline(rows, reduce_revisions, {})
    key = ("example", "score", "game")
    assert dispatch.seek(T, 10)[key]["payload"] == [7, 3]
    assert dispatch.seek(T, 11)[key]["payload"] == [6, 3]
    assert dispatch.seek(T + timedelta(seconds=3), 13)[key]["tombstone"]


def test_live_replay_invariance():
    def reduce(state, event, schedule):
        if event["kind"] == "timer":
            return state + ["expired"]
        schedule(event["known_at"] + timedelta(seconds=3), {})
        return state + [event["payload"]]

    events = (_event(1, 7), _event(2, 14, seconds=6))
    expected = [7, "expired", 14, "expired"]
    for step in (0.1, 1, 6, 60):
        engine = Timeline(events, reduce, [], checkpoint_interval=1)
        other = Timeline(events, reduce, [])
        assert other.advance_to(T) == [7]
        for n in range(int(60 / step) + 1):
            end = engine.advance_to(T + timedelta(seconds=n * step))
        assert end == expected
        assert engine.seek(T + timedelta(seconds=2)) == [7]
        assert engine.advance_to(T + timedelta(seconds=60)) == expected
        assert other.state == [7]


def test_live_replay_integrity(tmp_path):
    journal = Journal(tmp_path, "prefix")
    p = Packet("fixture", "first", T, T, provenance="synthetic")
    with journal.writer() as writer:
        writer.record(p, [Event("game", "a", {"score": 0}, game_id="a")])
        prefix = journal.status()["last_seq"]
        writer.record(
            replace(
                p,
                request_id="final",
                received_at=T + timedelta(seconds=1),
                ready_at=T + timedelta(seconds=1),
            ),
            [Event("settlement", "a", {"final": True}, game_id="a")],
        )
        manifest = seal(tmp_path, "prefix", prefix)
        assert manifest == seal(tmp_path, "prefix", prefix)
    _, data = load(tmp_path, "prefix", manifest["snapshot"])
    assert [r["kind"] for r in data["events"]] == ["game"]
    file = (
        journal.directory
        / "snapshots"
        / manifest["snapshot"]
        / manifest["partitions"]["events"][0]
    )
    # Change actual file contents while leaving the manifest intact.
    body = bytearray(file.read_bytes())
    body[len(body) // 2] ^= 1
    file.write_bytes(body)
    with pytest.raises(ValueError, match="checksum"):
        load(tmp_path, "prefix", manifest["snapshot"])


def test_live_replay_dashboard(tmp_path):
    game, packet = _fixture()
    journal = Journal(tmp_path, "review")
    with journal.writer() as writer:
        writer.record(
            Packet("example-book", "early", ANCHOR, ANCHOR, provenance="synthetic"),
            [
                Event(
                    "book",
                    "contract-a",
                    {"status": "open", "asks": [{"price": "0.61"}]},
                    game_id=game.game_id,
                    contract_id="contract-a",
                )
            ],
        )
        (sparse,) = espn.parse_scoreboard(
            {"events": [game_rows()[1]]},
            espn.scoreboard_requests(SLATE)[0],
        )
        writer.record(
            Packet("espn", "listing", ANCHOR, ANCHOR, provenance="synthetic"),
            [espn.game_event(sparse)],
        )
        history = _write(writer, game, packet, 1)
        scored = deepcopy(packet)
        competition = scored["header"]["competitions"][0]
        competition["competitors"][0]["score"] = "7"
        competition["status"]["displayClock"] = "9:45"
        play = deepcopy(scored["drives"]["current"]["plays"][0])
        play["id"] += "2"
        play["sequenceNumber"] = "2"
        play["text"] = "Touchdown pass, 69 yards"
        play["clock"]["displayValue"] = "9:45"
        play["type"]["text"] = "Passing Touchdown"
        play["homeScore"] = 7
        play["scoringPlay"] = True
        scored["drives"]["current"]["plays"].append(play)
        scored["situation"]["lastPlay"]["id"] = play["id"]
        _write(writer, game, scored, 4, history)
        book_at = ANCHOR + timedelta(seconds=5)
        writer.record(
            Packet("example-book", "current", book_at, book_at, provenance="synthetic"),
            [
                Event(
                    "book",
                    "contract-a",
                    {
                        "status": "open",
                        "bids": [{"price": "0.52"}],
                        "asks": [{"price": "0.58"}],
                    },
                    game_id=game.game_id,
                    contract_id="contract-a",
                )
            ],
        )
    manifest = seal(tmp_path, "review")
    assert manifest["counts"]["events"] == 7
    app = lab.DemoLab(tmp_path)
    with lab.serve(app, 0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with (
                sync_playwright() as playwright,
                playwright.chromium.launch() as browser,
            ):
                for width, height in ((1360, 900), (375, 812)):
                    page = browser.new_page(viewport={"width": width, "height": height})
                    page.goto(f"http://127.0.0.1:{server.server_port}/#games")
                    page.get_by_role("button", name="Replay", exact=True).click()
                    page.locator("#replayRecording").select_option("0")
                    page.locator("#replayGame").select_option(game.game_id)
                    expect(page.locator("#replayScore")).to_contain_text(
                        "Example School 1 0"
                    )
                    expect(page.locator("#replayPlays")).not_to_contain_text(
                        "Touchdown"
                    )
                    expect(page.locator("#replayPrice")).to_contain_text("Ask 0.61")
                    seek = page.get_by_role("slider", name="Seek through observations")
                    expect(seek).to_have_attribute(
                        "aria-valuetext", re.compile("Observation 1 of 5")
                    )
                    box = seek.bounding_box()
                    y = box["y"] + box["height"] / 2
                    page.mouse.move(box["x"] + 8, y)
                    page.mouse.down()
                    page.mouse.move(box["x"] + box["width"] - 7, y, steps=15)
                    page.mouse.up()
                    expect(page.locator("#replayScore")).to_contain_text(
                        "Example School 1 7"
                    )
                    expect(page.locator("#replayPlays")).to_contain_text("Touchdown")
                    expect(page.locator("#replayPrice")).to_contain_text("Ask 0.58")
                    page.locator("#replayTrend button").first.click()
                    expect(page.locator("#replayScore")).to_contain_text(
                        "Example School 1 0"
                    )
                    expect(page.locator("#replayPlays")).not_to_contain_text(
                        "Touchdown"
                    )
                    expect(page.locator("#replayPrice")).to_contain_text("Ask 0.61")
                    assert page.evaluate(
                        "document.documentElement.scrollWidth <= innerWidth"
                    )
                    page.locator("#replayGame").select_option(sparse.game_id)
                    expect(seek).to_be_disabled()
                    expect(page.locator("#replaySeekPosition")).to_contain_text(
                        "Only one observation"
                    )
                    page.close()
        finally:
            server.shutdown()
            worker.join()
