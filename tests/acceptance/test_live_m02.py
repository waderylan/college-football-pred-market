from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from math import log
from threading import Thread

import polars as pl
import pytest
from playwright.sync_api import expect, sync_playwright

from satlab import lab
from satlab.core import zoo
from satlab.core.contracts import ContractError
from satlab.core.journal import Journal, Packet
from satlab.domains.cfb import espn, in_game, strength
from satlab.domains.cfb.live import (
    demo_context,
    forecast_live,
    pin_model,
    rebuild_context,
)
from satlab.domains.cfb.live_state import reduce_game
from satlab.domains.cfb.recording_demo import ANCHOR, SLATE, game_rows, play_packet


def _fixture():
    row = game_rows()[0]
    (game,) = espn.parse_scoreboard(
        {"events": [row]}, espn.scoreboard_requests(SLATE)[0]
    )
    packet = play_packet(row)
    c = packet["header"]["competitions"][0]
    c["status"]["period"] = 2
    c["status"]["displayClock"] = "10:00"
    play = packet["drives"]["current"]["plays"][0]
    play["period"]["number"] = 2
    play["clock"]["displayValue"] = "10:00"
    return game, packet


def _write(writer, game, packet, index, history=None):
    observed = ANCHOR + timedelta(seconds=index)
    events, history = espn.summary_events(espn.parse_summary(packet, game), history)
    writer.record(
        Packet("espn", game.game_id, observed, observed, provenance="synthetic"), events
    )
    return history


def test_live_context_cutoff(tmp_path):
    path = tmp_path / "box"
    path.mkdir()
    pl.DataFrame(
        schema={
            "game_id": pl.Int64,
            "team_id": pl.Int64,
            "yards_per_pass": pl.Float64,
            "yards_per_rush_attempt": pl.Float64,
        }
    ).write_parquet(path / "team_box.parquet")
    first_kickoff = datetime(2026, 10, 3, 12, tzinfo=UTC)
    available = first_kickoff + timedelta(hours=12)
    history = {
        "game_id": 1,
        "season": 2026,
        "home_id": 11,
        "away_id": 12,
        "neutral": True,
        "scheduled_utc": first_kickoff,
        "decision_at": first_kickoff - timedelta(minutes=90),
        "available_at": available,
        "home_score": 42,
        "away_score": 7,
    }
    pending = history | {
        "game_id": 2,
        "away_id": 13,
        "scheduled_utc": first_kickoff + timedelta(hours=4),
        "decision_at": first_kickoff + timedelta(hours=2, minutes=30),
        "available_at": None,
        "home_score": None,
        "away_score": None,
    }
    archive = pl.DataFrame([history, pending])
    for minute, expected in ((-1, 0.0), (0, 0.0), (1, 2.4)):
        cutoff = available + timedelta(minutes=minute)
        kickoff = cutoff + timedelta(minutes=90)
        baseline_row = pending | {
            "game_id": 3,
            "away_id": 12,
            "scheduled_utc": kickoff,
            "decision_at": cutoff,
        }
        reference = (
            strength.build(tmp_path, pl.DataFrame([history, pending, baseline_row]))
            .filter(pl.col("game_id") == 3)
            .row(0, named=True)
        )
        context = rebuild_context(
            tmp_path,
            archive,
            season=2026,
            game_id=3,
            home_id=11,
            away_id=12,
            kickoff=kickoff,
            neutral=True,
        )
        features = dict(context.features)
        assert context.cutoff == cutoff
        assert context.provenance == "reconstructed"
        assert context.history_at == reference.pop("history_at")
        assert context.history_at == (available if minute > 0 else None)
        assert features["elo_margin"] == pytest.approx(expected)
        reference.pop("game_id")
        assert features == reference


def test_live_presnap_model(tmp_path):
    game, packet = _fixture()
    game = replace(game, season=2026)
    packet["header"]["season"]["year"] = 2026
    packet["situation"]["snapId"] = "510"
    future = deepcopy(packet)
    future["situation"]["snapId"] = "511"
    future["situation"]["lastPlay"] = {"id": "510"}
    future["header"]["competitions"][0]["competitors"][0]["score"] = "7"
    upcoming = deepcopy(future["drives"]["current"]["plays"][0])
    upcoming.update(
        id="510", sequenceNumber="2", homeScore=7, scoringPlay=True, statYardage=69
    )
    future["drives"]["current"]["plays"].append(upcoming)

    journal = Journal(tmp_path, "model")
    with journal.writer() as writer:
        history = _write(writer, game, packet, 1)
        _write(writer, game, future, 2, history)
    prefix = reduce_game(
        journal.events(), game.game_id, at=ANCHOR + timedelta(seconds=1)
    )
    after = reduce_game(
        journal.events(), game.game_id, at=ANCHOR + timedelta(seconds=2)
    )
    assert prefix.reason is after.reason is None
    assert prefix.season == 2026 and prefix.home_score == 0 and after.home_score == 7
    assert after.last_play["home_score"] == 7

    run_id = "in_game/2025"
    run = {
        "id": run_id,
        "algorithm": "pre_snap_logistic",
        "features": in_game.FEATURES,
        "season": 2025,
        "train_seasons": [2024],
    }
    coefficients = {
        "algorithm": run["algorithm"],
        "columns": in_game.FEATURES,
        "weights": [0.0, 2.0, *([0.0] * 9)],
        "intercept": log(3),
    }
    directory = tmp_path / "zoo"
    zoo.publish(directory, {"runs": [run]}, {run_id: coefficients})
    pin = pin_model(directory, run_id, fit_available_at=ANCHOR - timedelta(days=1))
    context = demo_context(prefix)
    original = forecast_live(prefix, pin, context)
    assert original.home_probability == pytest.approx(0.75)
    assert original.model_id == run_id and original.model_digest == run["sha256"]
    assert (
        forecast_live(replace(prefix, last_play=after.last_play), pin, context)
        == original
    )
    assert (
        forecast_live(after, pin, context).home_probability > original.home_probability
    )
    late = pin_model(directory, run_id, fit_available_at=ANCHOR + timedelta(days=1))
    assert forecast_live(prefix, late, context).reason == "model_fit_not_available"
    corrupt = replace(pin, state=b"{}")
    assert (
        forecast_live(prefix, corrupt, context).reason
        == "invalid_live_model_or_features"
    )
    (directory / "models.zip").write_bytes(b"corrupt archive")
    with pytest.raises(ContractError, match="invalid_live_model"):
        pin_model(directory, run_id, fit_available_at=ANCHOR)


def test_live_state_freshness(tmp_path):
    game, packet = _fixture()
    prior = packet["drives"]["current"]["plays"][0]
    packet["situation"] = {
        "possession": game.home_id,
        "down": 2,
        "distance": 1,
        "yardsToEndzone": 69,
    }
    turnover = deepcopy(packet)
    turnover["drives"]["current"] = {
        "id": "2",
        "team": {"id": game.away_id},
        "plays": [],
    }
    turnover["drives"]["previous"] = [packet["drives"]["current"]]
    turnover["situation"] = {
        "possession": game.away_id,
        "down": 1,
        "distance": 10,
        "yardsToEndzone": 31,
        "lastPlay": {"id": prior["id"]},
    }
    no_score = deepcopy(turnover)
    del no_score["header"]["competitions"][0]["competitors"][0]["score"]
    extra = deepcopy(turnover)
    extra["header"]["competitions"][0]["status"]["period"] = 5
    journal = Journal(tmp_path, "live-state")
    with journal.writer() as writer:
        history = _write(writer, game, packet, 1)
        history = _write(writer, game, turnover, 2, history)
        history = _write(writer, game, no_score, 3, history)
        _write(writer, game, extra, 4, history)
    before = reduce_game(
        journal.events(), game.game_id, at=ANCHOR + timedelta(seconds=1)
    )
    after = reduce_game(
        journal.events(), game.game_id, at=ANCHOR + timedelta(seconds=2)
    )
    assert before.reason is after.reason is None
    assert (
        before.seconds_remaining,
        before.yards_to_goal,
        before.spot,
        before.offense_home,
    ) == (2400, 69, 31, True)
    assert (
        after.seconds_remaining,
        after.yards_to_goal,
        after.spot,
        after.offense_home,
    ) == (2400, 31, 31, False)
    assert before.snap_id != after.snap_id and after.drive_id == "2"
    assert after.last_play["play_id"] == prior["id"]
    assert (
        before.distance == 1
    )  # The current situation supplies the next-snap distance.
    assert (
        reduce_game(
            journal.events(), game.game_id, at=ANCHOR + timedelta(seconds=3)
        ).reason
        == "missing_score"
    )
    assert (
        reduce_game(
            journal.events(), game.game_id, at=ANCHOR + timedelta(seconds=4)
        ).reason
        == "overtime"
    )
    cutoff = journal.events(as_of=(after.known_at, after.seq))
    now = ANCHOR + timedelta(seconds=18)
    assert reduce_game(cutoff, game.game_id, at=now).reason == "stale_response"
    recent = reduce_game(cutoff, game.game_id, at=now, latest_receipt=now)
    assert recent.reason is None and recent.snap_id == after.snap_id


def test_live_state_fallback_requires_agreement_and_preserves_history(tmp_path):
    game, packet = _fixture()
    packet.pop("situation", None)
    conflict = deepcopy(packet)
    conflict["drives"]["current"]["plays"][0]["homeScore"] = 7
    overtime = deepcopy(packet)
    overtime["header"]["competitions"][0]["status"]["period"] = 5
    journal = Journal(tmp_path, "fallback")
    with journal.writer() as writer:
        history = _write(writer, game, packet, 1)
        history = _write(writer, game, conflict, 2, history)
        _write(writer, game, overtime, 3, history)
    events = journal.events()
    old = reduce_game(events, game.game_id, at=ANCHOR + timedelta(seconds=1))
    invalid = reduce_game(events, game.game_id, at=ANCHOR + timedelta(seconds=2))
    extra = reduce_game(events, game.game_id, at=ANCHOR + timedelta(seconds=3))
    stale = reduce_game(
        journal.events(as_of=(old.known_at, old.seq)),
        game.game_id,
        at=ANCHOR + timedelta(seconds=17),
    )
    assert (old.reason, old.home_score, old.distance, old.spot) == (None, 0, 4, 31)
    assert (invalid.reason, invalid.home_score, invalid.spot) == (
        "conflicting_play_end",
        0,
        None,
    )
    assert extra.reason == "overtime"
    assert stale.reason == "stale_response" and stale.last_play == old.last_play
    assert stale.spot == old.spot


def test_live_game_dashboard(tmp_path):
    fixtures = game_rows()[:3]
    games = espn.parse_scoreboard(
        {"events": fixtures}, espn.scoreboard_requests(SLATE)[0]
    )
    by_id = {row["id"]: row for row in fixtures}
    journal = Journal(tmp_path, "fixture-slate")
    with journal.writer() as writer:
        for tick, game in enumerate(games):
            _write(writer, game, play_packet(by_id[game.game_id]), tick * 2)
    app = lab.DemoLab(tmp_path)
    with lab.serve(app, 0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        try:
            with (
                sync_playwright() as playwright,
                playwright.chromium.launch() as browser,
            ):
                for width, height in ((1360, 900), (375, 812)):
                    with browser.new_context(
                        viewport={"width": width, "height": height}
                    ) as browser_context:
                        _inspect_live_browser(
                            browser_context,
                            origin,
                            journal,
                            games,
                            by_id,
                            tick=10 + 20 * int(width == 375),
                        )
        finally:
            server.shutdown()
            worker.join()


def _inspect_live_browser(browser_context, origin, journal, games, by_id, *, tick):
    errors, external, details = [], [], []
    page = browser_context.new_page()
    page.on("pageerror", lambda error: errors.append(str(error)))

    def tracked(request):
        if not request.url.startswith(origin + "/"):
            external.append(request.url)
        if "/api/live/game?" in request.url:
            details.append(request.url)

    page.on("request", tracked)
    game = games[0]
    packet = play_packet(by_id[game.game_id])
    with journal.writer() as writer:
        for item in games:
            _write(writer, item, play_packet(by_id[item.game_id]), tick)
    page.goto(origin + "/#games")
    page.get_by_role("button", name="Live", exact=True).click()
    matches = page.locator("#liveMatchups [data-live-game]")
    expect(matches).to_have_count(3)
    expect(page.locator("#liveGameFilter")).to_have_value("active")
    assert not details
    expect(matches.first).to_contain_text("In progress")
    expect(matches.first).to_contain_text("14:54")
    matches.nth(1).click()
    expect(page.locator("#liveTitle")).to_contain_text("Example School 4")
    page.get_by_role("button", name="Change game").click()
    matches.first.click()
    expect(page.locator("#liveTitle")).to_contain_text("Example School 2")
    expect(page.locator("#liveNextSnap")).to_contain_text("75.0%")
    expect(page.locator("#liveTiming")).to_have_text("Live timing unverified")
    original_play = page.locator("#livePlayList [data-live-play]").first
    original_play.click()
    expect(page.locator("#liveField")).to_contain_text("14:54")
    page.locator("#liveModel").select_option("demo/in_game_alternate/2025")
    expect(page.locator("#liveNextSnap")).to_contain_text("66.7%")
    expect(original_play).to_have_attribute("aria-current", "step")
    bad_at = ANCHOR + timedelta(seconds=tick + 2)
    with journal.writer() as writer:
        writer.record(
            Packet(
                "espn",
                game.game_id,
                bad_at,
                bad_at,
                status="timeout",
                provenance="synthetic",
            )
        )
    expect(page.locator("#liveNextSnap")).to_contain_text("paused", ignore_case=True)
    expect(page.locator("#liveNextSnap")).to_contain_text("66.7%")
    with journal.writer() as writer:
        updated = deepcopy(packet)
        prior = updated["drives"]["current"]["plays"][0]
        new_play = deepcopy(prior)
        new_play["id"] = prior["id"] + "2"
        new_play["sequenceNumber"] = "2"
        new_play["clock"]["displayValue"] = "14:31"
        new_play["text"] = "Six-yard run"
        new_play["start"] = deepcopy(prior["end"])
        new_play["end"]["yardLine"] = 37
        new_play["end"]["down"] = 1
        new_play["end"]["distance"] = 10
        new_play["end"]["yardsToEndzone"] = 63
        updated["drives"]["current"]["plays"].append(new_play)
        updated["situation"] = {
            **updated["situation"],
            "down": 1,
            "distance": 10,
            "yardsToEndzone": 63,
            "yardLine": 37,
            "lastPlay": {"id": new_play["id"]},
        }
        updated["header"]["competitions"][0]["status"]["displayClock"] = "14:31"
        _write(writer, game, updated, tick + 4)
    expect(page.locator("#liveNextSnap")).not_to_contain_text(
        "paused", ignore_case=True
    )
    page.locator("#followLive").click()
    expect(page.locator("#liveView")).to_contain_text("Current situation")
    expect(page.locator("#liveField")).to_contain_text("14:31")
    expect(page.locator("#livePlayList [data-live-play]")).to_have_count(2)
    assert not errors and not external
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
