import json
import re
from datetime import UTC, datetime
from math import log
from threading import Thread
from urllib.parse import urlsplit
from urllib.request import urlopen

import polars as pl
import pytest
from playwright.sync_api import expect, sync_playwright

from satlab import lab
from satlab.core import zoo
from satlab.domains.cfb import in_game

VT, MIA = 259, 2390
SEASON, GAME = 2025, 123
NO_PLAY = (
    "Miami rush right for 5 yards gain. PENALTY MIA Holding (#63) 10 yards "
    'from VT 24 to VT 34. NO PLAY. <img src="/fixture-unexpected" alt="literal markup">'
)


def _write(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


@pytest.fixture(scope="module")
def play_server(tmp_path_factory):
    root = tmp_path_factory.mktemp("m00")
    archive = root / "data" / "sportsdataverse"
    tables = root / "verified" / "fixture" / "tables"
    football = tables / "football"
    output = root / "output"
    key = {"season": SEASON, "game_id": GAME}
    teams = {"home_id": VT, "away_id": MIA}
    _write(
        pl.DataFrame(
            {**key, **teams, "scheduled_utc": datetime(2025, 9, 6, 17, tzinfo=UTC)}
        ),
        football / "games.parquet",
    )
    _write(
        pl.DataFrame({**key, "home_score": 14, "away_score": 10}),
        football / "labels.parquet",
    )
    _write(
        pl.DataFrame({**key, "play_rows": 9, "drive_rows": 0}),
        football / "coverage.parquet",
    )
    _write(
        pl.DataFrame(
            {
                **key,
                **teams,
                "home_team": "Virginia Tech",
                "away_team": "Miami",
                "neutral_site": False,
            }
        ),
        archive / "espn_cfb_schedules" / "schedule.parquet",
    )
    _write(
        pl.DataFrame(
            {
                "team_id": [VT, MIA],
                "abbreviation": ["VT", "MIA"],
                "color": ["630031", "005030"],
            }
        ),
        archive / "espn_cfb_teams" / f"cfb_teams_{SEASON}.parquet",
    )
    common = {**key, "game_play_number": [1, 2, 3, 4, 5, 6, 7, 8, 10]}
    ids = [f"p{number}" for number in common["game_play_number"]]
    _write(
        pl.DataFrame(
            {
                **common,
                "source_play_id": ids,
                "period": [2] * 5 + [3] * 4,
                "clock_minutes": [9, 9, 8, 7, 7, 15, 14, 14, 13],
                "clock_seconds": [16, 0, 45, 30, 0, 0, 50, 30, 50],
                "start_home_score": 7,
                "start_away_score": 3,
                "start_down": [1, 2, 2, 1, 2, None, None, 4, 1],
                "start_distance": [10, 3, 13, 10, 13, None, None, 10, 10],
                "pos_team_id": [MIA, MIA, MIA, VT, VT, VT, None, MIA, VT],
                "def_pos_team_id": [VT, VT, VT, MIA, MIA, MIA, None, VT, MIA],
                "start_yards_to_endzone": [31, 24, 34, 52, 55, 65, None, 75, 65],
                "stat_yardage": [7, 10, 14, -3, 25, 65, None, 40, 65],
                "orig_play_type": [
                    "Rush",
                    "Penalty",
                    "Pass Interception",
                    "Sack",
                    "Pass Interception",
                    "Kickoff",
                    "Pass Incompletion",
                    "Punt",
                    "Passing Touchdown",
                ],
                "drive_id": ["1", "1", "1", "2", "2", "3", None, "3", "4"],
            }
        ),
        football / "plays.parquet",
    )
    _write(
        pl.DataFrame(
            {
                **common,
                "id": ids,
                "start.team.id": [MIA, MIA, MIA, VT, VT, VT, None, MIA, VT],
                "end.team.id": [MIA, MIA, VT, VT, MIA, MIA, None, VT, VT],
                "start.yardLine": [31, 24, 34, 48, 45, 35, None, 75, 35],
                "end.yardLine": [24, 34, 48, 45, 73, 75, None, 35, 100],
                "kickoff_play": [False] * 5 + [True] + [False] * 3,
                "type.text": [
                    "Rush",
                    "Penalty",
                    "Pass Interception",
                    "Sack",
                    "Pass Interception",
                    "Kickoff",
                    "Pass Incompletion",
                    "Punt",
                    "Passing Touchdown",
                ],
                "text": [
                    "Miami rush left for 7 yards. PENALTY VT Offside declined.",
                    NO_PLAY,
                    "Miami pass intercepted by Virginia Tech at the VT 48.",
                    "Virginia Tech quarterback sacked for a loss of 3 yards.",
                    "Virginia Tech pass intercepted by Miami, returned for a touchdown. NO PLAY.",
                    "Virginia Tech kickoff, touchback.",
                    "Pass incomplete near the Miami sideline.",
                    "Miami punts 40 yards to the VT 35.",
                    "Virginia Tech completes a 65-yard touchdown pass.",
                ],
                "homeScore": [7] * 8 + [13],
                "awayScore": [3, 3, 3, 3, 9, 3, 3, 3, 3],
                "scoring_play": [False] * 4 + [True, False, False, False, True],
                "isTurnover": [False, False, True, False, True] + [False] * 4,
                "turnover_vec": [False, False, True, False, True] + [False] * 4,
                "EPA": 0.0,
                "penalty_no_play": [False, True, False, False, True] + [False] * 4,
                "penalty_negated_play": [False, True, False, False, True] + [False] * 4,
                "penalty_team_id": [VT, MIA] + [None] * 7,
                "penalty_detail": ["Offside", "Holding"] + [None] * 7,
                "penalty_enforcement": ["declined", "no_play"] + [None] * 7,
                "yds_penalty": [None, 10] + [None] * 7,
                "penalty_spot_yardline": [None, 34] + [None] * 7,
                "penalty_spot_side": [None, "home"] + [None] * 7,
            }
        ),
        archive / "espn_cfb_pbp" / f"play_by_play_{SEASON}.parquet",
    )
    for file, fields in (
        ("box/team_box.parquet", {"team_id": pl.Int64}),
        (
            "box/player_box.parquet",
            {"team_id": pl.Int64, "athlete_id": pl.Int64, "category": pl.String},
        ),
        ("football/drives.parquet", {"drive_id": pl.String}),
    ):
        _write(
            pl.DataFrame(schema={"season": pl.Int64, "game_id": pl.Int64, **fields}),
            tables / file,
        )
    for model, probability in [("elo", 0.41), ("t02", 0.58)]:
        _write(
            pl.DataFrame(
                {**key, "prediction": 2.0, "target": 4, "win_probability": probability}
            ),
            output
            / "predictions"
            / "margin"
            / str(SEASON)
            / "full"
            / f"{model}.parquet",
        )

    _write(
        pl.DataFrame({**key, "elo_margin": 0.0, "home_field": 0.0}),
        output / "margin.parquet",
    )
    model_id = f"in_game/{SEASON}"
    away_first_down, home_first_down = log(2 / 3), log(13 / 7)
    coefficients = {
        "possession": (home_first_down - away_first_down) / 2,
        "down2": away_first_down - log(1 / 3),
    }
    state = {
        "algorithm": "pre_snap_logistic",
        "columns": in_game.FEATURES,
        "weights": [coefficients.get(feature, 0) for feature in in_game.FEATURES],
        "intercept": (home_first_down + away_first_down) / 2,
    }
    zoo.publish(
        output / "zoo" / "in_game",
        {
            "snapshot": "fixture",
            "runs": [
                {
                    "id": model_id,
                    "season": SEASON,
                    "features": state["columns"],
                    "algorithm": state["algorithm"],
                    "train_seasons": [2024],
                    "eval_games": 1,
                    "log_loss": 0.5,
                    "brier": 0.2,
                }
            ],
        },
        {model_id: state},
    )

    # Assemble the real query and HTTP layers over this fixture. Lab startup also
    # verifies a complete training batch, which this single archive game omits.
    app = lab.Lab.__new__(lab.Lab)
    app.output = output
    app.explorer = lab.Explorer(tables, archive.parent, output)
    app.token = "fixture-token"
    app.saved = lab.LocalZoo(output / "zoo", "fixture")
    app.jobs = lab.Jobs(output / "jobs", None)
    zoo.publish(
        output / "zoo",
        {
            "snapshot": "fixture",
            "tasks": {"margin": {"label": "Margin", "primary": "mae"}},
            "metrics": {},
            "summary": [],
            "runs": [
                {
                    "id": "elo",
                    "task": "margin",
                    "model": "elo",
                    "pool": "full",
                    "season": SEASON,
                    "features": [],
                    "algorithm": "mean",
                    "metrics": {"mae": 4.0},
                }
            ],
        },
        {"elo": {"algorithm": "mean", "columns": [], "constant": 2.0}},
    )
    with lab.serve(app, 0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()
            app.jobs.worker.shutdown()


def _plays(origin):
    with urlopen(f"{origin}/api/plays?game_id={GAME}", timeout=5) as response:
        return json.load(response)["plays"]


def test_play_summary_nullified_rush(play_server):
    _, play, *_ = _plays(play_server)
    summary = play["summary"]
    assert (summary["action"], summary["result"]) == ("Rush", "No play")
    assert summary["no_play"] is True
    assert summary["gain"] is None
    assert summary["before"] == {
        "team_id": MIA,
        "spot": 24,
        "home_score": 7,
        "away_score": 3,
    }
    assert summary["after"] == {
        "team_id": MIA,
        "spot": 34,
        "home_score": 7,
        "away_score": 3,
    }
    assert summary["penalty"] == {
        "status": "accepted",
        "name": "Holding",
        "team_id": MIA,
        "yards": 10,
        "spot": 34,
    }
    assert summary["scoring"] is False and summary["turnover"] is False
    assert play["text"] == NO_PLAY and "5 yards gain" in play["text"]


def test_play_summary_result_variants(play_server):
    declined, _, intercepted, sack, nullified, kickoff, unknown, punt, touchdown = (
        play["summary"] for play in _plays(play_server)
    )
    assert declined["penalty"]["status"] == "declined"
    assert declined["gain"] == 7 and declined["after"]["spot"] == 24
    assert declined["before"]["team_id"] == declined["after"]["team_id"] == MIA
    assert intercepted["result"] == "Interception" and intercepted["turnover"] is True
    assert intercepted["before"]["team_id"] == MIA
    assert intercepted["after"]["team_id"] == VT and intercepted["after"]["spot"] == 48
    assert intercepted["gain"] is None
    assert sack["action"] == "Sack" and sack["gain"] == -3
    assert nullified["result"] == "No play" and nullified["turnover"] is False
    assert nullified["gain"] is None and nullified["scoring"] is False
    assert nullified["after"] == {
        "team_id": VT,
        "spot": None,
        "home_score": 7,
        "away_score": 3,
    }
    assert kickoff["action"] == "Kickoff" and kickoff["before"]["team_id"] is None
    assert (kickoff["kicking_team_id"], kickoff["receiving_team_id"]) == (VT, MIA)
    assert kickoff["after"]["spot"] == 75 and kickoff["gain"] is None
    assert unknown["before"]["team_id"] is None and unknown["after"]["team_id"] is None
    assert unknown["before"]["spot"] is None and unknown["after"]["spot"] is None
    assert unknown["result"] == "Pass incomplete"
    assert punt["action"] == "Punt" and punt["gain"] is None
    assert (punt["kicking_team_id"], punt["receiving_team_id"]) == (MIA, VT)
    assert punt["after"]["spot"] == 35 and punt["turnover"] is False
    assert touchdown["action"] == "Pass" and touchdown["result"] == "Touchdown"
    assert touchdown["gain"] == 65 and touchdown["scoring"] is True
    assert touchdown["after"]["home_score"] == 13


def test_play_summary_dashboard(play_server):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            for width, height in [(1360, 900), (375, 812)]:
                with browser.new_context(
                    viewport={"width": width, "height": height}
                ) as context:
                    _check_dashboard(context, play_server)
        finally:
            browser.close()


def test_archive_link_restores_play_and_pregame_model(play_server):
    with sync_playwright() as playwright, playwright.chromium.launch() as browser:
        page = browser.new_page()
        page.goto(play_server + "/#games")
        # Search results are immediately usable on the archive page.
        page.locator(f"#matches [data-game='{GAME}']").click()
        expect(page.locator("#selectedPlay")).to_contain_text("+7 yd")
        page.get_by_role("button", name="Change model").click()
        page.locator("[data-key='elo']").click()
        page.get_by_role("slider", name="Jump to play").fill("2")
        expect(page.locator("#selectedPlay")).to_contain_text("Interception")
        expect(page.locator("#selectedPlay")).to_contain_text("−40.0 pp")
        page.reload()
        expect(page.locator("#selectedPlay")).to_contain_text("Interception")
        expect(page.locator("#before")).to_contain_text("41.0%")
        expect(page.get_by_role("slider", name="Jump to play")).to_have_value("2")
        page.get_by_role("link", name="Models", exact=True).click()
        expect(page.get_by_role("link", name="Models", exact=True)).to_have_attribute(
            "aria-current", "page"
        )
        page.go_back()
        expect(page.locator("#selectedPlay")).to_contain_text("Interception")


def _check_dashboard(context, origin):
    page = context.new_page()
    page.set_default_timeout(3000)
    game_requests, external_requests, errors = [], [], []

    def record_request(request):
        path = urlsplit(request.url).path
        if path in {"/api/game", "/api/plays"}:
            game_requests.append(path)

    def allow_loopback(route):
        if route.request.url.startswith(origin + "/"):
            route.continue_()
        else:
            external_requests.append(route.request.url)
            route.abort()

    context.route("**/*", allow_loopback)
    page.on("request", record_request)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(origin + "/#games")
    expect(page.get_by_role("heading", name="Choose a game")).to_be_visible()
    expect(page.locator("svg.turf")).to_have_count(0)
    page.get_by_role("searchbox", name="School or matchup").fill("Miami")
    page.locator(f"#matches [data-game='{GAME}']").click()
    expect(page.locator("svg.turf")).to_be_visible()
    expect(page.get_by_role("heading", name="Win chances")).to_be_visible()
    expect(page.locator("#before")).to_contain_text("58.0%")
    page.get_by_role("button", name="Change model").click()
    page.locator("[data-key='elo']").click()
    expect(page.locator("#before")).to_contain_text("41.0%")
    model = page.locator("#currentModel b").inner_text()

    feed = page.locator("#feed [data-play]")
    expect(feed).to_have_count(9)
    normal, penalty = feed.nth(0), feed.nth(1)
    expect(normal.locator(".play-meta")).to_have_text("Q2 9:16")
    expect(normal.locator(".play-headline")).to_contain_text(
        re.compile(r"← MIA.*Rush.*\+7 yd", re.DOTALL)
    )
    expect(normal.locator(".play-context")).to_have_text("1st & 10 · Start VT 31")
    expect(normal).not_to_contain_text("rush left for 7 yards")
    expect(penalty.locator(".play-headline")).to_contain_text(
        re.compile(r"← MIA.*Rush.*No play", re.DOTALL)
    )
    expect(penalty.locator(".play-consequence")).to_have_text(
        "Holding on MIA · 10 yd · ball at VT 34"
    )
    expect(penalty).not_to_contain_text("5 yards gain")
    expect(penalty.locator(".play-credit")).to_have_count(0)
    expect(feed.nth(2)).to_contain_text("MIA → VT · Interception")
    expect(feed.nth(3)).to_contain_text("Sack")
    expect(feed.nth(4)).not_to_contain_text(
        re.compile("Turnover|Touchdown|Interception", re.IGNORECASE)
    )
    expect(feed.nth(5)).to_contain_text("Kicking VT · Receiving MIA")
    expect(feed.nth(6)).to_contain_text("Possession unknown")
    expect(feed.nth(6)).to_contain_text("Pass incomplete")
    expect(feed.nth(7)).to_contain_text("Punt")
    expect(feed.nth(8)).to_contain_text("Touchdown")

    marker = page.locator('[data-marker="ball"]')
    gain = page.locator('[data-marker="gain"]')
    expect(marker).to_have_attribute("data-spot", "24")
    expect(gain).to_have_count(1)
    page.locator("#playList summary").click()
    page.locator("#period").select_option("2")
    expect(feed).to_have_count(5)
    original = normal.element_handle()
    scores = page.locator(
        ".scoreboard > div:first-child b, .scoreboard > div:last-child b"
    )
    expect(scores).to_have_text(["7", "3"])
    expect(page.locator("#position")).to_have_text("Play 1 of 5")
    expect(page.get_by_text("Final score and team totals")).to_be_visible()
    assert sorted(game_requests) == ["/api/game", "/api/plays"]

    page.locator("#next").press("Enter")
    expect(penalty).to_have_attribute("aria-current", "step")
    expect(page.locator("#position")).to_have_text("Play 2 of 5")
    expect(marker).to_have_attribute("data-spot", "34")
    expect(gain).to_have_count(0)
    expect(scores).to_have_text(["7", "3"])
    expect(page.locator("#selectedPlay")).to_contain_text("No play")
    disclosure = page.get_by_text("Full description", exact=True)
    source = page.get_by_text(NO_PLAY, exact=True)
    expect(source).to_be_hidden()
    disclosure.press("Enter")
    expect(source).to_be_visible()
    expect(disclosure).to_be_focused()
    expect(page.locator('img[src="/fixture-unexpected"]')).to_have_count(0)
    assert page.evaluate("document.documentElement.scrollWidth === window.innerWidth")
    disclosure.press("Space")
    expect(source).to_be_hidden()
    expect(disclosure).to_be_focused()
    expect(penalty).to_have_attribute("aria-current", "step")
    expect(page.locator("#period")).to_have_value("2")
    expect(page.locator("#currentModel b")).to_have_text(model)
    expect(page.locator("#before")).to_contain_text("41.0%")
    assert original.evaluate(
        "row => row === document.querySelector('#feed [data-play]')"
    )

    selected = page.locator("#selectedPlay .play-win-change")
    turnover = feed.nth(2)
    delta = re.compile(r"75\.0%.*35\.0%.*[−-]40\.0 pp", re.DOTALL)
    turnover.click()
    expect(marker).to_have_attribute("data-spot", "48")
    expect(gain).to_have_count(0)
    expect(selected).to_contain_text("MIA win chance")
    expect(selected).to_contain_text(delta)
    expect(turnover.locator(".play-win-change")).to_contain_text(delta)
    page.locator("#possession").select_option(str(MIA))
    expect(feed).to_have_count(3)
    turnover.click()
    expect(selected).to_contain_text(delta)
    page.locator("#possession").select_option("")
    feed.nth(4).click()
    expect(selected).to_contain_text(
        re.compile("unavailable|no estimate", re.IGNORECASE)
    )
    expect(selected).not_to_contain_text(" pp")
    page.locator("#period").select_option("3")
    feed.nth(2).click()
    expect(selected).to_contain_text("Gap in play records")
    expect(selected).not_to_contain_text(" pp")
    assert sorted(game_requests) == ["/api/game", "/api/plays"]
    assert not external_requests and not errors
