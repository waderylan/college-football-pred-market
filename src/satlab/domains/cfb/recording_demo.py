"""Deterministic invented football packets for the recorder and loopback demo."""

import json
import sqlite3
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

from satlab.core.recording import Recorder, Settings, recording_id

SLATE = date(2026, 1, 1)
ANCHOR = datetime(2026, 1, 1, 22, tzinfo=UTC)
SCENARIO = "saturday"
PLAY = "8100000101"
PAPER_MODEL = "fixture-winner-v1"


def _paper_packets(
    recorder, writer, game, ticker, book, *, settle=False, comparison=False
):
    from satlab.core.journal import Event, Packet
    from satlab.core.store import canonical_json
    from satlab.domains.cfb.live_state import reduce_game
    from satlab.markets.feeds.kalshi import parse_book

    def offer(size):
        at = recorder.now()
        book["orderbook_fp"]["no_dollars"] = [["0.42", size]]
        event = replace(parse_book(ticker, book, game_id=game), event_at=at)
        recorder._commit(
            writer,
            f"paper-quote-{size}",
            json.dumps(book).encode(),
            at,
            [event],
            source="kalshi",
            provenance="synthetic",
        )
        return at

    decision_at = offer("5")
    events = recorder.journal.events()
    state = reduce_game(events, game, at=decision_at)
    body = {
        "model_id": "Fixture winner",
        "model_digest": PAPER_MODEL,
        "probability": "0.66",
        "horizon": "presnap",
        "snap_id": state.snap_id,
        "state_seq": state.seq,
        "decision_seq": events[-1]["seq"],
        "produced_at": decision_at,
        "inputs": ["score", "clock"],
        "training_period": "Synthetic fixture",
    }
    forecasts = [(game, body)]
    if comparison:
        other = next(
            row
            for row in events
            if row["kind"] == "game" and row["game_id"] == "81000002"
        )
        alternate = body | {
            "model_id": "Fixture winner alternate",
            "model_digest": "fixture-winner-v2",
            "probability": "0.64",
        }
        forecasts.extend(
            [
                (game, alternate),
                (
                    other["game_id"],
                    body
                    | {
                        "snap_id": None,
                        "state_seq": other["seq"],
                        "horizon": "pregame",
                    },
                ),
                (
                    other["game_id"],
                    alternate
                    | {
                        "snap_id": None,
                        "state_seq": other["seq"],
                        "horizon": "pregame",
                    },
                ),
            ]
        )
    with sqlite3.connect(recorder.journal.path.with_name("forecasts.sqlite")) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS forecasts (
                   key TEXT PRIMARY KEY, game_id TEXT NOT NULL, horizon TEXT NOT NULL,
                   model_id TEXT NOT NULL, probability REAL, decision_seq INTEGER NOT NULL,
                   body TEXT NOT NULL)""")
        db.executemany(
            "INSERT OR IGNORE INTO forecasts VALUES(?,?,?,?,?,?,?)",
            [
                (
                    f"{game_id}:{row['model_digest']}",
                    game_id,
                    row["horizon"],
                    row["model_id"],
                    float(row["probability"]),
                    row["decision_seq"],
                    canonical_json(row),
                )
                for game_id, row in forecasts
            ],
        )
    recorder.now()
    offer("3")
    if settle:
        at = recorder.now()
        final = next(
            row["payload"]
            for row in reversed(events)
            if row["game_id"] == game and row["kind"] == "game_state"
        )
        recorder._commit(
            writer,
            "paper-final",
            None,
            at,
            [
                Event(
                    "game_state",
                    game,
                    final | {"lifecycle": "final", "home_score": 28, "away_score": 14},
                    game_id=game,
                ),
            ],
            provenance="synthetic",
        )
        at = recorder.now()
        recorder._commit(
            writer,
            "paper-settlement",
            None,
            at,
            [
                Event(
                    "settlement",
                    ticker,
                    {"result": "yes", "status": "settled", "settlement_value": "1"},
                    game_id=game,
                    contract_id=ticker,
                    event_at=at,
                ),
            ],
            source="kalshi",
            provenance="synthetic",
        )
        if comparison:
            at = ANCHOR + timedelta(hours=3)
            writer.record(
                Packet("espn", "paper-unquoted-final", at, at, provenance="synthetic"),
                [
                    Event(
                        "game_state",
                        other["game_id"],
                        other["payload"]
                        | {
                            "lifecycle": "final",
                            "home_score": 14,
                            "away_score": 28,
                        },
                        game_id=other["game_id"],
                    ),
                ],
            )


def game_rows():
    rows = []
    for index in range(13):
        game_id = str(81000001 + index)
        kickoff = ANCHOR + timedelta(minutes=5 * index)
        if index == 12:
            kickoff += timedelta(hours=5)
        teams = [
            {
                "id": str(910 + index * 2 + side),
                "homeAway": name,
                "score": "0",
                "team": {
                    "id": str(910 + index * 2 + side),
                    "displayName": f"Example School {index * 2 + side + 1}",
                    "groups": {"id": "81" if index == 11 and side == 1 else "80"},
                },
            }
            for side, name in enumerate(("home", "away"))
        ]
        state = {
            "type": {"name": "STATUS_IN_PROGRESS", "state": "in", "completed": False},
            "period": 1,
            "displayClock": "14:54",
        }
        competition = {
            "id": game_id,
            "date": kickoff.isoformat(),
            "competitors": teams,
            "status": state,
            "neutralSite": False,
        }
        rows.append(
            {
                "id": game_id,
                "date": kickoff.isoformat(),
                "season": {"year": 2025},
                "status": state,
                "competitions": [competition],
            }
        )
    return rows


def play_packet(game, *, text="Rush for 6 yards", complete=True, omit=False):
    competition = game["competitions"][0]
    offense = competition["competitors"][0]["id"]
    plays = (
        []
        if omit
        else [
            {
                "id": PLAY,
                "sequenceNumber": "1",
                "text": text,
                "type": {"text": "Rush"},
                "period": {"number": 1},
                "clock": {"displayValue": "14:54"},
                "start": {
                    "team": {"id": offense},
                    "down": 1,
                    "distance": 10,
                    "yardLine": 25,
                    "yardsToEndzone": 75,
                },
                "end": {
                    "team": {"id": offense},
                    "down": 2,
                    "distance": 4,
                    "yardLine": 31,
                    "yardsToEndzone": 69,
                },
                "homeScore": 0,
                "awayScore": 0,
                "statYardage": 6,
                "scoringPlay": False,
            },
        ]
    )
    return {
        "header": {
            "id": game["id"],
            "season": game["season"],
            "competitions": [competition],
        },
        "situation": {
            "possession": offense,
            "down": 2,
            "distance": 4,
            "yardsToEndzone": 69,
            "yardLine": 31,
            "driveId": "1",
            "lastPlay": {"id": PLAY},
        },
        "drives": {
            "complete": complete,
            "previous": [],
            "current": {"id": "1", "team": {"id": offense}, "plays": plays},
        },
    }


def _scoring_packet(packet):
    updated = deepcopy(packet)
    competition = updated["header"]["competitions"][0]
    competition["competitors"][0]["score"] = "7"
    competition["status"]["displayClock"] = "14:28"
    plays = updated["drives"]["current"]["plays"]
    prior = plays[-1]
    play = deepcopy(prior)
    play.update(
        id=prior["id"] + "2",
        sequenceNumber="2",
        text="69-yard touchdown pass",
        type={"text": "Passing Touchdown"},
        clock={"displayValue": "14:28"},
        start=deepcopy(prior["end"]),
        homeScore=7,
        scoringPlay=True,
        statYardage=69,
    )
    play["end"].update(yardLine=100, yardsToEndzone=0, down=0, distance=0)
    plays.append(play)
    updated["situation"].update(
        down=0, distance=0, yardLine=100, yardsToEndzone=0, lastPlay={"id": play["id"]}
    )
    return updated


def demo(home, key, *, hold=False, wait=None, scenario=SCENARIO):
    from satlab.domains.cfb import espn
    from satlab.markets.feeds.kalshi import parse_book
    from satlab.markets.matching import match_market

    key = recording_id(key)
    clock = iter(ANCHOR + timedelta(seconds=i) for i in range(300))
    recorder = Recorder(home, key, Settings(retain_espn=True), now=lambda: next(clock))
    if scenario not in (SCENARIO, "replay", "paper", "portfolio", "experiment"):
        raise ValueError("Unknown recording demo")
    manifest = {"scenario": scenario, "date": SLATE.isoformat(), "version": 3}
    existing = recorder.journal.status()
    if existing["state"] == "stopped":
        with recorder.journal.writer(manifest):
            pass
        return recorder.journal.status() | {"scenario": scenario}
    groups = []
    game_rows_by_id = {game["id"]: game for game in game_rows()}
    with recorder.journal.writer(manifest) as writer:
        for index, request in enumerate(espn.scoreboard_requests(SLATE)):
            if writer.should_stop():
                break
            events = [
                g
                for g in game_rows_by_id.values()
                if datetime.fromisoformat(g["date"]).date() == request.utc_date
                and (request.group == 80 or g["id"] == "81000012")
            ]
            payload = {"events": events}
            groups.append(espn.parse_scoreboard(payload, request))
            inventory = espn.reconcile_scoreboards(groups)
            recorder._commit(
                writer,
                f"demo-scoreboard-{index}",
                json.dumps(payload).encode(),
                recorder.now(),
                [espn.game_event(g) for g in inventory],
                provenance="synthetic",
            )
        else:
            first = min(inventory, key=lambda g: g.game_id)
            ticker = "DEMO-FOOTBALL-HOME"
            match, issue = match_market(
                inventory,
                {
                    "venue": "kalshi",
                    "contract_id": ticker,
                    "group_id": "DEMO-FOOTBALL",
                    "home_id": "school-a",
                    "away_id": "school-b",
                    "team_id": "school-a",
                    "side": "home",
                    "season": first.season,
                    "kickoff": first.kickoff.isoformat(),
                    "period": "full_game",
                    "overtime_policy": "include",
                    "push_terms": "none",
                    "void_terms": "refund",
                    "currency": "USD",
                    "settlement_authority": "Fixture result",
                    "rules_source": "https://kalshi.com/markets/demo",
                    "rules_text": "Synthetic contract. Full game winner including overtime.",
                    "mapping_revision": "fixture-1",
                },
                {
                    "espn": {first.home_id: "a", first.away_id: "b"},
                    "kalshi": {"school-a": "a", "school-b": "b"},
                },
            )
            if issue or match is None:
                raise ValueError("Demo contract failed validation")
            recorder._commit(
                writer,
                "demo-market",
                None,
                recorder.now(),
                [match],
                source="kalshi",
                provenance="synthetic",
            )
            book = {
                "orderbook_fp": {
                    "yes_dollars": [["0.40", "2"]],
                    "no_dollars": [["0.42", "3"]],
                }
            }
            recorder._commit(
                writer,
                "demo-book",
                json.dumps(book).encode(),
                recorder.now(),
                [parse_book(ticker, book, game_id=first.game_id)],
                source="kalshi",
                provenance="synthetic",
            )
            payload = play_packet(game_rows_by_id[first.game_id])
            summary = espn.parse_summary(payload, first)
            items, cursor = espn.summary_events(summary, None)
            recorder._commit(
                writer,
                "demo-summary",
                json.dumps(payload).encode(),
                recorder.now(),
                items,
                cursor={"history": {first.game_id: cursor}},
                provenance="synthetic",
            )
            if scenario in {"paper", "portfolio", "experiment"}:
                _paper_packets(
                    recorder,
                    writer,
                    first.game_id,
                    ticker,
                    book,
                    settle=scenario != "paper",
                    comparison=scenario == "experiment",
                )
            if scenario == "replay":
                payload = _scoring_packet(payload)
                items, cursor = espn.summary_events(
                    espn.parse_summary(payload, first), cursor
                )
                recorder._commit(
                    writer,
                    "demo-touchdown",
                    json.dumps(payload).encode(),
                    recorder.now(),
                    items,
                    cursor={"history": {first.game_id: cursor}},
                    provenance="synthetic",
                )
            recorder._commit(
                writer,
                "demo-market-gap",
                None,
                recorder.now(),
                source="polymarket",
                issue="rate_limited",
                provenance="synthetic",
            )
        if hold and wait:
            while not writer.should_stop():
                wait(0.2)
    return recorder.journal.status() | {"scenario": scenario}
