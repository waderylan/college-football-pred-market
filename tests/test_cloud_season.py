import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import pytest

from satlab.cloud_worker import season_plans
from satlab.core.cloud_capture import add_to_season, reserve_plan, run_season
from satlab.core.cloud_storage import Changed
from satlab.core.contracts import ContractError
from satlab.core.journal import Event, Packet
from satlab.core.recording import Recorder, Settings
from satlab.domains.cfb import market_discovery as md
from satlab.domains.cfb.recording_demo import ANCHOR, SLATE, game_rows, play_packet
from satlab.markets.matching import match_market

KICKOFF = datetime(2026, 12, 19, 17, tzinfo=UTC)


class Storage:
    """The object-store boundary with generation checks and deletes."""

    def __init__(self):
        self.objects = {}
        self.generation = 0

    def get(self, name):
        return self.objects.get(name)

    def put(self, name, data, generation):
        existing = self.objects.get(name)
        if generation != (existing[1] if existing else 0):
            raise Changed(name)
        self.generation += 1
        self.objects[name] = (data, self.generation)
        return self.generation

    def delete(self, name):
        self.objects.pop(name, None)


def _plans():
    games = [
        ("401", KICKOFF, KICKOFF.date()),
        ("402", KICKOFF + timedelta(hours=2), KICKOFF.date()),
    ]
    return season_plans(
        games, before=KICKOFF + timedelta(days=2), after=KICKOFF - timedelta(days=1)
    )


def _write(journal, number):
    at = KICKOFF + timedelta(seconds=number)
    with journal.writer({"feed": "fixture"}) as writer:
        writer.record(
            Packet("espn", f"fixture-{number}", at, at, provenance="synthetic"),
            [Event("game_state", "g", {"play": number}, game_id="g")],
        )


def test_season_dispatch_gives_each_open_game_one_worker():
    store = Storage()
    plans = _plans()
    assert [p["recording"] for p in plans] == ["2026-12-19-401", "2026-12-19-402"]
    add_to_season(store, plans)
    writes = store.generation
    # Re-running the season reserves nothing new and writes nothing.
    assert add_to_season(store, plans) == json.loads(json.dumps(plans))
    assert store.generation == writes + 1
    # Overlapping single-game captures are allowed; a whole slate is not.
    slate = {k: v for k, v in plans[0].items() if k != "game_id"}
    with pytest.raises(ValueError, match="overlaps"):
        reserve_plan(store, slate | {"recording": "whole-slate"})

    both_open = lambda: KICKOFF + timedelta(hours=2)
    recorded = []

    def record(plan, journal, on_cycle, checkpoint):
        recorded.append(plan["recording"])
        _write(journal, len(recorded))
        if len(recorded) == 1:
            other = run_season(store, "B-0", 0, record, now=both_open)
            assert other["recording"] == "2026-12-19-402"
            idle = run_season(store, "C-0", 0, record, now=both_open)
            assert idle["status"] == "idle"

    first = run_season(store, "A-0", 0, record, now=both_open)
    assert first["recording"] == "2026-12-19-401"
    assert recorded == ["2026-12-19-401", "2026-12-19-402"]
    # Before the first window nothing starts.
    early = run_season(
        store, "D-0", 0, record, now=lambda: KICKOFF - timedelta(hours=1)
    )
    assert early["status"] == "idle"


def test_season_retry_resumes_owned_game_and_drops_old_checkpoints():
    store = Storage()
    # List the later game first so a retry would reach it before its own game.
    add_to_season(store, list(reversed(_plans())))
    at = KICKOFF + timedelta(hours=2)
    seen = []

    def interrupted(plan, journal, on_cycle, checkpoint):
        seen.append(plan["recording"])
        _write(journal, 1)
        checkpoint()
        _write(journal, 2)
        checkpoint()
        raise RuntimeError("container lost")

    # Only game 401 is open when worker A starts.
    with pytest.raises(RuntimeError):
        run_season(store, "A-0", 0, interrupted, now=lambda: KICKOFF)
    prefix = "captures/2026-12-19-401/checkpoints/"
    assert len([key for key in store.objects if key.startswith(prefix)]) == 1

    def resume(plan, journal, on_cycle, checkpoint):
        seen.append(plan["recording"])
        assert journal.status()["last_seq"] == 2

    # Game 402 is also open and unleased; the retry must return to its own game.
    result = run_season(store, "A-0", 1, resume, now=lambda: at)
    assert result["recording"] == "2026-12-19-401" and result["status"] == "sealed"
    assert seen == ["2026-12-19-401", "2026-12-19-401"]


def _espn_team(team_id, display, short, abbreviation, location, name):
    return {
        "id": team_id,
        "displayName": display,
        "shortDisplayName": short,
        "abbreviation": abbreviation,
        "location": location,
        "name": name,
    }


GAME = {
    "id": "401874298",
    "season": {"year": 2026},
    "date": "2026-12-20T00:30Z",
    "competitions": [
        {
            "date": "2026-12-20T00:30Z",
            "competitors": [
                {
                    "homeAway": "home",
                    "team": _espn_team(
                        "2390",
                        "Miami Hurricanes",
                        "Miami",
                        "MIA",
                        "Miami",
                        "Hurricanes",
                    ),
                },
                {
                    "homeAway": "away",
                    "team": _espn_team(
                        "2641",
                        "Texas Tech Red Raiders",
                        "Texas Tech",
                        "TTU",
                        "Texas Tech",
                        "Red Raiders",
                    ),
                },
            ],
        }
    ],
}


def _team(label):
    return md.participant(label)["kalshi_id"]


def _kalshi(event, home, away, *, home_id=None):
    rules = "If the game is cancelled the market will resolve to a fair price."
    return {
        "event_ticker": event,
        "title": f"{away} vs {home}",
        "markets": [
            {
                "ticker": f"{event}-{suffix}",
                "event_ticker": event,
                "market_type": "binary",
                "title": f"{label} wins",
                "yes_sub_title": label,
                "custom_strike": {"football_team": team_id or _team(label)},
                "rules_primary": f"If {label} wins, the market resolves to Yes.",
                "rules_secondary": rules,
            }
            for suffix, label, team_id in (("H", home, home_id), ("A", away, None))
        ],
    }


def _polymarket(slug, labels, start):
    text = "Overtime counts. If the game is cancelled it resolves 50-50."
    return {
        "slug": slug,
        "markets": [
            {
                "slug": slug + "-spread",
                "sportsMarketType": "spreads",
                "outcomes": json.dumps(labels),
                "clobTokenIds": json.dumps(["9", "10"]),
            },
            {
                "slug": slug,
                "sportsMarketType": "moneyline",
                "outcomes": json.dumps(labels),
                "clobTokenIds": json.dumps(["1", "2"]),
                "conditionId": "0xabc",
                "description": text,
                "resolutionSource": "https://www.ncaa.com/",
                "gameStartTime": start,
            },
        ],
    }


def test_market_discovery_maps_only_the_exact_game():
    game = md.espn_game(GAME)
    assert game["home"][1]["kalshi_name"] == "Miami (FL)"
    kalshi = [
        _kalshi("KX-TTUMOH", "Miami (OH)", "Texas Tech"),
        _kalshi("KX-TTUMIA", "Miami (FL)", "Texas Tech"),
    ]
    poly = [
        _polymarket(
            "cfb-txtech-mia", ["Texas Tech", "Miami (FL)"], "2026-12-20 00:30:00+00"
        ),
        _polymarket(
            "cfb-txtech-mia-b", ["Texas Tech", "Miami (FL)"], "2026-12-21 00:30:00+00"
        ),
    ]
    found, skipped = md.mappings(game, kalshi, poly)
    assert skipped == []
    rows = found["market_mappings"]
    assert {(r["venue"], r["contract_id"], r["side"]) for r in rows} == {
        ("kalshi", "KX-TTUMIA-H", "home"),
        ("kalshi", "KX-TTUMIA-A", "away"),
        ("polymarket", "2", "home"),
        ("polymarket", "1", "away"),
    }
    games = [
        {
            "game_id": "401874298",
            "season": 2026,
            "home_id": "2390",
            "away_id": "2641",
            "kickoff": "2026-12-20T00:30:00Z",
        }
    ]
    for row in rows:
        event, issue = match_market(games, row, found["team_crosswalk"])
        assert issue is None and event.game_id == "401874298"
        assert event.payload["capture_only"]
    assert {r["void_terms"] for r in rows} == {"fair_price", "split_payout"}

    # A Kalshi ID that contradicts its label, or a start outside 30 minutes, is not used.
    conflict = [
        # The ID names this game's team but the label names another school.
        _kalshi("KX-TTUMIA", "Miami (OH)", "Texas Tech", home_id=_team("Miami (FL)"))
    ]
    late = [poly[1]]
    found, skipped = md.mappings(game, conflict, late)
    assert found["market_mappings"] == []
    assert skipped == ["kalshi_unmatched", "polymarket_unmatched"]


def _final_game():
    game = deepcopy(game_rows()[0])
    final = {"type": {"name": "STATUS_FINAL", "state": "post", "completed": True}}
    game["status"] = game["competitions"][0]["status"] = final
    return game


def _run_markets_recorder(tmp_path, key, linger):
    game = _final_game()
    elapsed = 0.0

    def transport(url, settings):
        values = parse_qs(urlsplit(url).query)
        if urlsplit(url).path.endswith("/summary"):
            return json.dumps(play_packet(game)).encode()
        on_slate = values["groups"] == ["80"] and values["dates"] == ["20260101"]
        return json.dumps({"events": [game] if on_slate else []}).encode()

    def wait(seconds):
        nonlocal elapsed
        elapsed += seconds

    Recorder(
        tmp_path,
        key,
        Settings(kalshi=True, game_ids=(game["id"],), stop_after_final_minutes=linger),
        fetch=transport,
        now=lambda: ANCHOR + timedelta(seconds=elapsed),
        monotonic=lambda: elapsed,
        sleep=wait,
    ).run(SLATE, max_cycles=4000)
    return elapsed


def test_recorder_with_markets_stops_after_final_linger(tmp_path):
    stopped = _run_markets_recorder(tmp_path, "linger", 10)
    assert 10 * 60 <= stopped < 13 * 60
    # Without the setting, market capture keeps running to the outer limit.
    assert _run_markets_recorder(tmp_path, "no-linger", None) > 16 * 60
    with pytest.raises(ContractError):
        Settings(stop_after_final_minutes=-1)
