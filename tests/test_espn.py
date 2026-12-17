from datetime import UTC, date, datetime
from urllib.parse import parse_qs, urlparse

import pytest

from satlab.core.contracts import ContractError
from satlab.domains.cfb.espn import (
    parse_scoreboard,
    parse_summary,
    reconcile_scoreboards,
    scoreboard_requests,
    summary_events,
    summary_request,
)


def _event(game_id="1", kickoff="2027-01-03T03:00Z", divisions=("80", "80")):
    competitors = [
        {
            "id": team_id,
            "team": {"id": team_id, "displayName": name, "groups": {"id": group}},
            "homeAway": side,
            "score": score,
        }
        for side, name, team_id, score, group in zip(
            ("home", "away"),
            ("A", "B"),
            ("10", "20"),
            ("7", "3"),
            divisions,
            strict=True,
        )
    ]
    return {
        "id": game_id,
        "date": kickoff,
        "season": {"year": 2026},
        "competitions": [
            {
                "id": game_id,
                "date": kickoff,
                "competitors": competitors,
                "status": {
                    "type": {"state": "in", "name": "STATUS_HALFTIME"},
                    "period": 2,
                    "displayClock": "0:00",
                },
            }
        ],
    }


def _summary(event, previous=None, current=None, **drive_options):
    return {
        "header": event,
        "drives": {
            "previous": [{"plays": previous or []}],
            "current": {"plays": current or []},
            **drive_options,
        },
    }


def _play(score=7):
    return {
        "id": "00100",
        "sequenceNumber": "20",
        "text": "Run",
        "period": {"number": 2},
        "clock": {"displayValue": "10:00"},
        "start": {"yardLine": 25, "yardsToEndzone": 75, "down": 1, "distance": 10},
        "end": {"yardLine": 32, "yardsToEndzone": 68, "down": 2, "distance": 3},
        "homeScore": score,
        "awayScore": 3,
        "wallclock": "2027-01-03T03:40:00Z",
    }


def test_scoreboard_date_groups_identity_and_truncation():
    requests = scoreboard_requests(date(2027, 1, 2), limit=20)
    assert {(r.utc_date, r.group) for r in requests} == {
        (date(2027, 1, day), group) for day in (2, 3) for group in (80, 81)
    }
    assert all(parse_qs(urlparse(r.url).query)["limit"] == ["20"] for r in requests)
    board = {"events": [_event(), _event("9", "2027-01-03T08:00Z")]}
    groups = [parse_scoreboard(board, r) for r in requests]
    (game,) = reconcile_scoreboards(groups)
    assert (game.game_id, game.season, game.lifecycle, game.forecast_eligible) == (
        "1",
        2026,
        "halftime",
        True,
    )
    assert (game.home_id, game.away_id, game.home_score, game.away_score) == (
        "10",
        "20",
        7,
        3,
    )
    assert summary_request(game).url.endswith("/summary?event=1")
    with pytest.raises(ContractError, match="truncated_scoreboard"):
        parse_scoreboard({**board, "count": 3}, requests[0])
    with pytest.raises(ContractError, match="truncated_scoreboard"):
        parse_scoreboard(
            {"events": [_event(str(i)) for i in range(1, 21)]}, requests[0]
        )
    mixed = parse_scoreboard({"events": [_event(divisions=("80", "81"))]}, requests[1])[
        0
    ]
    assert mixed.forecast_eligible is False
    conference_only = _event()
    for participant in conference_only["competitions"][0]["competitors"]:
        participant["team"].pop("groups")
        participant["team"]["conferenceId"] = "8"
    (game,) = parse_scoreboard({"events": [conference_only]}, requests[0])
    assert game.forecast_eligible is True
    conference_only["season"]["year"] = 2027
    (game,) = parse_scoreboard({"events": [conference_only]}, requests[0])
    assert game.forecast_eligible is False


def test_summary_guards_identity_and_normalizes_play_positions():
    kickoff = datetime(2027, 1, 3, 3, tzinfo=UTC)
    (game,) = parse_scoreboard(
        {"events": [_event()]}, scoreboard_requests(date(2027, 1, 2))[0]
    )
    assert game.kickoff == kickoff
    summary = parse_summary(_summary(_event(), [_play()], [_play(6)]), game)
    game_state, play = summary_events(summary)[0]
    assert game_state.payload["clock"] == "0:00"
    assert play.payload["play_id"] == "00100"
    assert play.payload["home_score"] == 6
    assert play.payload["start"]["yardsToEndzone"] == 75
    assert play.payload["end"]["yardLine"] == 32
    assert play.payload["clock"] == "10:00"
    assert play.event_at == datetime(2027, 1, 3, 3, 40, tzinfo=UTC)
    assert play.published_at is None
    wrong_sides = _event()
    competitors = wrong_sides["competitions"][0]["competitors"]
    competitors[0]["homeAway"], competitors[1]["homeAway"] = "away", "home"
    for event in (_event("2"), _event(kickoff="2027-01-03T03:01Z"), wrong_sides):
        with pytest.raises(ContractError, match="espn_identity_mismatch"):
            parse_summary(_summary(event), game)


def test_summary_tombstones_require_explicit_removal_or_two_complete_polls():
    (game,) = parse_scoreboard(
        {"events": [_event()]}, scoreboard_requests(date(2027, 1, 2))[0]
    )

    def collect(history=None, plays=None, **options):
        raw = _summary(_event(), plays, **options)
        return summary_events(parse_summary(raw, game), history)

    (_, original), history = collect(plays=[_play()])
    (state,), history = collect(history)
    assert state.kind == "game_state"
    first_events, first_missing = collect(history, complete=True)
    assert [event.kind for event in first_events] == ["game_state"]
    partial_events, partial = collect(first_missing)
    assert [event.kind for event in partial_events] == ["game_state"]
    (_, removed), _ = collect(partial, complete=True)
    assert removed.tombstone and removed.entity_key == original.entity_key
    (_, removed), _ = collect(history, removedPlayIds=["00100"])
    assert removed.tombstone and removed.entity_key == original.entity_key
    (_, corrected), history = collect(first_missing, plays=[_play(6)], complete=True)
    assert corrected.payload["home_score"] == 6
    (state,), _ = collect(history, complete=True)
    assert state.kind == "game_state"
