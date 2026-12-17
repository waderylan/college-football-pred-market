from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from satlab.core.contracts import ContractError
from satlab.core.features import build_features
from satlab.core.news import news_feature
from satlab.core.store import write_snapshot
from satlab.domains.cfb.features import FEATURE_SPECS
from satlab.domains.cfb.news import attach_news, materialize, validate
from satlab.domains.cfb.source import PARSER_VERSION, SCHEDULE_SOURCE

T = datetime(2025, 9, 6, 19, tzinfo=UTC)
GAME = {"season": 2025, "game_id": 41, "home_id": 3, "away_id": 5, "scheduled_utc": T}
GAMES = pl.DataFrame([GAME, dict(GAME, game_id=42, away_id=7)])


def article(**extra):
    published = T - timedelta(hours=3)
    return {
        **GAME,
        "source_team_id": 3,
        "opponent_team_id": 5,
        "published_at_raw": published.isoformat(),
        "published_at_utc": published,
        "retrieved_at_utc": T + timedelta(days=10),
        "source": "Athletics",
        "canonical_url": "https://example.org/news/123",
        "headline": "Great success and amazing progress",
        "match_evidence": "Both participants named in preview",
        **extra,
    }


def test_news_replay_excludes_late_edits_and_keeps_uncovered_games(tmp_path):
    corrected = article(modified_at_utc=T - timedelta(minutes=60))
    guide = article(
        headline="Gameday Guide: Football", canonical_url="https://example.org/guide"
    )
    rows = validate([corrected, corrected, guide], GAMES)
    assert sorted(rows["article_kind"]) == ["guide", "preview"]
    early, _ = materialize(tmp_path, GAMES, rows, 90)
    late, _ = materialize(tmp_path, GAMES, rows, 30)
    assert early["news_home_count"].to_list() == [0, 0]
    assert early["news_home_tone"].to_list() == [None, None]
    assert late["news_home_count"].to_list() == [1, 0]
    assert late["news_home_tone"][0] > 0.6
    assert late["news_home_age_hours"][0] == 2.5
    assert late["news_away_tone"].null_count() == 2
    assert late["news_home_tone"][1] is None


def test_bad_clock_wrong_game_and_conflicting_retrievals_fail():
    for item in [
        article(published_at_raw="2025-09-06"),
        article(modified_at_utc=T),
        article(game_id=42),
        article(opponent_team_id=7),
        article(published_at_raw=T.isoformat()),
    ]:
        with pytest.raises(ContractError):
            validate([item], GAMES)
    with pytest.raises(ContractError, match="conflicting_news_url"):
        validate([article(), article(headline="Correction")], GAMES)


def test_news_is_an_optional_group_in_a_cfb_child_snapshot(tmp_path):
    schedule = {
        "source": SCHEDULE_SOURCE,
        "key": "41",
        "revision": 1,
        "event_at": T,
        "assumed_available_at": T - timedelta(days=7),
        "provenance": "reconstructed",
        "payload": {
            "home_id": "A",
            "away_id": "B",
            "raw_home_id": "3",
            "raw_away_id": "5",
            "kickoff_at": T,
        },
    }
    parent = write_snapshot(tmp_path, [schedule], parser_version=PARSER_VERSION)
    child = attach_news(tmp_path, parent.snapshot_id, validate([article()], GAMES))
    assert child.manifest["parent_ids"] == [parent.snapshot_id]
    decision = {
        "row_id": "41@90",
        "group_id": "41",
        "decision_at": T - timedelta(minutes=90),
        "home_id": "A",
        "away_id": "B",
        "neutral": False,
    }

    def run(snapshot, names):
        return build_features(
            [decision],
            snapshot,
            names,
            registry=FEATURE_SPECS,
            domain="cfb",
            cache_home=tmp_path,
        )

    baseline = run(parent, ["form", "elo"])["rows"][0]["values"]
    result = run(child, ["form", "elo", "news"])
    row = result["rows"][0]
    assert (
        row["values"]["news_home_count"] == 1 and row["values"]["news_away_count"] == 0
    )
    assert {k: row["values"][k] for k in baseline} == baseline
    assert run(child, ["form", "elo", "news"])["cache_hit"]
    assert run(parent, ["news"])["rows"][0]["values"]["news_home_count"] == 0


def test_generic_news_point_in_time_revisions_deduplication_and_retraction(tmp_path):
    def item(key, hours, headline="Great progress", entity="A", revision=0):
        return {
            "source": "briefs",
            "key": key,
            "event_at": T - timedelta(hours=hours),
            "received_at": T - timedelta(hours=hours),
            "ready_at": T - timedelta(hours=hours),
            "revision": revision,
            "payload": {
                "subject_id": entity,
                "group_id": "campaign",
                "headline": headline,
            },
            "provenance": "observed",
        }

    original = [
        item("a", 3),
        item("b", 2, "Great progress!"),
        item("stale", 180),
        item("unrelated", 1, entity="B"),
    ]
    spec = news_feature("briefs", {"brand": "brand_id"})

    def compute(facts, at):
        snapshot = write_snapshot(tmp_path, facts)
        decision = {
            "row_id": "1",
            "group_id": "campaign",
            "decision_at": at,
            "brand_id": "A",
        }
        return build_features([decision], snapshot, ["news"], registry={"news": spec})[
            "rows"
        ][0]["values"]

    first = compute(original, T)
    assert first["news_brand_count"] == 1 and first["news_brand_age_hours"] == 3
    future = [
        *original,
        item("a", -1, "terrible loss", revision=1),
        dict(item("b", -1, revision=1), payload=None),
    ]
    assert compute(future, T) == first
    updated = compute(future, T + timedelta(hours=2))
    assert updated["news_brand_count"] == 1 and updated["news_brand_tone"] < 0
    assert compute([item("a", 1, "Tuesday")], T)["news_brand_tone"] == 0.0
