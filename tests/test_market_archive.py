import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import polars as pl
import pytest

from satlab.core.contracts import ContractError
from satlab.markets.archive import build_markets

_START = datetime(2026, 9, 20, 18, 30, tzinfo=UTC)
_EPOCH = int(_START.timestamp())


def _save_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return sha256(path.read_bytes()).hexdigest()


def _update_db_identity(db, manifest):
    payload = db.read_bytes()
    manifest["files"] = [
        {"path": db.name, "bytes": len(payload), "sha256": sha256(payload).hexdigest()}
    ]


@pytest.fixture
def market_archive(tmp_path):
    markets = tmp_path / "data" / "markets"
    winners = markets / "winners"
    winners.mkdir(parents=True)
    catalog = markets / "polymarket" / "cfb_game_contracts.json"
    catalog.parent.mkdir()
    condition = "0x" + "a" * 64
    scheduled = "2026-09-20T12:30:00-06:00"
    catalog_sha = _save_json(
        catalog,
        [
            {"sportsMarketType": "spreads"},
            {
                "sportsMarketType": "moneyline",
                "conditionId": condition,
                "id": "9",
                "event_id": "43",
                "event_slug": "cfb-a-b",
                "gameStartTime": scheduled,
                "clobTokenIds": '["001","002"]',
                "outcomes": '["A","B"]',
            },
        ],
    )
    db_path = winners / "winner_history.sqlite3"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(
            """
            CREATE TABLE token_coverage (token_id TEXT, market_id TEXT, condition_id TEXT,
                event_id TEXT, event_slug TEXT, game_start_field TEXT, outcome_index INTEGER,
                outcome TEXT, status TEXT, mode TEXT);
            CREATE TABLE price_marks
                (token_id TEXT, timestamp_utc INTEGER, resolution_seconds INTEGER, price REAL);
            CREATE TABLE request_audit (token_id TEXT);
            INSERT INTO request_audit VALUES ('001'), ('002');
            """
        )
        db.executemany(
            "INSERT INTO token_coverage VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    token,
                    "9",
                    condition,
                    "43",
                    "cfb-a-b",
                    scheduled,
                    index,
                    side,
                    "ok",
                    "around_kickoff_30m",
                )
                for index, (token, side) in enumerate([("001", "A"), ("002", "B")])
            ],
        )
        db.executemany(
            "INSERT INTO price_marks VALUES (?,?,?,?)",
            [
                ("001", _EPOCH - 1800, 1800, 0.25),
                ("001", _EPOCH + 3600, 0, 1),
                ("002", _EPOCH - 1800, 1800, 0.70),
            ],
        )
    manifest = {
        "endpoint": "https://data-api.polymarket.com/v2/prices-history",
        "scope_catalog": "polymarket/cfb_game_contracts.json",
        "scope_sha256": catalog_sha,
        "cutoff_utc": "2026-09-22T00:00:00Z",
        "manifest_written_at_utc": "2026-09-22T00:01:00Z",
        "gaps": [],
        "coverage": {
            "target_markets": 1,
            "target_tokens": 2,
            "markets_with_any_marks": 1,
            "markets_with_both_tokens": 1,
            "tokens_with_marks": 2,
            "requests": 2,
            "successful_mode_tokens": {"around_kickoff_30m": 2},
            "status_by_attempted_token": {"ok": 2},
            "by_calendar_game_year": {
                "2026": {"target_tokens": 2, "observed_tokens": 2}
            },
            "marks": 3,
            "marks_by_resolution_seconds": {"0": 1, "1800": 2},
            "marks_before_provider_scheduled_start": 2,
            "tokens_with_30m_before_provider_scheduled_start": 2,
            "markets_with_30m_before_provider_scheduled_start": 1,
        },
    }
    _update_db_identity(db_path, manifest)
    manifest_path = winners / "winner_history_manifest.json"
    _save_json(manifest_path, manifest)
    out = tmp_path / "out"
    out.mkdir()
    return markets.parent, out, db_path, manifest_path


def test_market_archive_preserves_marks_time_and_identity(market_archive):
    root, out, _, _ = market_archive
    report = build_markets(root, out)
    marks_file = "polymarket_winner_price_marks.parquet"
    reference_file = "polymarket_winner_market_reference.parquet"
    assert set(report["files"]) == {marks_file, reference_file}
    for filename, meta in report["files"].items():
        payload = (out / filename).read_bytes()
        assert meta["bytes"] == len(payload)
        assert meta["sha256"] == sha256(payload).hexdigest()
    marks = pl.read_parquet(out / marks_file)
    assert marks.schema == {
        "token_id": pl.String,
        "price_mark_epoch_seconds": pl.Int64,
        "resolution_seconds": pl.UInt32,
        "price_mark": pl.Float64,
        "price_mark_at_utc": pl.Datetime("us", "UTC"),
    }
    assert marks.rows() == [
        ("001", _EPOCH - 1800, 1800, 0.25, _START - timedelta(minutes=30)),
        ("001", _EPOCH + 3600, 0, 1.0, _START + timedelta(hours=1)),
        ("002", _EPOCH - 1800, 1800, 0.70, _START - timedelta(minutes=30)),
    ]
    reference = pl.read_parquet(out / reference_file)
    assert reference.select(
        "token_id", "market_id", "event_id", "outcome_index", "outcome"
    ).rows() == [
        ("001", "9", "43", 0, "A"),
        ("002", "9", "43", 1, "B"),
    ]
    assert reference["provider_scheduled_game_start_utc"].to_list() == [_START, _START]
    assert report["coverage"]["marks_before_provider_scheduled_start"] == 2
    assert report["source_data_type"] == "provider_bucketed_price_mark"


@pytest.mark.parametrize(
    ("update", "rehash", "code"),
    [
        (
            "UPDATE price_marks SET price = 0.41",
            False,
            "market_archive_checksum_mismatch",
        ),
        ("UPDATE price_marks SET price = 1.01", True, "invalid_market_price_mark"),
        (
            "UPDATE token_coverage SET outcome = 'unknown'",
            True,
            "market_archive_reference_mismatch",
        ),
        (
            "DELETE FROM price_marks WHERE resolution_seconds = 0",
            True,
            "market_archive_coverage_mismatch",
        ),
    ],
)
def test_market_archive_rejects_corruption(market_archive, update, rehash, code):
    root, out, db_path, manifest_path = market_archive
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute(update)
    if rehash:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _update_db_identity(db_path, manifest)
        _save_json(manifest_path, manifest)
    with pytest.raises(ContractError) as error:
        build_markets(root, out)
    assert error.value.code == code
    assert list(out.iterdir()) == []
