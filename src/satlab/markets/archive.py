"""Verify and project the local Polymarket winner archive for research."""

import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from satlab.core.contracts import ContractError, utc

_HISTORY = Path("markets/winners")
_CATALOG = Path("polymarket/cfb_game_contracts.json")
_DB = "winner_history.sqlite3"
_MANIFEST = "winner_history_manifest.json"
_ENDPOINT = "https://data-api.polymarket.com/v2/prices-history"
_CONDITION = re.compile(r"0x[0-9a-f]{64}")
_NUMBER_ID = re.compile(r"[0-9]+", re.ASCII)
_HASH = re.compile(r"[0-9a-f]{64}")
_PRICE_FILE = "polymarket_winner_price_marks.parquet"
_REFERENCE_FILE = "polymarket_winner_market_reference.parquet"
_RESOLUTIONS = {0, 1800, 10800, 43200}


def _fail(code, key):
    raise ContractError(code, str(key), 4)


def _source(root, relative):
    path = root / relative
    if path.resolve() != path or not path.is_file():
        _fail("invalid_market_archive_path", relative)
    return path


def _sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _json(path):
    return json.loads(path.read_bytes())


def _read_sources(root):
    folder = root / _HISTORY
    manifest_path = _source(folder, Path(_MANIFEST))
    manifest = _json(manifest_path)
    if (
        manifest["scope_catalog"] != _CATALOG.as_posix()
        or manifest["endpoint"] != _ENDPOINT
        or not _HASH.fullmatch(manifest["scope_sha256"])
    ):
        _fail("invalid_market_archive_manifest", _MANIFEST)
    (entry,) = manifest["files"]
    if entry["path"] != _DB or not _HASH.fullmatch(entry["sha256"]):
        _fail("invalid_market_archive_manifest", _DB)
    db = _source(folder, Path(_DB))
    catalog = _source(root / "markets", _CATALOG)
    for path, expected in ((db, entry["sha256"]), (catalog, manifest["scope_sha256"])):
        if _sha(path) != expected:
            _fail("market_archive_checksum_mismatch", path.name)
    if db.stat().st_size != entry["bytes"]:
        _fail("market_archive_checksum_mismatch", _DB)
    cutoff = utc(manifest["cutoff_utc"], "cutoff_utc")
    finished = utc(manifest["manifest_written_at_utc"], "manifest_written_at_utc")
    if cutoff > finished:
        _fail("invalid_market_archive_manifest", "cutoff_utc")
    return manifest_path, manifest, catalog, db, finished


def _catalog_tokens(catalog):
    tokens, conditions, market_ids = {}, set(), set()
    for market in _json(catalog):
        if market["sportsMarketType"] != "moneyline":
            continue
        condition = market["conditionId"]
        market_id, event_id, slug = (
            market["id"],
            market["event_id"],
            market["event_slug"],
        )
        if (
            not _CONDITION.fullmatch(condition)
            or condition in conditions
            or not _NUMBER_ID.fullmatch(market_id)
            or market_id in market_ids
            or not _NUMBER_ID.fullmatch(event_id)
            or not isinstance(slug, str)
            or not slug.strip()
        ):
            _fail("invalid_market_reference", market_id)
        conditions.add(condition)
        market_ids.add(market_id)
        ids, sides = json.loads(market["clobTokenIds"]), json.loads(market["outcomes"])
        if (
            not isinstance(ids, list)
            or not isinstance(sides, list)
            or len(ids) != 2
            or len(sides) != 2
        ):
            _fail("invalid_market_reference", market_id)
        if (
            any(not isinstance(side, str) or not side.strip() for side in sides)
            or sides[0] == sides[1]
        ):
            _fail("invalid_market_reference", market_id)
        scheduled_raw = market["gameStartTime"]
        scheduled = utc(scheduled_raw, "gameStartTime")
        for index, (token, side) in enumerate(zip(ids, sides, strict=True)):
            if not _NUMBER_ID.fullmatch(token) or token in tokens:
                _fail("invalid_market_token", token)
            tokens[token] = (
                market_id,
                condition,
                event_id,
                slug,
                scheduled_raw,
                index,
                side,
                scheduled,
            )
    if not tokens:
        _fail("empty_market_archive", catalog.name)
    return tokens


def _read_database(db_path, tokens, finished):
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        db.execute("PRAGMA trusted_schema = OFF")
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            _fail("invalid_market_archive_database", _DB)
        reference, status = [], {}
        for token, *row in db.execute(
            """
            SELECT token_id, market_id, condition_id, event_id, event_slug,
                   game_start_field, outcome_index, outcome, status, mode
            FROM token_coverage ORDER BY token_id
            """
        ):
            if (
                token in status
                or token not in tokens
                or tuple(row[:-2]) != tokens[token][:-1]
            ):
                _fail("market_archive_reference_mismatch", token)
            state, mode = row[-2:]
            if (
                (
                    state == "ok"
                    and mode
                    not in ("around_kickoff_30m", "whole_life_3h", "whole_life_12h")
                )
                or not isinstance(state, str)
                or not state
            ):
                _fail("invalid_market_reference", token)
            status[token] = state
            reference.append((token, *tokens[token], state, mode))
        if status.keys() != tokens.keys():
            _fail("market_archive_reference_mismatch", "token_coverage")
        invalid = db.execute(
            """
            SELECT token_id FROM price_marks
            WHERE typeof(token_id) != 'text'
               OR typeof(timestamp_utc) != 'integer' OR timestamp_utc <= 0 OR timestamp_utc > ?
               OR typeof(resolution_seconds) != 'integer' OR resolution_seconds NOT IN (0,1800,10800,43200)
               OR typeof(price) NOT IN ('integer','real') OR NOT (price BETWEEN 0.0 AND 1.0)
            LIMIT 1
            """,
            (int(finished.timestamp()),),
        ).fetchone()
        if invalid is not None:
            _fail("invalid_market_price_mark", invalid[0])
        counts = db.execute(
            "SELECT token_id, resolution_seconds, COUNT(*) FROM price_marks GROUP BY token_id, resolution_seconds"
        ).fetchall()
        seen = {token for token, _, _ in counts}
        if seen != {token for token, state in status.items() if state == "ok"}:
            _fail("market_archive_coverage_mismatch", "price_marks")
        if db.execute(
            """
            SELECT 1 FROM price_marks GROUP BY token_id, timestamp_utc, resolution_seconds
            HAVING COUNT(*) > 1 LIMIT 1
            """
        ).fetchone():
            _fail("duplicate_market_price_mark", "price_marks")
        requests = db.execute("SELECT COUNT(*) FROM request_audit").fetchone()[0]
        rows = db.execute(
            """
            SELECT token_id, timestamp_utc, resolution_seconds, price FROM price_marks
            ORDER BY token_id, timestamp_utc, resolution_seconds
            """
        ).fetchall()
    return reference, status, counts, requests, rows


def _verify_coverage(manifest, tokens, status, counts, requests, rows, reference):
    markets = defaultdict(set)
    observed = defaultdict(set)
    resolution_counts = Counter()
    modes = Counter(row[-1] for row in reference if row[-2] == "ok")
    for token, entry in tokens.items():
        markets[entry[0]].add(token)
    for token, resolution, count in counts:
        observed[tokens[token][0]].add(token)
        resolution_counts[str(resolution)] += count
    years = defaultdict(Counter)
    for token, entry in tokens.items():
        year = str(entry[-1].year)
        years[year]["target_tokens"] += 1
        if status[token] == "ok":
            years[year]["observed_tokens"] += 1
    observed_historical = 0
    fine_tokens, fine_markets = set(), set()
    for token, epoch, resolution, _ in rows:
        if epoch < tokens[token][-1].timestamp():
            observed_historical += 1
            if resolution == 1800:
                fine_tokens.add(token)
                fine_markets.add(tokens[token][0])
    computed = {
        "target_markets": len(markets),
        "target_tokens": len(tokens),
        "markets_with_any_marks": len(observed),
        "markets_with_both_tokens": sum(
            observed.get(key) == expected for key, expected in markets.items()
        ),
        "tokens_with_marks": sum(map(len, observed.values())),
        "requests": requests,
        "successful_mode_tokens": dict(modes),
        "status_by_attempted_token": dict(Counter(status.values())),
        "by_calendar_game_year": dict(years),
        "marks": len(rows),
        "marks_by_resolution_seconds": dict(resolution_counts),
        "marks_before_provider_scheduled_start": observed_historical,
        "tokens_with_30m_before_provider_scheduled_start": len(fine_tokens),
        "markets_with_30m_before_provider_scheduled_start": len(fine_markets),
    }
    for field, value in computed.items():
        if manifest["coverage"].get(field) != value:
            _fail("market_archive_coverage_mismatch", field)
    expected_gaps = {
        (token, tokens[token][0], state)
        for token, state in status.items()
        if state != "ok"
    }
    gaps = manifest["gaps"]
    if (
        len(gaps) != len(expected_gaps)
        or {(gap["token_id"], gap["market_id"], gap["status"]) for gap in gaps}
        != expected_gaps
    ):
        _fail("market_archive_coverage_mismatch", "gaps")
    return computed


def _frames(reference, rows):
    reference_schema = {
        "token_id": pl.String,
        "market_id": pl.String,
        "condition_id": pl.String,
        "event_id": pl.String,
        "event_slug": pl.String,
        "provider_game_start_raw": pl.String,
        "outcome_index": pl.UInt8,
        "outcome": pl.String,
        "provider_scheduled_game_start_utc": pl.Datetime("us", "UTC"),
        "archive_status": pl.String,
        "archive_mode": pl.String,
    }
    marks = pl.DataFrame(
        rows,
        schema={
            "token_id": pl.String,
            "price_mark_epoch_seconds": pl.Int64,
            "resolution_seconds": pl.UInt32,
            "price_mark": pl.Float64,
        },
        orient="row",
    ).with_columns(
        pl.from_epoch("price_mark_epoch_seconds", time_unit="s")
        .dt.replace_time_zone("UTC")
        .alias("price_mark_at_utc")
    )
    return {
        _PRICE_FILE: marks,
        _REFERENCE_FILE: pl.DataFrame(reference, schema=reference_schema, orient="row"),
    }


def build_markets(root: Path, out: Path) -> dict:
    """Build checked, token-grained Polymarket Parquets from local input archives."""
    if out.is_symlink() or not out.is_dir() or any(out.iterdir()):
        raise ContractError("market_archive_output_not_empty", str(out))
    root = root.resolve()
    try:
        manifest_path, manifest, catalog, database, finished = _read_sources(root)
        tokens = _catalog_tokens(catalog)
        reference, status, counts, requests, rows = _read_database(
            database, tokens, finished
        )
        coverage = _verify_coverage(
            manifest, tokens, status, counts, requests, rows, reference
        )
        frames = _frames(reference, rows)
        if (
            _sha(database) != manifest["files"][0]["sha256"]
            or _sha(catalog) != manifest["scope_sha256"]
        ):
            _fail("market_archive_source_changed", _DB)
    except ContractError:
        raise
    except (
        OSError,
        sqlite3.Error,
        pl.exceptions.PolarsError,
        ValueError,
        TypeError,
        KeyError,
    ) as exc:
        raise ContractError("invalid_market_archive", _MANIFEST, 4) from exc
    files = {}
    with TemporaryDirectory(dir=out) as temporary:
        staged = Path(temporary)
        for name, frame in frames.items():
            path = staged / name
            frame.write_parquet(path)
            files[name] = {
                "rows": frame.height,
                "bytes": path.stat().st_size,
                "sha256": _sha(path),
            }
        for name in frames:
            (staged / name).replace(out / name)
    return {
        "coverage": coverage,
        "files": files,
        "source_manifest_sha256": _sha(manifest_path),
        "source_cutoff_utc": manifest["cutoff_utc"],
        "source_endpoint": _ENDPOINT,
        "source_data_type": "provider_bucketed_price_mark",
        "availability_limit": "The mark time is a provider bucket timestamp, not observed quote availability or receipt. Resolution 0 is a provider sentinel. The provider scheduled start is not verified kickoff.",
        "use_limit": "No executed trade, book depth, bid, ask, or game-result inference. Condition, event, market and outcome token IDs are separate provider keyspaces.",
    }
