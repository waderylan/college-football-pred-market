"""Validate and replay local historical preview headlines as an optional feature."""

import argparse
import json
from datetime import UTC, datetime, timedelta
from functools import partial
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import polars as pl

from satlab.core import features, news, publication, store
from satlab.core.contracts import ContractError
from satlab.domains.cfb.decisions import HORIZONS
from satlab.domains.cfb.features import FEATURE_SPECS
from satlab.domains.cfb.research import verified_tables
from satlab.domains.cfb.source import PARSER_VERSION, SCHEDULE_SOURCE

CLOCKS = ("scheduled_utc", "published_at_utc", "retrieved_at_utc", "modified_at_utc")
IDS = ("season", "game_id", "home_id", "away_id", "source_team_id", "opponent_team_id")
TEXT = ("source", "canonical_url", "headline", "published_at_raw", "match_evidence")
SOURCE = "cfb.news"


def validate(rows, games: pl.DataFrame) -> pl.DataFrame:
    """Allow advance bowl previews. The feature applies its own shorter lookback."""
    game_map = {}
    for row in games.iter_rows(named=True):
        pair = (row["season"], *sorted((row["home_id"], row["away_id"])))
        game_map.setdefault(pair, []).append(row)
    accepted = {}
    for raw in rows:
        item = {k: raw.get(k) for k in (*IDS, *TEXT, *CLOCKS)}
        url = item["canonical_url"]
        if any(type(item[k]) is not int or item[k] < 1 for k in IDS) or any(
            not isinstance(item[k], str) or not item[k].strip() for k in TEXT
        ):
            raise ContractError("invalid_news_identity", str(url))
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.fragment
            or parsed.username
            or not news.fingerprint(item["headline"])
        ):
            raise ContractError("invalid_news_metadata", url)
        for k in CLOCKS:
            value = item[k]
            if k == "modified_at_utc" and value is None:
                continue
            if not isinstance(value, datetime) or value.utcoffset() is None:
                raise ContractError("invalid_news_clock", url)
            item[k] = value.astimezone(UTC)
        published = item["published_at_utc"]
        modified = item["modified_at_utc"] or published
        if (
            store.timestamp(item["published_at_raw"], url) != published
            or not published <= modified <= item["retrieved_at_utc"]
            or modified >= item["scheduled_utc"]
        ):
            raise ContractError("invalid_news_timing", url)
        pair = (
            item["season"],
            *sorted((item["source_team_id"], item["opponent_team_id"])),
        )
        matches = [
            g
            for g in game_map.get(pair, [])
            if published < g["scheduled_utc"] <= published + timedelta(days=30)
        ]
        if len(matches) != 1 or any(
            matches[0][k] != item[k]
            for k in ("game_id", "home_id", "away_id", "scheduled_utc")
        ):
            raise ContractError("ambiguous_news_game", url)
        item["assumed_available_at"] = modified
        # Keep logistics pages in the archive without scoring them as opinions.
        title = news.fingerprint(item["headline"])
        item["article_kind"] = (
            "guide"
            if title.startswith(("gameday ", "homecoming central "))
            else "preview"
        )
        if accepted.setdefault(url, item) != item:
            raise ContractError("conflicting_news_url", url)
    if not accepted:
        raise ContractError("empty_news_archive", "headlines", 3)
    return pl.DataFrame(
        list(accepted.values()),
        schema_overrides={"modified_at_utc": pl.Datetime("us", "UTC")},
    ).sort("published_at_utc", "canonical_url")


def _facts(headlines, aliases=None):
    for item in headlines.iter_rows(named=True):
        if item["article_kind"] != "preview":
            continue
        game = str(item["game_id"])
        subject = str(item["source_team_id"])
        if aliases is not None:
            if game not in aliases:
                continue
            subject = aliases[game][subject]
        url = item["canonical_url"]
        yield {
            "source": SOURCE,
            "key": sha256(url.encode()).hexdigest(),
            "revision": 0,
            "event_at": item["published_at_utc"],
            "published_at": item["published_at_utc"],
            "assumed_available_at": item["assumed_available_at"],
            "provenance": "reconstructed",
            "payload": {
                "subject_id": subject,
                "group_id": game,
                "headline": item["headline"],
                "url": url,
                "publisher": item["source"],
                "retrieved_at": item["retrieved_at_utc"],
            },
        }


def attach_news(home: Path, snapshot_id: str, headlines: pl.DataFrame):
    """Create a child of a CFB snapshot using its canonical subject IDs."""
    parent = store.read_snapshot(home, snapshot_id)
    if parent.manifest["parser_version"] != PARSER_VERSION or any(
        f["source"] == SOURCE for f in parent.facts
    ):
        raise ContractError("invalid_news_parent", snapshot_id)
    targets = {
        str(r["game_id"]): r
        for r in headlines.iter_rows(named=True)
        if r["article_kind"] == "preview"
    }
    aliases = {}
    for fact in parent.facts:
        game = fact["key"]
        if (
            fact["source"] != SCHEDULE_SOURCE
            or fact["tombstone"]
            or game not in targets
        ):
            continue
        data = fact["payload"]
        mapping = {
            str(data[f"raw_{side}_id"]): data[f"{side}_id"] for side in ("home", "away")
        }
        expected = targets[game]
        if (
            list(mapping) != [str(expected["home_id"]), str(expected["away_id"])]
            or store.timestamp(data["kickoff_at"], game) != expected["scheduled_utc"]
            or aliases.setdefault(game, mapping) != mapping
        ):
            raise ContractError("news_schedule_mismatch", game)
    if not aliases:
        raise ContractError("no_shared_news_games", snapshot_id, 3)
    return store.write_snapshot(
        home,
        [*parent.facts, *_facts(headlines, aliases)],
        parser_version=PARSER_VERSION,
        parent_ids=[snapshot_id],
    )


def materialize(home, games, headlines, minutes):
    """Coverage diagnostic. Include every game in the sampled seasons, even with no news."""
    snapshot = store.write_snapshot(
        home, _facts(headlines), parser_version="headlines.1"
    )
    decisions = []
    seasons = set(headlines["season"])
    for row in games.iter_rows(named=True):
        if row["season"] not in seasons:
            continue
        game = str(row["game_id"])
        decisions.append(
            {
                "row_id": game,
                "group_id": game,
                "home_id": str(row["home_id"]),
                "away_id": str(row["away_id"]),
                "decision_at": row["scheduled_utc"] - timedelta(minutes=minutes),
            }
        )
    result = features.build_features(
        decisions, snapshot, ["news"], registry=FEATURE_SPECS, domain="cfb"
    )
    return pl.DataFrame(
        [
            {
                "game_id": int(r["row_id"]),
                "decision_at": r["decision_at"],
                **r["values"],
            }
            for r in result["rows"]
        ],
        infer_schema_length=None,
    ), result["feature_id"]


def _build(root, out, inputs, *, games):
    rows = []
    for path in sorted(root.glob("*/pregame_headlines.parquet")):
        digest = inputs[path.relative_to(root).as_posix()]["sha256"]
        metadata = json.loads((path.parent / "manifest.json").read_bytes())
        if (
            metadata["sha256"] != digest
            or metadata["rows"] != inputs[path.relative_to(root).as_posix()]["rows"]
        ):
            raise ContractError("news_checksum_mismatch", path.parent.name, 4)
        rows.extend(pl.read_parquet(path).iter_rows(named=True))
    articles = validate(rows, games)
    articles.write_parquet(out / "headlines.parquet")
    return {
        "headlines": articles.height,
        "games": articles["game_id"].n_unique(),
        "guides_excluded_from_tone": articles.filter(
            pl.col("article_kind") == "guide"
        ).height,
        "duplicates": len(rows) - articles.height,
        "provenance": "reconstructed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify", "replay", "attach"))
    parser.add_argument("--snapshot")
    parser.add_argument("--home", type=Path)
    parser.add_argument("--base", type=Path, default=Path(".local"))
    parser.add_argument("--minutes", type=int, choices=HORIZONS, default=90)
    args = parser.parse_args()
    if args.action == "attach" and (not args.snapshot or not args.home):
        parser.error("attach requires --snapshot and --home")
    folder = args.base / "news"
    root, home = folder / "data", folder / "verified"
    games_dir = verified_tables(args.base)
    recipe = {
        "football": games_dir.parent.name,
        "adapter": sha256(
            Path(__file__).read_text(encoding="utf8").encode()
        ).hexdigest(),
        "scorer": sha256(
            Path(news.__file__).read_text(encoding="utf8").encode()
        ).hexdigest(),
        "feature": FEATURE_SPECS["news"].version,
    }
    if args.action == "build":
        games = pl.read_parquet(games_dir / "football/games.parquet")
        path = publication.publish(root, home, recipe, partial(_build, games=games))
    else:
        path = publication.verify(root, home, recipe)
    print(path / "tables/headlines.parquet")
    if args.action == "attach":
        child = attach_news(
            args.home, args.snapshot, pl.read_parquet(path / "tables/headlines.parquet")
        )
        print(child.snapshot_id)
    if args.action == "replay":
        table, feature_id = materialize(
            folder,
            pl.read_parquet(games_dir / "football/games.parquet"),
            pl.read_parquet(path / "tables/headlines.parquet"),
            args.minutes,
        )
        output = folder / f"{feature_id}.parquet"
        table.write_parquet(output)
        print(output)
        print(
            "games with visible news / all sampled-season games",
            table.filter(
                (pl.col("news_home_count") + pl.col("news_away_count")) > 0
            ).height,
            table.height,
        )


if __name__ == "__main__":
    main()
