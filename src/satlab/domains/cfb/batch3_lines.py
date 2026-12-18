"""Archived Prediction Tracker spreads joined to verified ESPN games.

The files give season and week only, with no quote time or sportsbook. `line` is
the archived updated spread and `lineopen` the opening spread; positive values
favor the home team. Each matched row must reproduce the verified final score.
"""

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import polars as pl

KEY = ["season", "game_id"]
SOURCE = "prediction_tracker"
# Prediction Tracker abbreviations and 16-character truncations.
EXPLICIT = {
    "Miami (Fla.)": "Miami",
    "Miami (Ohio)": "Miami (OH)",
    "Mississippi": "Ole Miss",
    "Louisiana-Lafayette": "Louisiana",
    "Louisiana-Lafaye": "Louisiana",
    "Troy St.": "Troy",
    "Texas-San Antoni": "UTSA",
    "Texas-San Antonio": "UTSA",
    "NC St.": "NC State",
    "South Florida": "South Florida Bulls",
    "Louisiana-Monroe": "UL Monroe",
    "Appalachian St.": "App State",
    "Sam Houston St.": "Sam Houston",
}
ABBREVIATIONS = (
    (r"\bMich\.", "Michigan"),
    (r"\bIll\.", "Illinois"),
    (r"\bTenn\.", "Tennessee"),
    (r"\bVa\.", "Virginia"),
    (r"\bFla\.", "Florida"),
    (r"\bSt\.", "State"),
)
NAME_FIELDS = (
    "display_name",
    "short_display_name",
    "school",
    "nickname",
    "location",
    "alt_name1",
    "alt_name2",
    "alt_name3",
)


def normalize(value):
    text = unicodedata.normalize("NFKD", value or "").casefold()
    return re.sub(r"[^a-z0-9]", "", text)


def _expand(name):
    name = EXPLICIT.get(name, name)
    for pattern, replacement in ABBREVIATIONS:
        name = re.sub(pattern, replacement, name)
    return name


def team_index(teams):
    aliases = defaultdict(set)
    for row in teams.to_dicts():
        for field in NAME_FIELDS:
            alias = normalize(row.get(field))
            if len(alias) >= 3:
                aliases[alias].add(row["team_id"])
    return aliases


def resolve(aliases, name):
    """One ESPN team ID for a Prediction Tracker name, or None if absent or shared."""
    for candidate in (name, _expand(name)):
        hits = aliases.get(normalize(candidate), set())
        if len(hits) == 1:
            return next(iter(hits))
    return None


def _number(value):
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def match_season(rows, games, labels, aliases):
    """Match one season's rows by team pair, using week order for repeat pairs."""
    pairs = defaultdict(list)
    for game in games.sort("scheduled_utc").to_dicts():
        pairs[frozenset((game["home_id"], game["away_id"]))].append(game)
    scores = {row["game_id"]: row for row in labels.to_dicts()}
    pending = defaultdict(list)
    reasons = defaultdict(int)
    for row in rows:
        if not row.get("Home") or row["Home"][0].isdigit():
            continue
        home, away = resolve(aliases, row["Home"]), resolve(aliases, row["Road"])
        if home is None or away is None:
            reasons["unresolved_team"] += 1
            continue
        pending[frozenset((home, away))].append((home, row))
    matched = []
    for pair, items in pending.items():
        candidates = pairs.get(pair, [])
        if not candidates:
            reasons["no_verified_game"] += len(items)
            continue
        if len(candidates) != len(items):
            reasons["ambiguous_repeat_pair"] += len(items)
            continue
        items.sort(key=lambda item: _number(item[1].get("week")) or 0)
        for game, (pt_home, row) in zip(candidates, items, strict=True):
            sign = 1.0 if pt_home == game["home_id"] else -1.0
            label = scores.get(game["game_id"])
            home_points = _number(row.get("hscore" if sign > 0 else "vscore"))
            away_points = _number(row.get("vscore" if sign > 0 else "hscore"))
            if label is None or (home_points, away_points) != (
                float(label["home_score"]),
                float(label["away_score"]),
            ):
                reasons["score_mismatch"] += 1
                continue

            def line(name, sign=sign, row=row):
                value = _number(row.get(name))
                return None if value is None else sign * value

            matched.append(
                {
                    "season": game["season"],
                    "game_id": game["game_id"],
                    "week": int(_number(row.get("week")) or 0),
                    "line_close": line("line"),
                    "line_open": line("lineopen"),
                    "line_ratings_mean": line("lineavg"),
                    "pt_home_is_espn_home": sign > 0,
                }
            )
    reasons["matched"] = len(matched)
    return matched, dict(reasons)


def _verified_files(data):
    manifest = json.loads((data / "markets/markets_manifest.json").read_text("utf8"))
    files = {}
    for entry in manifest["files"]:
        if not entry["path"].startswith(SOURCE + "/"):
            continue
        path = data / "markets" / entry["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"Prediction Tracker file changed: {entry['path']}")
        season = int(re.search(r"(\d{4})", entry["path"]).group(1))
        files[season] = (path, digest)
    return files


def build(home: Path, tables: Path):
    """Return matched lines and a coverage report for every archived season."""
    data = home / "data"
    games = pl.read_parquet(tables / "football/games.parquet")
    labels = pl.read_parquet(tables / "football/labels.parquet")
    frames, coverage, digests = [], {}, {}
    for season, (path, digest) in sorted(_verified_files(data).items()):
        teams = pl.read_parquet(
            data / f"sportsdataverse/espn_cfb_teams/cfb_teams_{season}.parquet"
        )
        rows = pl.read_csv(
            path,
            infer_schema_length=0,
            truncate_ragged_lines=True,
            encoding="utf8-lossy",
        ).to_dicts()
        matched, reasons = match_season(
            rows,
            games.filter(pl.col("season") == season),
            labels.filter(pl.col("season") == season),
            team_index(teams),
        )
        coverage[season] = reasons | {"source_rows": len(rows)}
        digests[season] = digest
        if matched:
            frames.append(pl.DataFrame(matched))
    lines = pl.concat(frames).sort(KEY)
    if lines.select(pl.struct(KEY).is_duplicated().any()).item():
        raise ValueError("A verified game matched more than one archived line")
    return lines, {"coverage": coverage, "source_sha256": digests}
