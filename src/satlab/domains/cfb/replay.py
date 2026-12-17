"""Read-only play and held-out forecast overlays for a single archived game."""

import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from satlab.domains.cfb.play_summary import SOURCE_FIELDS, summarize_play
from satlab.domains.cfb.possessions import DRIVE_CLASSES


def _spot(yard):
    return yard if yard is not None and 0 <= yard <= 100 else None


def _event(row, game):
    home, away = game["home_id"], game["away_id"]
    kickoff = row.get("kickoff_play")
    team = row.get("start.team.id")
    if team not in (home, away):
        team = None if kickoff else row["pos_team_id"]
    start = _spot(row.get("start.yardLine"))
    end = _spot(row.get("end.yardLine"))
    # The feed can use the next kickoff spot as the end of a made field goal.
    if row.get("type.text") == "Field Goal Good":
        end = {home: 100, away: 0}.get(team)
    minute, second = row["clock_minutes"], row["clock_seconds"]
    clock = None if None in (minute, second) else f"{minute}:{second:02d}"
    return {
        "number": row["game_play_number"],
        "period": row["period"],
        "clock": clock,
        "team_id": team,
        "down": None if kickoff else row["start_down"],
        "distance": None if kickoff else row["start_distance"],
        "start": start,
        "end": end,
        "yards": row["stat_yardage"],
        "type": row.get("type.text") or row["orig_play_type"] or "Play",
        "text": row["text"] or "",
        "home_score": row.get("homeScore"),
        "away_score": row.get("awayScore"),
        "home_before": row["start_home_score"],
        "away_before": row["start_away_score"],
        "drive_id": row["drive_id"],
        "scoring": bool(row.get("scoring_play")),
        "turnover": bool(row.get("isTurnover") or row.get("turnover_vec")),
        "epa": row["EPA"],
    }


def field(tables, root, game, output=None):
    year = game["season"]
    result = {"plays": [], "in_game": None}
    source = root / "sportsdataverse"
    teams = pl.read_parquet(
        source / f"espn_cfb_teams/cfb_teams_{year}.parquet",
        columns=["team_id", "abbreviation", "color"],
    )
    for side in ("home", "away"):
        team = teams.filter(pl.col("team_id") == game[side + "_id"])
        color = team["color"][0] if team.height else None
        result[side + "_abbr"] = team["abbreviation"][0] if team.height else None
        result[side + "_color"] = (
            "#" + color if re.fullmatch("[0-9a-fA-F]{6}", color or "") else None
        )
    if not game["plays"]:
        return result
    match = (pl.col("season") == year) & (pl.col("game_id") == game["game_id"])
    # Require both source identity and sequence to avoid reintroducing rejected plays.
    keys = ["game_play_number", "source_play_id"]
    facts = pl.scan_parquet(tables / "football/plays.parquet").filter(match).collect()
    probabilities = {}
    if output is not None and (output / "zoo/in_game/catalog.js").is_file():
        from satlab.domains.cfb import in_game

        result["in_game"] = in_game.summary(output, year)
        if result["in_game"]:
            probabilities = in_game.predict_game(
                output, year, game["game_id"], game["home_id"], facts
            )
    archive = pl.scan_parquet(source / f"espn_cfb_pbp/play_by_play_{year}.parquet")
    raw_fields = set(archive.collect_schema().names())
    # Optional source fields vary across seasons and older fixture schemas.
    columns = [
        name
        for name in SOURCE_FIELDS
        if name in raw_fields and name not in facts.columns
    ]
    team_fields = {"start.team.id", "end.team.id", "penalty_team_id"}
    raw = (
        archive.filter(match)
        .select(
            pl.col("game_play_number").cast(pl.Int64),
            pl.col("id").cast(pl.String).alias("source_play_id"),
            *(
                pl.col(name).cast(pl.Int64, strict=False)
                if name in team_fields
                else pl.col(name)
                for name in columns
            ),
            "text",
            "EPA",
        )
        .unique(keys, keep="first")
    )
    joined = (
        facts.lazy()
        .join(raw, on=keys, validate="1:1")
        .sort("game_play_number")
        .collect()
    )
    if joined.height != game["plays"]:
        raise ValueError("Play identities disagree with verified coverage")
    abbreviations = {side: result[side + "_abbr"] for side in ("home", "away")}
    for row in joined.iter_rows(named=True):
        event = _event(row, game)
        event["summary"] = summarize_play(row, game, event, abbreviations)
        event["source"] = {name: row[name] for name in SOURCE_FIELDS if name in row}
        event["source"]["id"] = row["source_play_id"]
        event["home_win"] = probabilities.get(event["number"])
        result["plays"].append(event)
    return result


def _line(label, prediction, actual, *, drive=None, team=None):
    return {
        "label": label,
        "prediction": prediction,
        "actual": actual,
        "drive_id": drive,
        "team_id": team,
    }


def _passers(root, game, data):
    year = game["season"]
    athletes = (
        pl.scan_parquet(
            root / f"sportsdataverse/espn_cfb_player_box/player_box_{year}.parquet"
        )
        .select("athlete_id", "athlete_name")
        .unique()
        .collect()
    )
    names = dict(athletes.iter_rows())
    names[0] = "Unseen passer"

    def name(row):
        key = row["candidate_id"]
        return names.get(key) or f"Player {key}"

    for group in data.partition_by("team_id"):
        top = group.sort("prediction", descending=True).row(0, named=True)
        actual = group.filter(pl.col("target") == 1).row(0, named=True)
        side = "home" if top["team_id"] == game["home_id"] else "away"
        yield _line(
            f"{game[side]} · first-half passer",
            f"{name(top)} ({top['prediction']:.1%})",
            name(actual),
            team=top["team_id"],
        )


@dataclass(frozen=True)
class Forecast:
    path: Path
    name: str
    task: str

    def games(self, games):
        ids = set(pl.read_parquet(self.path, columns=["game_id"])["game_id"])
        return [game for game in games if game["game_id"] in ids]

    def describe(self, root, game):
        data = (
            pl.scan_parquet(self.path)
            .filter(
                (pl.col("game_id") == game["game_id"])
                & (pl.col("season") == game["season"])
            )
            .collect()
        )
        rows = []
        if self.task == "passer" and data.height:
            rows.extend(_passers(root, game, data))
        elif self.task == "drive":
            for row in data.iter_rows(named=True):
                probs = {
                    v.replace("_", " "): row[f"probability_{k}"]
                    for k, v in DRIVE_CLASSES.items()
                }
                best = max(probs, key=probs.get)
                rows.append(
                    _line(
                        "Drive start",
                        f"{best} ({probs[best]:.1%})",
                        DRIVE_CLASSES[row["target"]].replace("_", " "),
                        drive=row["drive_id"],
                    )
                )
                rows[-1]["probabilities"] = [
                    {"label": label, "probability": probs[label]}
                    for label in sorted(probs, key=probs.get, reverse=True)
                ]
        elif data.height:
            row = data.row(0, named=True)
            if self.task == "margin":
                rows.append(
                    _line(
                        "Home margin",
                        f"{row['prediction']:+.1f}",
                        f"{row['target']:+g}",
                    )
                )
            else:
                rows.append(
                    _line(
                        "Regulation possessions",
                        f"{row['prediction']:.1f}",
                        f"{row['target']:g}",
                    )
                )
                rows.append(
                    _line(
                        "Regulation points",
                        f"{row['total_prediction']:.1f}",
                        f"{row['regulation_total']:g}",
                    )
                )
        result = {"task": self.task, "name": self.name, "rows": rows}
        if self.task == "margin" and data.height:
            result.update(home_win=row["win_probability"], margin=row["prediction"])
        return result
