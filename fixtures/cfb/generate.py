"""Generate invented football inputs for local replay and experiments."""

import argparse
import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

FIRST_WEEK = datetime(2025, 9, 6, 20, tzinfo=UTC)


def timestamp(when):
    return when.isoformat().replace("+00:00", "Z")


def game(game_id, kickoff, home, away, scores, *, away_division="FBS", neutral=False):
    schedule = {
        "game_id": game_id,
        "revision": 0,
        "ready_at": timestamp(kickoff - timedelta(days=5)),
        "kickoff_at": timestamp(kickoff),
        "home_id": home,
        "away_id": away,
        "home_division": "FBS",
        "away_division": away_division,
        "neutral": str(neutral).lower(),
        "status": "scheduled",
        "provenance": "synthetic",
    }
    outcome = {
        "game_id": game_id,
        "revision": 0,
        "received_at": timestamp(kickoff + timedelta(hours=3, minutes=30)),
        "ready_at": timestamp(kickoff + timedelta(hours=3, minutes=35)),
        "status": "final",
        "provenance": "synthetic",
    }
    plays = [
        {
            "game_id": game_id,
            "game_play_number": number,
            "homeTeamId": home,
            "awayTeamId": away,
            "homeFinalScore": scores[0],
            "awayFinalScore": scores[1],
            "period": number,
            "wallclock": timestamp(kickoff + timedelta(minutes=40 * number)),
        }
        for number in range(1, 5)
    ]
    return schedule, outcome, plays


def hand_worked():
    kickoff = FIRST_WEEK.replace(month=10, day=4)
    primary = game("hand-1", kickoff, "11", "12", (31, 17), neutral=True)
    primary[2].append(primary[2][0].copy())
    mixed = game("hand-2", kickoff, "13", "14", (28, 7), away_division="FCS")
    conflict = game("hand-3", kickoff, "15", "16", (21, 10))
    conflict[2][-1]["homeFinalScore"] = 24
    return [primary, mixed, conflict]


def season(weeks):
    games = []
    for week in range(weeks):
        kickoff = FIRST_WEEK + timedelta(weeks=week)
        fixtures = [
            [("11", "12"), ("13", "14")],
            [("13", "11"), ("12", "14")],
            [("11", "14"), ("12", "13")],
        ][week % 3]
        for number, (home, away) in enumerate(fixtures, 1):
            home_score = 16 + 3 * (17 - int(home)) + (week % 3)
            away_score = 14 + 3 * (17 - int(away))
            games.append(
                game(
                    f"week-{week + 1:02}-{number}",
                    kickoff + timedelta(minutes=30 * (number - 1)),
                    home,
                    away,
                    (home_score, away_score),
                    neutral=week % 4 == 2 and number == 2,
                )
            )
    return games


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate(out, games):
    out.mkdir(parents=True, exist_ok=True)
    schedules, outcomes, play_groups = zip(*games, strict=True)
    teams = sorted(
        {row[field] for row in schedules for field in ("home_id", "away_id")}
    )
    aliases = [
        {
            "provider": "sportsdataverse",
            "raw_id": team,
            "canonical_id": f"team-{team}",
            "effective_from": "2020-01-01T00:00:00Z",
            "effective_to": "",
        }
        for team in teams
    ]
    write_csv(out / "schedule.csv", schedules)
    write_csv(out / "outcomes.csv", outcomes)
    write_csv(out / "aliases.csv", aliases)
    pl.DataFrame([play for rows in play_groups for play in rows]).write_parquet(
        out / "plays.parquet"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--weeks", type=int, default=8)
    parser.add_argument("--case", choices=("season", "hand"), default="season")
    args = parser.parse_args()
    if args.weeks < 1:
        parser.error("--weeks must be positive")
    generate(args.out, hand_worked() if args.case == "hand" else season(args.weeks))


if __name__ == "__main__":
    main()
