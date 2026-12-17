import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from satlab.core.store import read_snapshot

GENERATOR = Path(__file__).resolve().parents[2] / "fixtures" / "cfb" / "generate.py"


def cli(folder, *args):
    run = subprocess.run(
        ["satlab", "cfb", *args],
        cwd=folder,
        env=dict(os.environ, SATLAB_HOME=str(folder / "home")),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert run.returncode == 0, (run.stdout, run.stderr)
    return json.loads(run.stdout)


@pytest.fixture
def inputs(tmp_path):
    subprocess.run(
        [sys.executable, str(GENERATOR), "--out", str(tmp_path), "--case", "hand"],
        check=True,
        cwd=tmp_path,
    )
    return tmp_path


def cohort(folder, *options):
    imported = cli(
        folder,
        "import",
        "--plays",
        "plays.parquet",
        "--schedule",
        "schedule.csv",
        "--outcomes",
        "outcomes.csv",
        "--aliases",
        "aliases.csv",
        *options,
    )
    snapshot_id = imported["snapshot_id"]
    replay = cli(folder, "decisions", "--id", snapshot_id, "--minutes", "90")
    assert replay["snapshot_id"] == snapshot_id
    return imported, replay


def edit_csv(path, change):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        columns = reader.fieldnames
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(change(rows))


def game_decisions(output, game="hand-1"):
    return [row for row in output["decisions"] if row["group_id"] == game]


def test_margin_and_cohort(inputs):
    imported, output = cohort(inputs)
    assert imported["exclusions"] == {"duplicate_play": 1, "conflicting_final": 1}
    assert output["exclusions"] == {
        "duplicate_play": 1,
        "conflicting_final": 1,
        "mixed_division": 1,
        "unresolved": 1,
    }
    (decision,) = game_decisions(output)
    (label,) = output["labels"]
    assert (decision["group_id"], decision["subject_id"], decision["away_id"]) == (
        "hand-1",
        "team-11",
        "team-12",
    )
    assert (decision["task"], decision["horizon"], decision["home_advantage"]) == (
        "pregame_margin",
        90,
        0,
    )
    assert label["row_id"] == decision["row_id"]
    assert label["target"] == 14
    assert datetime.fromisoformat(
        label["label_available_at"]
    ) == datetime.fromisoformat("2025-10-04T23:35:00Z")

    snapshot = read_snapshot(inputs / "home", imported["snapshot_id"])
    assert snapshot.manifest["parser_version"] == "cfb.1"
    primary = [
        fact["payload"]["raw"]
        for fact in snapshot.facts
        if fact["source"] == "cfb.plays" and fact["payload"]["game_id"] == "hand-1"
    ]
    assert sorted(
        (p["game_play_number"], p["homeTeamId"], p["awayTeamId"]) for p in primary
    ) == [(number, "11", "12") for number in range(1, 5)]

    def swap_teams(rows):
        return [
            dict(row, home_id=row["away_id"], away_id=row["home_id"])
            if row["game_id"] == "hand-1"
            else row
            for row in rows
        ]

    edit_csv(inputs / "schedule.csv", swap_teams)
    play_file = inputs / "plays.parquet"
    plays = pl.read_parquet(play_file)
    swapped = plays.with_columns(
        pl.when(pl.col("game_id") == "hand-1")
        .then(pl.col(other))
        .otherwise(pl.col(field))
        .alias(field)
        for field, other in (
            ("homeTeamId", "awayTeamId"),
            ("awayTeamId", "homeTeamId"),
            ("homeFinalScore", "awayFinalScore"),
            ("awayFinalScore", "homeFinalScore"),
        )
    )
    swapped.write_parquet(play_file)
    _, output = cohort(inputs)
    (decision_swapped,) = game_decisions(output)
    (label_swapped,) = output["labels"]
    assert decision_swapped["subject_id"] == "team-12"
    assert label_swapped["row_id"] == decision_swapped["row_id"]
    assert label_swapped["target"] == -14


def test_postponed_decisions(inputs):
    _, original = cohort(inputs)
    (issued,) = game_decisions(original)
    assert datetime.fromisoformat(issued["decision_at"]) == datetime.fromisoformat(
        "2025-10-04T18:30:00Z"
    )

    def reschedule(rows, ready_at):
        retained = [
            row for row in rows if row["game_id"] != "hand-1" or row["revision"] == "0"
        ]
        original_schedule = next(row for row in retained if row["game_id"] == "hand-1")
        return [
            *retained,
            dict(
                original_schedule,
                revision="1",
                ready_at=ready_at,
                kickoff_at="2025-10-04T22:00:00Z",
            ),
        ]

    schedule = inputs / "schedule.csv"
    edit_csv(schedule, lambda rows: reschedule(rows, "2025-10-04T18:45:00Z"))
    _, postponed = cohort(inputs)
    checkpoints = sorted(game_decisions(postponed), key=lambda row: row["decision_at"])
    assert [datetime.fromisoformat(row["decision_at"]) for row in checkpoints] == [
        datetime.fromisoformat("2025-10-04T18:30:00Z"),
        datetime.fromisoformat("2025-10-04T20:30:00Z"),
    ]
    kept, replacement = checkpoints
    assert kept == issued
    assert replacement["group_id"] == issued["group_id"]
    assert replacement["row_id"] != issued["row_id"]

    for ready in ["2025-10-04T18:00:00Z", "2025-10-04T18:30:00Z"]:
        edit_csv(schedule, lambda rows, ready=ready: reschedule(rows, ready))
        _, earlier_update = cohort(inputs)
        assert game_decisions(earlier_update) == [replacement]


def test_missing_identity_and_result(inputs):
    def add_alias(rows):
        conflicting = next(row for row in rows if row["raw_id"] == "15")
        return [
            *rows,
            dict(
                conflicting,
                canonical_id="other-15",
                effective_from="2024-01-01T00:00:00Z",
            ),
        ]

    edit_csv(inputs / "aliases.csv", add_alias)
    edit_csv(
        inputs / "schedule.csv",
        lambda rows: [
            dict(row, away_division="FBS", provenance="observed")
            if row["game_id"] == "hand-2"
            else row
            for row in rows
        ],
    )
    edit_csv(
        inputs / "outcomes.csv",
        lambda rows: [
            dict(row, received_at="", ready_at="", provenance="observed")
            if row["game_id"] == "hand-1"
            else row
            for row in rows
            if row["game_id"] != "hand-2"
        ],
    )
    (imported, observed) = cohort(inputs)
    assert imported["exclusions"]["overlapping_alias"] >= 1
    assert imported["exclusions"]["missing_receipt"] == 1
    assert not game_decisions(observed, "hand-3")
    (unfinished,) = game_decisions(observed, "hand-2")
    assert unfinished["home_advantage"] == 1
    assert observed["label_status"][unfinished["row_id"]] == "unresolved"
    assert observed["labels"] == []
    assert "reconstructed" not in observed["provenance"]

    _, reconstructed = cohort(inputs, "--reconstructed", "--delay-minutes", "240")
    assert game_decisions(reconstructed, "hand-2") == [unfinished]
    assert reconstructed["label_status"][unfinished["row_id"]] == "unresolved"
    (reconstructed_decision,) = game_decisions(reconstructed)
    (label,) = reconstructed["labels"]
    assert (label["row_id"], label["provenance"], label["target"]) == (
        reconstructed_decision["row_id"],
        "reconstructed",
        14,
    )
    assert datetime.fromisoformat(
        label["label_available_at"]
    ) == datetime.fromisoformat("2025-10-05T00:00:00Z")
    assert reconstructed["provenance"]["reconstructed"] > 0
    assert reconstructed["provenance"]["observed"] > 0
