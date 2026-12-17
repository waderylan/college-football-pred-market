import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from satlab.core.contracts import ContractError
from satlab.core.store import write_snapshot

T = datetime(2025, 9, 20, 18, 30, tzinfo=UTC)


def fact(source, key, event, ready, payload, revision=0):
    return {
        "source": source,
        "key": key,
        "event_at": event,
        "received_at": ready,
        "ready_at": ready,
        "payload": payload,
        "revision": revision,
        "provenance": "synthetic",
    }


def outcome(game, home, away, home_score, away_score, event, ready, revision=0):
    return fact(
        "cfb.outcomes",
        game,
        event,
        ready,
        {
            "home_id": home,
            "away_id": away,
            "home_score": home_score,
            "away_score": away_score,
        },
        revision,
    )


def schedule(result, *, neutral=True):
    event = result["event_at"]
    return fact(
        "cfb.schedule",
        result["key"],
        event,
        event - timedelta(days=3),
        {"neutral": neutral, "status": "scheduled"},
    )


def decision(row, home, away, *, at=T, game="current", neutral=True):
    return {
        "row_id": row,
        "group_id": game,
        "home_id": home,
        "away_id": away,
        "decision_at": at,
        "neutral": neutral,
        "horizon": 90,
        "subject_id": home,
        "task": "pregame_margin",
    }


def build_cfb(decisions, snapshot, names, **options):
    from satlab.core.features import build_features
    from satlab.domains.cfb.features import FEATURE_SPECS

    return build_features(
        decisions,
        snapshot,
        names,
        registry=options.pop("registry", FEATURE_SPECS),
        **options,
    )


def by_id(built):
    return {row["row_id"]: row for row in built["rows"]}


def materialize_cli(folder):
    generator = Path(__file__).resolve().parents[2] / "fixtures" / "cfb" / "generate.py"
    subprocess.run(
        [sys.executable, str(generator), "--out", str(folder), "--case", "hand"],
        check=True,
    )
    env = dict(os.environ, SATLAB_HOME=str(folder / "home"))

    def run(*args):
        result = subprocess.run(
            ["satlab", *args],
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert result.returncode == 0, (result.stdout, result.stderr)
        return json.loads(result.stdout)

    imported = run(
        "cfb",
        "import",
        "--plays",
        "plays.parquet",
        "--schedule",
        "schedule.csv",
        "--outcomes",
        "outcomes.csv",
        "--aliases",
        "aliases.csv",
    )
    args = (
        "features",
        "--id",
        imported["snapshot_id"],
        "--task",
        "pregame_margin",
        "--groups",
        "form,elo",
    )
    first = run(*args)
    second = run(*args)
    assert first["snapshot_id"] == imported["snapshot_id"]
    assert first["coverage"]["form_diff"] == {"present": 0, "missing": 2}
    assert first["coverage"]["elo_probability"] == {"present": 2, "missing": 0}
    assert first["cache_hit"] is False
    assert second == dict(first, cache_hit=True)


def test_form_as_of(tmp_path):
    older = T - timedelta(days=14)
    recent = T - timedelta(days=7)
    home_win = outcome("first", "A", "C", 21, 14, older, older)
    home_loss = outcome("second", "C", "A", 24, 21, recent, recent)
    away_win = outcome("third", "D", "B", 14, 20, recent, recent)
    # A current result must be ignored even if an upstream clock makes it appear old.
    current = outcome("current", "A", "B", 31, 3, recent, recent)
    later = outcome("late", "A", "C", 57, 7, recent, T + timedelta(microseconds=1))
    query = [decision("seen", "A", "B"), decision("cold", "A", "X", neutral=False)]
    ordinary = [home_win, home_loss, away_win, current]
    initial = by_id(build_cfb(query, write_snapshot(tmp_path, ordinary), ["form"]))
    assert {
        key: initial["seen"]["values"][key]
        for key in ("form_diff", "prior_count_home", "prior_count_away", "home_edge")
    } == {"form_diff": -4, "prior_count_home": 2, "prior_count_away": 1, "home_edge": 0}

    cold = initial["cold"]
    assert cold["values"]["form_diff"] is None
    assert cold["values"]["prior_count_away"] == 0
    assert cold["values"]["home_edge"] == 1
    assert cold["missing"]["form_diff"] is True
    assert cold["missing"]["prior_count_away"] is False
    assert cold["missing_reasons"]["form_diff"] == "no_away_history"

    current_edit = outcome("current", "A", "B", 3, 51, recent, recent)
    perturbed = [home_win, home_loss, away_win, current_edit, later]
    changed = by_id(build_cfb(query, write_snapshot(tmp_path, perturbed), ["form"]))
    assert changed == initial

    delayed = outcome("second", "C", "A", 24, 21, recent, T + timedelta(seconds=1))
    available = [home_win, delayed, away_win, current_edit, later]
    moved = by_id(build_cfb(query, write_snapshot(tmp_path, available), ["form"]))
    assert moved["seen"]["values"]["form_diff"] == 1
    assert moved["seen"]["values"]["prior_count_home"] == 1

    # These four games share an event time. The stable game key breaks the
    # tie at the five-game boundary, dropping the oldest +11 contribution.
    early = older - timedelta(days=7)
    extra = [
        outcome(f"older-{index}", "A", "D", 14 + margin, 14, early, early)
        for index, margin in enumerate((11, 1, 2, 3))
    ]
    extended = write_snapshot(tmp_path, [*ordinary, *reversed(extra)])
    window = by_id(build_cfb(query, extended, ["form"]))["seen"]["values"]
    assert (window["mean_margin_home"], window["prior_count_home"]) == (2, 5)


def test_elo_replay(tmp_path):
    old_event = T - timedelta(days=7)
    initial_ready = old_event + timedelta(hours=4)
    first = outcome("first", "A", "B", 10, 7, old_event, initial_ready)
    correction = outcome("first", "A", "B", 7, 10, old_event, T, revision=1)
    simultaneous = [
        outcome("live-a", "A", "B", 35, 3, T, T),
        outcome("live-b", "A", "B", 3, 35, T, T),
    ]
    facts = [first, correction, *simultaneous, *map(schedule, [first, *simultaneous])]
    queries = [
        decision("before", "A", "B", at=initial_ready - timedelta(microseconds=1)),
        decision("initial", "A", "B", at=initial_ready),
        decision("uncorrected", "A", "B", at=T - timedelta(microseconds=1)),
        decision("live-a", "A", "B", game="live-a"),
        decision("live-b", "A", "B", game="live-b", neutral=False),
    ]
    rows = by_id(build_cfb(queries, write_snapshot(tmp_path, facts), ["elo"]))
    expected = {
        "before": (1500, 1500, 0),
        "initial": (1510, 1490, 20),
        "uncorrected": (1510, 1490, 20),
        "live-a": (1490, 1510, -20),
        "live-b": (1490, 1510, 35),
    }
    for row_id, (home, away, delta) in expected.items():
        values = rows[row_id]["values"]
        assert (values["elo_home"], values["elo_away"], values["elo_delta"]) == (
            home,
            away,
            delta,
        )
        assert values["elo_probability"] == pytest.approx(
            1 / (1 + 10 ** (-delta / 400))
        )


def test_feature_batch_parity(tmp_path):
    from satlab.core.features import (
        FactInput,
        FeatureInputs,
        FeatureSpec,
        build_features,
    )
    from satlab.domains.cfb.features import FEATURE_SPECS

    event = T - timedelta(days=7)
    visible = [
        outcome("one", "A", "C", 10, 7, event, event),
        outcome("two", "B", "D", 10, 3, event, event),
    ]
    facts = [*visible, *map(schedule, visible)]
    snapshot = write_snapshot(tmp_path, facts)
    requests = [
        decision("z", "A", "B"),
        decision("a", "B", "A", neutral=False),
        decision("m", "A", "unknown"),
    ]
    names = ["form", "elo"]
    batch = build_cfb(requests, snapshot, names, cache_home=tmp_path)
    assert batch["cache_hit"] is False
    rows = by_id(batch)
    assert rows["z"]["values"]["form_diff"] == -4
    assert rows["m"]["missing"]["form_diff"] is True
    assert event in rows["z"]["input_known_at"].values()
    for query in requests:
        assert build_cfb([query], snapshot, names)["rows"] == [rows[query["row_id"]]]
    cached = build_cfb(
        list(reversed(requests)), snapshot, list(reversed(names)), cache_home=tmp_path
    )
    assert cached["cache_hit"] is True
    assert cached["feature_id"] == batch["feature_id"]
    assert by_id(cached) == rows

    registry = dict(
        FEATURE_SPECS, form=replace(FEATURE_SPECS["form"], version="changed")
    )
    versioned = build_cfb(
        requests, snapshot, names, registry=registry, cache_home=tmp_path
    )
    assert not versioned["cache_hit"]
    assert versioned["feature_id"] != batch["feature_id"]
    assert by_id(versioned) == rows

    correction = outcome("one", "A", "C", 21, 7, event, T, revision=1)
    changed = build_cfb(
        requests,
        write_snapshot(tmp_path, [*facts, correction]),
        names,
        cache_home=tmp_path,
    )
    assert not changed["cache_hit"]
    assert changed["feature_id"] != batch["feature_id"]
    assert by_id(changed)["z"]["values"]["form_diff"] == 7
    assert T in by_id(changed)["z"]["input_known_at"].values()

    marker = tmp_path / "feature-cache" / f"{batch['feature_id']}.json"
    partition_id = json.loads(marker.read_text(encoding="utf-8"))["snapshot_id"]
    data = tmp_path / "snapshots" / partition_id / "facts.parquet"
    content = bytearray(data.read_bytes())
    content[len(content) // 2] ^= 1
    data.write_bytes(content)
    with pytest.raises(ContractError) as invalid_partition:
        build_cfb(requests, snapshot, names, cache_home=tmp_path)
    assert invalid_partition.value.code == "checksum_mismatch"

    inputs = FeatureInputs(decision_fields={}, facts={}, upstream=("right",))
    left = FeatureSpec("left", "1", inputs, {"a": float}, lambda *args: {"a": 1.0})
    right = FeatureSpec(
        "right",
        "1",
        replace(inputs, upstream=("left",)),
        {"b": float},
        lambda *args: {"b": 1.0},
    )
    with pytest.raises(ContractError) as cycle:
        build_features(
            requests, snapshot, ["left"], registry={"left": left, "right": right}
        )
    assert cycle.value.code == "feature_cycle"

    base = FeatureSpec(
        "base",
        "1",
        FeatureInputs({"home_id": str}, {}),
        {"encoded": float},
        lambda decision, facts, upstream: {"encoded": float(len(decision["home_id"]))},
    )
    derived = FeatureSpec(
        "derived",
        "1",
        replace(base.inputs, upstream=("base",)),
        {"double": float},
        lambda decision, facts, upstream: {"double": 2 * upstream["encoded"]},
    )
    graph = {"base": base, "derived": derived}
    actual = build_features(requests[:1], snapshot, ["base", "derived"], registry=graph)
    assert actual["rows"][0]["values"] == {"encoded": 1.0, "double": 2.0}
    malformed = replace(base, compute=lambda *args: {"encoded": 1.0, "label": 42.0})
    with pytest.raises(ContractError) as output:
        build_features(requests, snapshot, ["base"], registry={"base": malformed})
    assert output.value.code == "invalid_feature_outputs"

    observed = []

    def measure(decision, facts, upstream):
        (row,) = facts["source"]
        if observed:
            return {"measurement": observed[0]}
        observed.append(row)
        return {"measurement": row.payload["value"]}

    source = write_snapshot(
        tmp_path,
        [
            fact("measurements", "hi", event, event, {"value": 3.0}),
            fact("measurements", "hi", event, T, {"value": 5.0}, revision=1),
        ],
    )
    probe = FeatureSpec(
        "probe",
        "1",
        FeatureInputs(
            decision_fields={},
            facts={"source": FactInput("measurements", {"value": float})},
        ),
        {"measurement": float},
        measure,
    )
    probe_registry = {"probe": probe}
    assert build_features(requests[:1], source, ["probe"], registry=probe_registry)[
        "rows"
    ][0]["values"] == {"measurement": 5.0}
    with pytest.raises(ContractError) as future:
        build_features(
            [decision("early", "A", "B", at=event)],
            source,
            ["probe"],
            registry=probe_registry,
        )
    assert future.value.code == "future_input"
    materialize_cli(tmp_path / "imported")
