"""Offline market and end-to-end replay acceptance checks."""

import json
import math
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import polars as pl
import pytest

from satlab.core.store import read_snapshot

T = datetime(2025, 9, 20, 18, 30, tzinfo=UTC)
SECOND = timedelta(seconds=1)
PENNY = Decimal("0.01")


def contract(venue="target", **changes):
    from satlab.markets.contracts import Contract

    fields = {
        "contract_id": f"{venue}-home",
        "group_id": "game-1",
        "side": "home",
        "settlement_authority": "invented-scorekeeper",
        "venue": venue,
        "currency": "USD",
        "event_start": T + timedelta(hours=1),
    }
    return Contract(**{**fields, **changes})


def test_normalized_quotes():
    from satlab.markets.consensus import BookQuote, consensus, price_movement

    target = contract()
    three = [
        BookQuote(
            venue,
            contract(venue),
            T - timedelta(seconds=120),
            T - SECOND,
            Decimal("1.80"),
            Decimal("2.20"),
        )
        for venue in ("a", "b", "c")
    ]
    stale = BookQuote(
        "stale",
        contract("stale"),
        T - timedelta(seconds=121),
        T - SECOND,
        Decimal("1.10"),
        Decimal("11.00"),
    )
    same_venue = BookQuote(
        "same-venue", target, T - SECOND, T, Decimal("8.00"), Decimal("1.10")
    )
    reversed_side = BookQuote(
        "flipped",
        contract("flipped", side="away"),
        T - SECOND,
        T,
        Decimal("1.10"),
        Decimal("8.00"),
    )
    different_rules = BookQuote(
        "regulation",
        contract("regulation", period="regulation", overtime_policy="exclude"),
        T - SECOND,
        T,
        Decimal("1.10"),
        Decimal("8.00"),
    )
    delayed = BookQuote(
        "future-receipt",
        contract("future-receipt"),
        T - SECOND,
        T + SECOND,
        Decimal("1.10"),
        Decimal("8.00"),
    )
    closed = BookQuote(
        "suspended",
        contract("suspended"),
        T - SECOND,
        T,
        Decimal("1.10"),
        Decimal("8.00"),
        status="suspended",
    )
    distractors = [stale, same_venue, reversed_side, different_rules, delayed, closed]

    expected = Decimal("2.20") / (Decimal("1.80") + Decimal("2.20"))
    cleaned = consensus(target, [*distractors, *three], T)
    assert Decimal(cleaned["probability"]) == expected == Decimal("0.55")
    assert set(cleaned["books"]) == {"a", "b", "c"}
    assert cleaned["reason"] is None
    sparse = consensus(target, [*distractors, *three[:2]], T)
    assert sparse["probability"] is None
    assert sparse["reason"] == "insufficient_books"

    mixed = [
        *three[:2],
        replace(three[2], side_odds=Decimal("2.40"), opposite_odds=Decimal("1.60")),
    ]
    assert Decimal(consensus(target, mixed, T)["probability"]) == Decimal("0.55")
    halted = replace(
        three[0], quote_id="a-closed", source_at=T, received_at=T, status="closed"
    )
    closed_book = consensus(target, [halted, *three], T)
    assert set(closed_book["books"]) == {"b", "c"}
    assert closed_book["reason"] == "insufficient_books"

    end = T + timedelta(minutes=30)
    later = [
        replace(
            quote,
            quote_id=f"later-{quote.quote_id}",
            source_at=end,
            received_at=end,
            side_odds=Decimal("1.60"),
            opposite_odds=Decimal("2.40"),
        )
        for quote in three
    ]
    movement = price_movement(target, [*three, *later], end)
    assert Decimal(movement["change"]) == Decimal("0.05")
    incomplete = price_movement(target, [*three, *later[:2]], end)
    assert (incomplete["change"], incomplete["reason"]) == (
        None,
        "insufficient_coverage",
    )


def test_partial_paper_fill():
    from satlab.markets.paper import DepthQuote, PaperDecision, Settlement, replay_paper

    target = contract()
    intent = PaperDecision(
        "request-1", target, T, Decimal("0.66"), forecast_key="frozen-1"
    )

    def depth(key, secs, ask, units, *, current=target):
        when = T + secs * SECOND
        return DepthQuote(key, current, when, when, Decimal(ask), units)

    quotes = [
        depth("decision", 0, "0.58", 100),
        depth("too-early", 1, "0.58", 100),
        depth("first-eligible", 3, "0.58", 3),
        depth("later", 4, "0.57", 9),
    ]
    played = T + timedelta(hours=4)
    win = Settlement(target, 0, "win", played, played + SECOND)
    correction = Settlement(target, 1, "loss", played, played + timedelta(days=1))
    (pending,) = replay_paper(
        [intent, intent], quotes, [win, correction], as_of=played
    )["rows"]
    assert pending["fill_size"] == 3
    assert pending["reason"] == "partial_fill"
    assert pending["settlement"] == "pending"
    assert pending["pnl"] is None
    assert datetime.fromisoformat(pending["arrival_at"]) == T + 2 * SECOND
    assert datetime.fromisoformat(pending["fill_at"]) == T + 3 * SECOND
    assert Decimal(pending["ask"]) == Decimal("0.58")
    assert Decimal(pending["fee"]) == 3 * PENNY
    assert Decimal(pending["cost"]) == 3 * (Decimal("0.58") + PENNY)

    won = replay_paper([intent], quotes, [win], as_of=played + SECOND)
    frozen = replay_paper([intent], quotes, [win, correction], as_of=played + SECOND)
    assert frozen == won
    (paid,) = won["rows"]
    assert paid["settlement"] == "win"
    assert Decimal(paid["pnl"]) == 3 * (1 - Decimal("0.58") - PENNY) == Decimal("1.23")
    lost = replay_paper(
        [intent], quotes, [win, correction], as_of=played + timedelta(days=1)
    )
    (changed,) = lost["rows"]
    assert changed["settlement"] == "loss"
    assert Decimal(changed["pnl"]) == -3 * (Decimal("0.58") + PENNY) == Decimal("-1.77")
    assert changed["fill_size"] == paid["fill_size"]

    another = replace(intent, decision_id="another", forecast_key="frozen-2")
    shared = replay_paper([another, intent], quotes[:3], [], as_of=played)["rows"]
    assert sorted(row["fill_size"] for row in shared) == [0, 3]

    (incompatible,) = replay_paper(
        [replace(intent, forecast_task="regulation_margin")], quotes, [], as_of=played
    )["rows"]
    assert (incompatible["fill_size"], incompatible["reason"]) == (
        0,
        "incompatible_forecast",
    )

    for competing, expected in [
        ([depth("too-dear", 2, "0.64", 5), quotes[2]], "price_moved"),
        ([depth("over-limit", 2, "0.59", 5), quotes[2]], "price_moved"),
        ([depth("tie-with-fees", 2, "0.63", 5), quotes[2]], "price_moved"),
        ([depth("unknown", 2, "0.58", None)], "unknown_depth"),
        ([depth("expired", 8, "0.58", 5)], "no_post_arrival_quote"),
    ]:
        (refusal,) = replay_paper([intent], [quotes[0], *competing], [], as_of=played)[
            "rows"
        ]
        assert (refusal["fill_size"], refusal["reason"]) == (0, expected)

    verify_caps(replay_paper, PaperDecision, DepthQuote)


def verify_caps(replay_paper, decision_type, quote_type):
    target = contract()
    decisions = []
    quotes = []

    def add(key, market, when, depth):
        decisions.append(
            decision_type(key, market, when, Decimal("0.66"), forecast_key=f"fit-{key}")
        )
        for label, seen, units in (
            ("pre", when, 20),
            ("post", when + 2 * SECOND, depth),
        ):
            quotes.append(
                quote_type(f"{key}-{label}", market, seen, seen, Decimal("0.58"), units)
            )

    add("same-1", target, T, 3)
    add("same-2", target, T + 10 * SECOND, 8)
    add("same-3", target, T + 20 * SECOND, 8)
    for index in range(2, 7):
        when = (
            T
            + (index * 20 + 5) * SECOND
            + (timedelta(days=7) if index == 6 else timedelta())
        )
        other = contract(
            contract_id=f"target-{index}",
            group_id=f"game-{index}",
            event_start=when + timedelta(hours=1),
        )
        add(f"group-{index}", other, when, 8)
    reports = replay_paper(
        decisions[::-1], quotes[::-1], [], as_of=T + timedelta(days=8)
    )
    by_key = {row["decision_id"]: row for row in reports["rows"]}
    assert (by_key["same-1"]["fill_size"], by_key["same-2"]["fill_size"]) == (3, 2)
    assert (by_key["same-3"]["fill_size"], by_key["same-3"]["reason"]) == (
        0,
        "game_cap",
    )
    assert [by_key[f"group-{i}"]["fill_size"] for i in range(2, 7)] == [5, 5, 5, 0, 5]
    assert by_key["group-5"]["reason"] == "week_cap"


OFFLINE_SCRIPT = """
import sys

def offline(event, arguments):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname"):
        raise AssertionError(f"Unexpected network activity in offline demo: {event}")

sys.addaudithook(offline)
sys.argv = ["satlab", "demo", "all", "--seed", "42"]
from satlab.cli import main
raise SystemExit(main())
"""


def demo(home):
    allowed = {
        "path",
        "systemroot",
        "windir",
        "userprofile",
        "appdata",
        "localappdata",
        "temp",
        "tmp",
        "home",
        "pythonpath",
    }
    env = {key: value for key, value in os.environ.items() if key.lower() in allowed}
    env.update(SATLAB_HOME=str(home), PYTHONIOENCODING="utf-8")
    home.mkdir()
    proc = subprocess.run(
        [sys.executable, "-P", "-c", OFFLINE_SCRIPT],
        cwd=home,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    return json.loads(proc.stdout)


def artifact(home, path):
    resolved = (home / path).resolve(strict=True)
    assert resolved.is_relative_to(home.resolve())
    return resolved


def check_run(home, directory):
    folder = artifact(home, directory)
    predictions = pl.read_parquet(folder / "predictions.parquet").to_dicts()
    folds = pl.read_parquet(folder / "folds.parquet").to_dicts()
    scores = json.loads((folder / "scores.json").read_text(encoding="utf-8"))
    fits = json.loads((folder / "fitted.json").read_text(encoding="utf-8"))["models"]
    labels = {
        (row["fold_id"], row["row_id"]): row["target"]
        for row in folds
        if row["table"] == "evaluation"
    }
    group_errors = defaultdict(lambda: defaultdict(list))
    values = {}
    for row in predictions:
        fold, model, row_id = row["fold_id"], row["model_id"], row["row_id"]
        key = (fold, model, row_id)
        assert key not in values
        values[key] = row["prediction"]
        actual = labels[fold, row_id]
        if actual is not None:
            if scores["metric"] == "mae":
                loss = abs(row["prediction"] - actual)
            else:
                assert scores["metric"] == "log_loss"
                assert actual in (0, 1)
                probability = min(1 - 1e-12, max(1e-12, row["prediction"]))
                loss = -math.log(probability if actual else 1 - probability)
            group_errors[model][row["group_id"]].append(loss)
    expected = {
        model: statistics.mean(statistics.mean(errors) for errors in grouped.values())
        for model, grouped in group_errors.items()
    }
    assert scores["primary"] == pytest.approx(expected, abs=1e-10)
    for model, paired in scores["paired"].items():
        assert paired["coverage"]["row_fraction"] == 1
        assert paired["improvement"] == pytest.approx(
            expected[scores["baseline"]] - expected[model], abs=1e-10
        )
    assert values
    assert {key[1] for key in values} == fits.keys()
    return predictions, values, scores, fits


def by_group(rows):
    indexed = {row["group_id"]: row for row in rows}
    assert len(indexed) == len(rows)
    return indexed


def inspect_paper(output, ledger):
    before = by_group(output["paper_before"]["rows"])
    after = by_group(output["paper"]["rows"])
    assert (
        before.keys()
        == after.keys()
        == {"week-03-1", "week-03-2", "week-04-1", "week-04-2"}
    )
    assert ledger["reports"]["original"] == output["paper_before"]
    assert ledger["reports"]["revised"] == output["paper"]
    filled = after["week-03-1"]
    earlier = before["week-03-1"]
    assert (earlier["settlement"], filled["settlement"]) == ("win", "loss")
    for key in ("decision_id", "ask", "fee", "cost", "fill_size", "fill_at"):
        assert earlier[key] == filled[key]

    (request,) = [
        item
        for item in ledger["decisions"]
        if item["decision_id"] == filled["decision_id"]
    ]
    at = datetime.fromisoformat(request["decision_at"])
    arrival = at + timedelta(seconds=2)
    matching = [
        quote
        for quote in ledger["depth_quotes"]
        if quote["contract"]["contract_id"] == request["contract"]["contract_id"]
    ]
    visible = [
        quote
        for quote in matching
        if datetime.fromisoformat(quote["received_at"]) <= at
    ]
    (initial,) = visible
    eligible = [
        quote
        for quote in matching
        if arrival
        <= datetime.fromisoformat(quote["received_at"])
        <= arrival + timedelta(seconds=5)
    ]
    first = min(
        eligible, key=lambda quote: datetime.fromisoformat(quote["received_at"])
    )
    assert Decimal(request["forecast"]) > Decimal(initial["ask"]) + PENNY + Decimal(
        "0.02"
    )
    assert datetime.fromisoformat(filled["fill_at"]) == datetime.fromisoformat(
        first["received_at"]
    )
    size, ask = min(5, first["depth"]), Decimal(first["ask"])
    assert (size, ask) == (3, Decimal("0.34"))
    cost = size * (ask + PENNY)
    for report, expected in [
        (output["paper_before"], size - cost),
        (output["paper"], -cost),
    ]:
        (row,) = [row for row in report["rows"] if row["fill_size"]]
        assert (row["fill_size"], Decimal(row["ask"])) == (size, ask)
        assert Decimal(row["fee"]) == size * PENNY
        assert Decimal(row["cost"]) == cost
        assert Decimal(row["pnl"]) == expected
        assert Decimal(report["totals"]["net_pnl"]) == expected

    assert all(
        row["fill_size"] == 0 and row["reason"]
        for group, row in after.items()
        if group != "week-03-1"
    )
    coverage = by_group(ledger["coverage"])
    unquoted = "week-04-2"
    assert not any(
        quote["contract"]["group_id"] == unquoted for quote in ledger["depth_quotes"]
    )
    assert not any(
        quote["contract"]["group_id"] == unquoted for quote in ledger["book_quotes"]
    )
    assert coverage[unquoted]["consensus"]["reason"] == "insufficient_books"
    assert coverage[unquoted]["price_movement_30m"]["change"] is None
    return filled["decision_id"]


def inspect_correction(output, home, forecast_id):
    snapshot_ids = output["snapshot_ids"]
    store = artifact(home, output["home"])
    original = read_snapshot(store, snapshot_ids["football"])
    corrected = read_snapshot(store, snapshot_ids["corrected_football"])
    labels = [
        row
        for row in corrected.facts
        if (row["source"], row["key"]) == ("cfb.outcomes", "week-03-1")
    ]
    old, late = sorted(labels, key=lambda row: row["revision"])
    assert old in original.facts and late not in original.facts
    assert late["known_at"] - old["known_at"] == timedelta(days=14)
    assert late["payload"]["home_score"] == old["payload"]["away_score"]
    assert late["payload"]["away_score"] == old["payload"]["home_score"]
    assert output["replay"]["before"]["payload"] == old["payload"]
    assert output["replay"]["after"]["payload"] == late["payload"]

    settled = output["settlement"]
    (issued,) = [
        row for row in output["forecasts"] if row["forecast_id"] == forecast_id
    ]
    for stage, status, target in [
        ("pending", "pending", None),
        ("original", "resolved", 1),
        ("revised", "revised", 0),
    ]:
        (report,) = [
            row for row in settled[stage]["scores"] if row["forecast_id"] == forecast_id
        ]
        assert (report["status"], report["target"]) == (status, target)
        assert report["prediction"] == issued["prediction"]


def test_clean_end_to_end(tmp_path):
    homes = (tmp_path / "one", tmp_path / "two")
    first, second = map(demo, homes)
    for field in (
        "snapshot_ids",
        "run_ids",
        "digests",
        "forecast_keys",
        "scores",
        "paper",
    ):
        assert first[field] == second[field]

    trained_models = {
        "football_margin": ("combined", "ridge"),
        "football_win": ("logistic", "logistic"),
        "demand": ("ridge", "ridge"),
    }
    for task in (*trained_models, "football_study"):
        checked = [
            check_run(
                home, artifact(home, output["paths"][f"{task}_predictions"]).parent
            )
            for home, output in zip(homes, (first, second), strict=True)
        ]
        (left_rows, left, left_scores, fits), (_, right, right_scores, _) = checked
        assert left == pytest.approx(right, abs=1e-10, rel=0)
        assert (
            left_scores["primary"]
            == right_scores["primary"]
            == first["scores"][task]["primary"]
        )
        assert (
            left_scores["paired"]
            == right_scores["paired"]
            == first["scores"][task]["paired"]
        )
        if task in trained_models:
            model, estimator = trained_models[task]
            assert {fit["estimator"] for fit in fits[model].values()} == {estimator}
            values = {
                row["prediction"] for row in left_rows if row["model_id"] == model
            }
            assert len(values) > 1
        if task.startswith("football"):
            assert "week-04-2" in {row["group_id"] for row in left_rows}
        if task == "football_win":
            held_out = {
                row["row_id"]: row["prediction"]
                for row in left_rows
                if row["model_id"] == "logistic"
            }
            for issued in first["forecasts"]:
                assert issued["prediction"] == pytest.approx(
                    held_out[issued["row_id"]], abs=1e-10, rel=0
                )

    ledger_path = artifact(homes[0], first["paths"]["paper_ledger"])
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    forecast_id = inspect_paper(first, ledger)
    inspect_correction(first, homes[0], forecast_id)
