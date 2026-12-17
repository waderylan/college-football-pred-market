"""Acceptance checks for point-in-time demand and shared domain execution."""

import json
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from satlab.core.store import read_snapshot, write_snapshot

ROOT = Path(__file__).resolve().parents[2]
DAY = timedelta(days=1)
ANCHOR = datetime(2025, 9, 15, tzinfo=UTC)

IMPORT_GUARD = """
import importlib.abc
import sys

blocked = sys.argv[1]
assert not any(n == blocked or n.startswith(blocked + '.') for n in sys.modules)
violations = []

class BlockOtherDomain(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == blocked or fullname.startswith(blocked + '.'):
            violations.append(fullname)
            raise ImportError(f'Forbidden domain import: {fullname}')
        return None

sys.meta_path.insert(0, BlockOtherDomain())
sys.argv = ['satlab', *sys.argv[2:]]
from satlab.cli import main
status = main()
assert not violations, violations
raise SystemExit(status)
"""


def guarded_cli(home, blocked, *args):
    run = subprocess.run(
        [sys.executable, "-P", "-c", IMPORT_GUARD, blocked, *map(str, args)],
        cwd=ROOT,
        env=dict(os.environ, SATLAB_HOME=str(home)),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert run.returncode == 0, (run.stdout, run.stderr)
    return json.loads(run.stdout)


def run_rows(home, run_id):
    return pl.read_parquet(home / "runs" / run_id / "predictions.parquet").to_dicts()


def recompute_mae(home, result, targets):
    by_model = defaultdict(lambda: defaultdict(list))
    for row in run_rows(home, result["run_id"]):
        expected = targets(row)
        error = abs(row["prediction"] - expected)
        by_model[row["model_id"]][row["group_id"]].append(error)
    assert set(by_model) == set(result["primary"])
    assert len(by_model) >= 2
    for model_id, groups in by_model.items():
        expected = statistics.mean(
            statistics.mean(errors) for errors in groups.values()
        )
        assert result["primary"][model_id] == pytest.approx(expected, abs=1e-10)
    return by_model


def demand_scores(home, result, snapshot):
    from satlab.domains.demand.decisions import demand_decision

    config = json.loads(
        (home / "runs" / result["run_id"] / "config.json").read_text(encoding="utf-8")
    )
    score_at = datetime.fromisoformat(config["score_as_of"])
    versions = {}
    entity_days = defaultdict(set)
    for row in snapshot.facts:
        if row["source"] != "demand.sales" or row["known_at"] > score_at:
            continue
        payload = row["payload"]
        day = row["event_at"].date()
        entity = payload["store_id"], payload["product_id"]
        key = demand_decision(*entity, day)["row_id"]
        if key not in versions or versions[key][0] < row["revision"]:
            versions[key] = (row["revision"], payload["units"], day.isoformat())
        entity_days[entity].add(day)
    assert len({store for store, _ in entity_days}) >= 2
    assert len({product for _, product in entity_days}) >= 2
    assert min(map(len, entity_days.values())) >= 42

    def actual(prediction):
        revision, target, day = versions[prediction["row_id"]]
        assert (prediction["group_id"], prediction["label_revision"]) == (day, revision)
        assert prediction["decision_at"].date().isoformat() == day
        assert prediction["horizon"] == 1440
        return target

    by_model = recompute_mae(home, result, actual)
    assert by_model.keys() == {"mean", "ridge"}
    assert all(len(errors) == 4 for errors in by_model["ridge"].values())
    learned = [
        row["prediction"]
        for row in run_rows(home, result["run_id"])
        if row["model_id"] == "ridge"
    ]
    assert max(learned) - min(learned) > 1


def test_demand_lag_by_entity(tmp_path):
    from satlab.core.features import build_features
    from satlab.domains.demand.decisions import demand_decision
    from satlab.domains.demand.features import FEATURE_SPECS
    from satlab.domains.demand.source import sales_fact

    def sale(store, item, days_ago, units, *, received=None, revision=0):
        day = ANCHOR - days_ago * DAY
        return sales_fact(
            store,
            item,
            day.date(),
            units,
            received if received is not None else day + DAY,
            revision=revision,
            provenance="synthetic",
        )

    entities = (("north", "a"), ("north", "b"), ("south", "a"))
    decisions = [demand_decision(*entity, ANCHOR.date()) for entity in entities]

    def evaluate(facts):
        snapshot = write_snapshot(tmp_path, facts)
        built = build_features(
            decisions, snapshot, ["history"], registry=FEATURE_SPECS, domain="demand"
        )
        by_id = {row["row_id"]: row for row in built["rows"]}
        return [by_id[decision["row_id"]] for decision in decisions]

    common = [
        sale("north", "a", 7, 0),
        sale("north", "a", 14, 4),
        sale("north", "a", 1, 8),
        sale("north", "b", 1, 4),
        sale("south", "a", 7, 99),
    ]
    available = sale("north", "b", 7, 12)
    initial = evaluate([*common, available])
    assert [row["values"] for row in initial] == [
        {"lag_7": 0, "trailing_mean_7": 4, "visible_days": 3, "day_of_week": 0},
        {"lag_7": 12, "trailing_mean_7": 8, "visible_days": 2, "day_of_week": 0},
        {"lag_7": 99, "trailing_mean_7": 99, "visible_days": 1, "day_of_week": 0},
    ]
    assert initial[0]["missing"]["lag_7"] is False
    delayed = sale("north", "b", 7, 12, received=ANCHOR + timedelta(microseconds=1))
    later = evaluate([*common, delayed])
    assert (later[0], later[2]) == (initial[0], initial[2])
    assert later[1]["values"] == {
        "lag_7": None,
        "trailing_mean_7": 4,
        "visible_days": 1,
        "day_of_week": 0,
    }
    assert later[1]["missing"]["lag_7"] is True
    assert later[1]["missing_reasons"]["lag_7"]

    for units in (1, 7000):
        current = sale("north", "a", 0, units, received=ANCHOR)
        assert evaluate([*common, available, current]) == initial

    correction = sale("north", "b", 7, 20, received=ANCHOR, revision=1)
    revised = evaluate([*common, available, correction])
    assert revised[1]["values"]["lag_7"] == 20
    assert revised[1]["values"]["trailing_mean_7"] == 12


def test_domain_independence(tmp_path):
    demand_home = tmp_path / "retail"
    no_cfb = "satlab.domains.cfb"
    demo = guarded_cli(demand_home, no_cfb, "demo", "demand", "--seed", "42")
    snapshot_id = demo["snapshot_id"]
    demand_run = guarded_cli(
        demand_home, no_cfb, "run", "configs/demand.yaml", "--snapshot", snapshot_id
    )
    assert demand_run["run_id"] == demo["run_id"]
    snapshot = read_snapshot(demand_home, snapshot_id)
    demand_scores(demand_home, demand_run, snapshot)

    football_home = tmp_path / "football"
    data = football_home / "data"
    subprocess.run(
        [sys.executable, str(ROOT / "fixtures/cfb/generate.py"), "--out", str(data)],
        check=True,
    )
    no_demand = "satlab.domains.demand"
    cfb_import = guarded_cli(
        football_home,
        no_demand,
        "cfb",
        "import",
        "--plays",
        data / "plays.parquet",
        "--schedule",
        data / "schedule.csv",
        "--outcomes",
        data / "outcomes.csv",
        "--aliases",
        data / "aliases.csv",
    )
    cfb_run = guarded_cli(
        football_home,
        no_demand,
        "run",
        "configs/cfb_margin.yaml",
        "--snapshot",
        cfb_import["snapshot_id"],
    )
    margins = {}
    for play in pl.read_parquet(data / "plays.parquet").to_dicts():
        key = play["game_id"]
        margin = play["homeFinalScore"] - play["awayFinalScore"]
        assert margins.setdefault(key, margin) == margin
    cfb_losses = recompute_mae(
        football_home, cfb_run, lambda row: margins[row["group_id"]]
    )
    assert cfb_losses.keys() >= {"mean", "elo_line", "combined"}


def alternate_registry(power):
    from satlab.core.features import FeatureInputs, FeatureSpec

    def compute(decision, facts, upstream):
        return {"shared": float(decision["reading"] ** power)}

    # Both callbacks have the same source, qualified name and bytecode location.
    # Domain namespace is the only distinction visible to the generic cache.
    return {
        "shared": FeatureSpec(
            "shared", "1", FeatureInputs({"reading": int}), {"shared": float}, compute
        )
    }


def shared_data(home):
    facts = []
    for index, reading in enumerate((-2, -1, 1, 2, -3, 3)):
        at = ANCHOR + index * DAY
        facts.append(
            {
                "source": "fixture.reading",
                "key": f"reading-{index}",
                "event_at": at,
                "received_at": at,
                "ready_at": at,
                "revision": 0,
                "payload": {"value": reading},
                "provenance": "synthetic",
            }
        )
    return write_snapshot(home, facts)


def shared_dataset(snapshot, horizon):
    decisions, labels = [], []
    for fact in snapshot.facts:
        key, at, value = fact["key"], fact["event_at"], fact["payload"]["value"]
        decisions.append(
            {
                "row_id": key,
                "group_id": key,
                "subject_id": key,
                "task": "probe",
                "horizon": horizon,
                "decision_at": at,
                "reading": value,
                "provenance": "synthetic",
            }
        )
        labels.append(
            {
                "row_id": key,
                "target": 3 * value,
                "revision": 0,
                "label_available_at": at,
                "provenance": "synthetic",
            }
        )
    return {"decisions": decisions, "labels": labels}


def test_domain_cache_separation(tmp_path):
    from satlab.core.config import ExperimentConfig
    from satlab.core.features import build_features
    from satlab.core.runner import run_experiment
    from satlab.models.estimators import fit_model

    cases = [("cfb", 1), ("demand", 2)]
    for order, sequence in enumerate((cases, list(reversed(cases)))):
        home = tmp_path / str(order)
        snapshot = shared_data(home)
        decisions = shared_dataset(snapshot, 1440)["decisions"]
        feature_ids, run_ids = set(), set()
        for domain, power in sequence:
            registry = alternate_registry(power)
            kwargs = {"registry": registry, "cache_home": home, "domain": domain}
            built = build_features(decisions, snapshot, ["shared"], **kwargs)
            assert built["cache_hit"] is False
            assert {
                row["row_id"]: row["values"]["shared"] for row in built["rows"]
            } == {row["row_id"]: row["reading"] ** power for row in decisions}
            feature_ids.add(built["feature_id"])
            config = ExperimentConfig(
                version=1,
                experiment="cache-probe",
                variant="001",
                domain=domain,
                task="probe",
                minutes_before=1440,
                features=["shared"],
                models=[{"id": "ridge", "estimator": "ridge", "alpha": 1.0}],
                metric="mae",
                baseline="ridge",
                windows=[
                    [(ANCHOR + 4 * DAY).isoformat(), (ANCHOR + 6 * DAY).isoformat()]
                ],
                score_as_of=(ANCHOR + 6 * DAY).isoformat(),
            )
            result = run_experiment(
                home,
                snapshot,
                config,
                dataset_builder=shared_dataset,
                feature_registry=registry,
                estimator_factory=fit_model,
                lock_path=ROOT / "uv.lock",
            )
            run_ids.add(result["run_id"])
            values = {
                row["row_id"]: row["prediction"]
                for row in run_rows(home, result["run_id"])
            }
            # Ridge sees four standardized training values. Linear x retains
            # 4/(4+1) of its 3x slope, while even x^2 has zero covariance with y.
            expected = (
                {"reading-4": -7.2, "reading-5": 7.2}
                if power == 1
                else {"reading-4": 0, "reading-5": 0}
            )
            assert values == pytest.approx(expected, abs=1e-10)
            directory = home / "runs" / result["run_id"]
            manifest = json.loads(
                (directory / "manifest.json").read_text(encoding="utf-8")
            )
            assert manifest["feature_id"] == built["feature_id"]
            fitted = json.loads((directory / "fitted.json").read_text(encoding="utf-8"))
            (state,) = fitted["models"]["ridge"].values()
            coefficient = 2.4 * statistics.pstdev((-2, -1, 1, 2)) if power == 1 else 0
            assert state["coefficients"] == pytest.approx([coefficient], abs=1e-10)
            revisited = build_features(decisions, snapshot, ["shared"], **kwargs)
            assert revisited["cache_hit"] is True
            assert revisited["rows"] == built["rows"]
        assert len(feature_ids) == len(run_ids) == 2
