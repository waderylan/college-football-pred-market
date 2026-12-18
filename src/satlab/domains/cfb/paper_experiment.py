"""Reproducible paper policy comparisons across sealed observation cohorts."""

import json
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from satlab.core.journal import Journal
from satlab.core.metrics import evaluate
from satlab.core.sealing import load
from satlab.core.store import canonical_json, timestamp
from satlab.core.tracking import Tracker
from satlab.domains.cfb.paper_accounting import PaperAccounting
from satlab.domains.cfb.paper_replay import (
    config_spec,
    digest,
    market_support,
    plain,
    replay,
)
from satlab.markets.execution import Config, Executor
from satlab.markets.ledger import Ledger


def _scan_games(home, ref, manifest):
    names = manifest["partitions"]["events"]
    folder = Journal(home, ref["recording"]).directory / "snapshots" / ref["snapshot"]
    with duckdb.connect(config={"threads": 2}) as query:
        selected = query.execute(
            """SELECT record FROM read_parquet(?) WHERE
               json_extract_string(record, '$.kind') IN ('game','game_state')
               AND TRY_CAST(json_extract_string(record, '$.seq') AS BIGINT) <= ?
               ORDER BY ordinal""",
            ([str(folder / name) for name in names], manifest["last_seq"]),
        ).fetchall()
    return [json.loads(row[0]) for row in selected]


def preview(home, spec):
    if not isinstance(spec, dict) or set(spec) != {
        "snapshots",
        "models",
        "policies",
        "split",
        "seed",
        "metrics",
    }:
        raise ValueError("Invalid experiment definition")
    metric_names = spec["metrics"]
    if (
        not isinstance(metric_names, list)
        or not metric_names
        or set(metric_names) - {"brier", "log_loss"}
    ):
        raise ValueError("Choose Brier score or log loss")
    if type(spec["seed"]) is not int or not 0 <= spec["seed"] <= 2**32 - 1:
        raise ValueError("Invalid seed")
    snapshots = spec["snapshots"]
    if not isinstance(snapshots, list) or not 1 <= len(snapshots) <= 16:
        raise ValueError("Choose one to sixteen sealed snapshots")
    refs, manifests = {}, {}
    for ref in snapshots:
        if not isinstance(ref, dict) or set(ref) != {"recording", "snapshot"}:
            raise ValueError("Invalid snapshot reference")
        manifest, data = load(home, **ref)
        if len(manifest["provenance"]) != 1:
            raise ValueError("A snapshot must have one provenance cohort")
        key = ref["recording"]
        if key in refs and refs[key] != ref:
            raise ValueError("Choose one prefix per recording")
        refs[key], manifests[key] = (
            ref,
            (manifest, data, _scan_games(home, ref, manifest)),
        )
    split = spec["split"]
    if not isinstance(split, dict) or set(split) != {
        "development_games",
        "test_start",
        "test_end",
    }:
        raise ValueError("Pin a chronological split")
    start = timestamp(split["test_start"], "test_start")
    end = timestamp(split["test_end"], "test_end")
    dev = split["development_games"]
    if (
        start >= end
        or not isinstance(dev, list)
        or any(not isinstance(game, str) for game in dev)
    ):
        raise ValueError("Invalid chronological split")
    models, policies = spec["models"], spec["policies"]
    if (
        not isinstance(models, list)
        or not isinstance(policies, list)
        or not models
        or not policies
    ):
        raise ValueError("Select models and policies")
    if (
        len(models) > 8
        or len(policies) > 16
        or any(not isinstance(policy, dict) for policy in policies)
    ):
        raise ValueError(
            "Choose at most eight models and sixteen valid policy settings"
        )
    if any(not isinstance(model, str) or not model for model in models):
        raise ValueError("Invalid model digest")
    models = sorted(set(models))
    available = {
        forecast.get("model_digest")
        for _, data, _ in manifests.values()
        for forecast in data["forecasts"]
    }
    if set(models) - available:
        raise ValueError("A selected model is absent from the sealed inputs")
    variants = {}
    for policy in policies:
        groups = (
            list(combinations(models, 2))
            if policy.get("strategy") == "agreement"
            else [(m,) for m in models]
        )
        if not groups:
            raise ValueError("Agreement requires two distinct models")
        for group in groups:
            config = config_spec(
                {
                    "models": list(group),
                    "fee_basis": "hypothetical",
                    "execution": policy,
                }
            )
            variants[digest(config)] = config
    if len(variants) * len(refs) > 64:
        raise ValueError("A comparison may contain at most 64 runs")
    plan = {
        "snapshots": [refs[key] for key in sorted(refs)],
        "configs": [variants[key] for key in sorted(variants)],
        "support_models": models,
        "split": {
            "development_games": sorted(set(dev)),
            "test_start": start,
            "test_end": end,
        },
        "seed": spec["seed"],
        "metrics": sorted(set(metric_names)),
        "version": 1,
    }
    return plan, manifests


def _observations(data, schedule, plan):
    start, end = plan["split"]["test_start"], plan["split"]["test_end"]
    dev = set(plan["split"]["development_games"])
    games = {}
    for event in schedule:
        if (
            event["kind"] in ("game", "game_state")
            and not event["tombstone"]
            and event["payload"].get("kickoff")
        ):
            games.setdefault(
                event["game_id"], timestamp(event["payload"]["kickoff"], "kickoff")
            )
    test = {key for key, kickoff in games.items() if start <= kickoff < end}
    if test & dev or any(games[key] >= start for key in dev & games.keys()):
        raise ValueError("A development game overlaps the future evaluation window")
    labels = {}
    observed_labels = {}
    for event in schedule:
        if event["kind"] not in ("game", "game_state") or event["tombstone"]:
            continue
        row = event["payload"]
        if (
            row.get("lifecycle") != "final"
            or row.get("home_score") is None
            or row.get("away_score") is None
        ):
            continue
        if row["home_score"] != row["away_score"]:
            labels[event["game_id"]] = int(row["home_score"] > row["away_score"])
            observed_labels[event["game_id"]] = timestamp(
                event["known_at"], "final availability"
            )
    if any(
        key not in observed_labels or observed_labels[key] >= start
        for key in dev & games.keys()
    ):
        raise ValueError(
            "Development outcomes must be available before the test window"
        )
    predictions = {}
    for row in data["forecasts"]:
        if row["game_id"] not in test:
            continue
        key = (row["game_id"], row["horizon"], row.get("snap_id"), row.get("state_seq"))
        model = row.get("model_digest")
        group = predictions.setdefault(key, {})
        if model not in group or row["produced_at"] < group[model]["produced_at"]:
            group[model] = row
    models = set(plan["support_models"])
    rows, selected = [], {}
    coverage = Counter()
    times = {event["seq"]: event["known_at"] for event in data["events"]}
    for key, group in predictions.items():
        if models <= group.keys() and all(
            group[model].get("probability") is not None for model in models
        ):
            ready = max(
                max(group[model]["produced_at"], times[group[model]["decision_seq"]])
                for model in models
            )
            rows.append(
                {
                    "row_id": digest(key),
                    "group_id": key[0],
                    "horizon": key[1],
                    "at": ready,
                    "state_seq": key[3],
                    "snap_id": key[2],
                    "target": labels.get(key[0]),
                    "probabilities": {
                        model: float(group[model]["probability"])
                        for model in sorted(models)
                    },
                }
            )
            selected.update({(key, model): ready for model in models})
        else:
            coverage["incomplete_model_support"] += 1
    market_support(data["events"], rows)
    return (
        rows,
        [
            group[model] | {"decision_ready_at": selected[(key, model)]}
            for key, group in predictions.items()
            for model in sorted(group)
            if (key, model) in selected
        ],
        sorted(test),
        dict(coverage),
    )


def _scores(rows, model, metrics):
    result = {}
    for horizon in sorted({row["horizon"] for row in rows}):
        part = [row for row in rows if row["horizon"] == horizon]
        baseline = [{"row_id": row["row_id"], "prediction": 0.5} for row in part]
        prediction = [
            {"row_id": row["row_id"], "prediction": row["probabilities"][model]}
            for row in part
        ]
        blocks = {}
        for row in part:
            week = timestamp(row["at"], "forecast week").isocalendar()
            blocks.setdefault(row["group_id"], f"{week.year}-{week.week}")
        market = [
            {"row_id": row["row_id"], "prediction": row["market_probability"]}
            if row["market_probability"] is not None
            else {
                "row_id": row["row_id"],
                "status": "abstain",
                "reason": "missing_same_time_book",
            }
            for row in part
        ]
        result[horizon] = {
            metric: evaluate(
                part, baseline, challenger=prediction, metric=metric, blocks=blocks
            )
            for metric in metrics
        }
        result[horizon]["market_comparison"] = {
            metric: evaluate(
                part, market, challenger=prediction, metric=metric, blocks=blocks
            )
            for metric in metrics
        }
        bins = []
        for index in range(10):
            group = [
                row
                for row in part
                if row["target"] is not None
                and min(9, int(row["probabilities"][model] * 10)) == index
            ]
            if group:
                bins.append(
                    {
                        "bin": index,
                        "n": len(group),
                        "predicted": sum(row["probabilities"][model] for row in group)
                        / len(group),
                        "observed": sum(row["target"] for row in group) / len(group),
                    }
                )
        result[horizon]["calibration"] = bins
    return result


def _artifact(home, key):
    if (
        not isinstance(key, str)
        or len(key) != 64
        or any(char not in "0123456789abcdef" for char in key)
    ):
        raise ValueError("Invalid experiment ID")
    return Path(home) / "paper-experiments" / (key + ".json")


def _read_artifact(path):
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError("Invalid saved experiment path")
    return json.loads(path.read_bytes())


def _saved_comparison(path, body):
    if (
        not isinstance(body, dict)
        or body.get("id") != path.stem
        or body.get("simulated") is not True
        or body.get("status") not in {"complete", "cancelled", "failed"}
        or not isinstance(body.get("runs"), list)
        or not isinstance(body.get("plan"), dict)
        or digest(body["plan"]) != path.stem
    ):
        raise ValueError("Invalid saved comparison")
    return body


def comparison_history(home):
    """Discover saved comparison manifests, including partial and canceled runs."""
    folder = Path(home) / "paper-experiments"
    if folder.is_symlink():
        raise ValueError("Invalid saved experiment path")
    rows = []
    unavailable = 0
    for path in folder.glob("*.json"):
        try:
            body = _read_artifact(path)
            # Each completed variant has its own checksummed artifact.
            if isinstance(body, dict) and set(body) == {"result", "digest"}:
                continue
            body = _saved_comparison(path, body)
            plan = body["plan"]
            rows.append(
                {
                    "id": body["id"],
                    "status": body["status"],
                    "saved_at": datetime.fromtimestamp(path.stat().st_mtime, UTC),
                    "recordings": [ref["recording"] for ref in plan["snapshots"]],
                    "test_start": plan["split"]["test_start"],
                    "test_end": plan["split"]["test_end"],
                    "runs": len(body["runs"]),
                    "completed": sum(
                        row["status"] == "complete" for row in body["runs"]
                    ),
                }
            )
        except (KeyError, TypeError, ValueError, OSError):
            unavailable += 1
    rows.sort(key=lambda row: (row["saved_at"], row["id"]), reverse=True)
    return {"comparisons": rows, "unavailable": unavailable}


def saved_comparison(home, key):
    path = _artifact(home, key)
    body = _saved_comparison(path, _read_artifact(path))
    for row in body["runs"]:
        if row["status"] != "complete":
            continue
        result = row["result"]
        stored = _read_artifact(_artifact(home, result["id"]))
        if stored.get("digest") != digest(result) or stored.get("result") != result:
            raise ValueError("Saved result checksum mismatch")
    return body


def _write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as stage:
        staged = Path(stage) / "result.json"
        staged.write_text(canonical_json(body), encoding="utf-8")
        staged.replace(path)


def _semantic(report, result, scores, coverage):
    ledger = [
        {key: value for key, value in row.items() if key != "seq"}
        for row in report["entries"]
    ]
    return {
        "scores": digest(scores),
        "decisions": digest(result["decisions"]),
        "ledger": digest(ledger),
        "coverage": digest(coverage),
    }


def _run_variant(
    home, key, ref, manifest, data, sample, config, plan, cancel, *, paced=False
):
    rows, forecasts, games, excluded = sample
    accounting = PaperAccounting(Ledger(home, key))
    simulator = Executor(Config(**config["execution"]), accounting)
    result = replay(
        data | {"forecasts": forecasts}, config, simulator, cancel=cancel, paced=paced
    )
    if cancel and cancel.is_set():
        raise InterruptedError("Experiment cancelled")
    report = accounting.report()
    scores = _scores(rows, config["models"][0], plan["metrics"])
    seen = Counter(row["reason"] for row in result["decisions"])
    count = sum(row["fill_size"] > 0 for row in result["decisions"])
    orders = sum("reserved" in row for row in result["decisions"])
    exposure = Counter()
    for position in report["positions"].values():
        exposure[position["game_id"]] += position["quantity"]
    quoted = {row["group_id"] for row in rows if row["market_quote_id"] is not None}
    coverage = {
        "games": games,
        "decisions": len(rows),
        "unscored_outcomes": sum(row["target"] is None for row in rows),
        "excluded": excluded,
        "quoted_games": sorted(quoted),
        "unquoted_games": sorted(set(games) - quoted),
        "market_reference_decisions": sum(
            row["market_probability"] is not None for row in rows
        ),
    }
    realized = Decimal(0)
    history = []
    for entry in report["entries"]:
        if entry["kind"] == "settle":
            realized -= Decimal(entry["postings"]["realized"])
            history.append({"at": entry["at"], "pnl": str(realized)})
    return plain(
        {
            "id": key,
            "account": report["account"],
            "source": ref,
            "config": config,
            "provenance": manifest["provenance"][0],
            "simulated": True,
            "coverage": coverage,
            "forecast_scores": scores,
            "realized_pnl": report["realized_pnl"],
            "pnl_history": history,
            "fees": sum(
                (Decimal(row["fee"]) for row in result["decisions"]), Decimal(0)
            ),
            "open_cost": report["open_cost"],
            "filled_orders": count,
            "orders": orders,
            "fill_rate": count / orders if orders else None,
            "exposure_units": dict(exposure),
            "drawdown_reason": "Valuation coverage unavailable",
            "reasons": dict(seen),
            "timeline": result["decisions"],
            "hashes": _semantic(report, result, scores, coverage),
        }
    )


def _variant_plan(plan, manifests):
    variants = []
    for ref in plan["snapshots"]:
        manifest, data, schedule = manifests[ref["recording"]]
        sample = _observations(data, schedule, plan)
        for config in plan["configs"]:
            key = digest(
                [
                    ref,
                    config,
                    plan["split"],
                    plan["seed"],
                    plan["metrics"],
                    plan["support_models"],
                    plan["version"],
                ]
            )
            variants.append((key, ref, manifest, data, sample, config))
    return variants


def inspect(home, spec):
    plan, manifests = preview(home, spec)
    variants = _variant_plan(plan, manifests)
    return {
        "id": digest(plan),
        "run_count": len(variants),
        "coverage": [
            {
                "recording": ref["recording"],
                "cohort": manifests[ref["recording"]][0]["provenance"][0],
                "games": len(
                    next(variant[4][2] for variant in variants if variant[1] == ref)
                ),
                "aligned_decisions": len(
                    next(variant[4][0] for variant in variants if variant[1] == ref)
                ),
            }
            for ref in plan["snapshots"]
        ],
    }


def experiment(home, spec, *, cancel=None, verify_storage=None, paced=False, workers=2):
    plan, manifests = preview(home, spec)
    variants = _variant_plan(plan, manifests)
    key = digest(plan)
    store = verify_storage or home
    tracker = Tracker(store)
    outcomes = []

    def execute_locked(variant, path):
        run_id = variant[0]
        if path.is_file():
            stored = json.loads(path.read_bytes())
            if (
                stored.get("digest") != digest(stored.get("result"))
                or stored["result"].get("id") != run_id
            ):
                raise ValueError("Stored paper variant checksum mismatch")
            return {"status": "complete", "result": stored["result"]}
        if cancel and cancel.is_set():
            return {"status": "cancelled", "id": run_id}
        try:
            with tracker.attempt(
                key, context={"kind": "paper_variant", "variant": run_id}
            ) as attempt:
                # An interrupted attempt can have audit postings. Resume uses its own account.
                account_id = f"{run_id[:32]}-{attempt.attempt_id}"
                args = (store, account_id, *variant[1:])
                result = _run_variant(*args, plan, cancel, paced=paced)
                result["id"] = run_id
                _write(path, {"result": result, "digest": digest(result)})
                attempt.succeed(run_id, {"hashes": result["hashes"]})
                return {"status": "complete", "result": result}
        except InterruptedError:
            return {"status": "cancelled", "id": run_id}
        except (KeyError, OSError, ValueError) as error:
            return {"status": "failed", "id": run_id, "reason": str(error)}

    def execute(variant):
        path = _artifact(store, variant[0])
        path.parent.mkdir(parents=True, exist_ok=True)
        # An independent SQLite lock releases on process exit, including during a crash.
        with (
            closing(
                sqlite3.connect(path.with_suffix(".lock.sqlite"), timeout=15)
            ) as lock,
            lock,
        ):
            try:
                lock.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as error:
                return {"status": "failed", "id": variant[0], "reason": str(error)}
            return execute_locked(variant, path)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes.extend(pool.map(execute, variants))
    status = (
        "complete"
        if all(row["status"] == "complete" for row in outcomes)
        else (
            "cancelled"
            if any(row["status"] == "cancelled" for row in outcomes)
            else "failed"
        )
    )
    payload = {
        "id": key,
        "simulated": True,
        "status": status,
        "runs": outcomes,
        "spec": spec,
        "plan": plan,
    }
    _write(_artifact(store, key), payload)
    return payload


def verify(home, key):
    original = json.loads(_artifact(home, key).read_bytes())
    if original["status"] != "complete" or digest(original["plan"]) != key:
        raise ValueError("Select a complete experiment")
    with TemporaryDirectory(prefix="satlab-paper-verify-") as directory:
        rerun = experiment(home, original["spec"], verify_storage=Path(directory))
    before = [row["result"]["hashes"] for row in original["runs"]]
    after = [
        row["result"]["hashes"] for row in rerun["runs"] if row["status"] == "complete"
    ]
    if before != after or rerun["id"] != key:
        raise ValueError("Experiment reproduction mismatch")
    return {"id": key, "verified": True, "run_count": len(before), "hashes": before}
