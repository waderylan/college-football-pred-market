import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

from satlab.core.contracts import ContractError, finite, unique_key, utc
from satlab.core.metrics import mae
from satlab.core.replay import as_of
from satlab.core.store import canonical_json, read_snapshot, write_snapshot
from satlab.models.baselines import MeanRegressor


def baseline(path: Path, cutoff: datetime) -> dict:
    try:
        frame = pl.read_csv(path, infer_schema=False, glob=False)
    except OSError as exc:
        raise ContractError("read_failed", "path", 4) from exc
    except pl.exceptions.PolarsError as exc:
        raise ContractError("invalid_csv", "path") from exc
    fields = ["row_id", "decision_at", "label_available_at", "target"]
    if sorted(frame.columns) != sorted(fields):
        raise ContractError("invalid_schema", "header")
    seen = set()
    train, evaluation = {}, {}
    late = 0
    for raw_id, decision, available, value in frame.select(fields).iter_rows():
        key = unique_key(raw_id, seen, "row_id")
        when = utc(decision, key + ".decision_at")
        ready = utc(available, key + ".label_available_at")
        target = finite(value, key + ".target")
        if when >= cutoff:
            evaluation[key] = target
        elif ready < cutoff:
            train[key] = target
        else:
            late += 1
    if not train:
        raise ContractError("empty_training", "cutoff", 3)
    if not evaluation:
        raise ContractError("empty_evaluation", "cutoff", 3)
    train_ids, evaluation_ids = sorted(train), sorted(evaluation)
    model = MeanRegressor.fit([train[k] for k in train_ids])
    predictions = model.predict(evaluation_ids)
    return {
        "train_ids": train_ids,
        "evaluation_ids": evaluation_ids,
        "predictions": predictions,
        "mae": mae([evaluation[k] for k in evaluation_ids], list(predictions.values())),
        "mean": model.mean,
        "exclusions": {"late_label": late} if late else {},
    }


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ContractError("invalid_arguments", "arguments")


def import_snapshot(home: Path, path: Path) -> dict:
    try:
        with path.open(encoding="utf-8-sig") as stream:
            facts = []
            for number, line in enumerate(stream, 1):
                try:
                    facts.append(json.loads(line))
                except ValueError as exc:
                    raise ContractError("invalid_json", f"line.{number}") from exc
    except UnicodeError as exc:
        raise ContractError("invalid_encoding", "path") from exc
    except OSError as exc:
        raise ContractError("read_failed", "path", 4) from exc
    snapshot = write_snapshot(home, facts)
    return {"snapshot_id": snapshot.snapshot_id, **snapshot.manifest}


def replay_snapshot(home: Path, args: argparse.Namespace) -> dict:
    when = utc(args.at, "at")
    if (args.source is None) != (args.key is None):
        raise ContractError("invalid_arguments", "source/key")
    snapshot = read_snapshot(home, args.id)
    keys = (
        sorted({(fact["source"], fact["key"]) for fact in snapshot.facts})
        if args.source is None
        else [(args.source, args.key)]
    )
    requests = [
        {"row_id": str(index), "source": source, "key": key, "decision_at": when}
        for index, (source, key) in enumerate(keys)
    ]
    return {"snapshot_id": snapshot.snapshot_id, "rows": as_of(snapshot, requests)}


def main() -> int:
    parser = Parser(prog="satlab")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("baseline")
    run.add_argument("path", type=Path)
    run.add_argument("--cutoff", required=True)
    snapshot = commands.add_parser("snapshot")
    actions = snapshot.add_subparsers(dest="action", required=True)
    ingest = actions.add_parser("import")
    ingest.add_argument("path", type=Path)
    replay = actions.add_parser("replay")
    replay.add_argument("--id", required=True)
    replay.add_argument("--at", required=True)
    replay.add_argument("--source")
    replay.add_argument("--key")
    features = commands.add_parser("features")
    features.add_argument("--id", required=True)
    features.add_argument("--task", required=True)
    features.add_argument("--groups", required=True)
    features.add_argument("--minutes", type=int, default=90)
    split = commands.add_parser("split")
    split.add_argument("--id", required=True)
    split.add_argument("--windows", type=Path, required=True)
    experiment = commands.add_parser("run")
    experiment.add_argument("config", type=Path)
    experiment.add_argument("--snapshot", required=True)
    study = commands.add_parser("study")
    study.add_argument("config", type=Path)
    study.add_argument("--snapshot", required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("run_a")
    compare.add_argument("run_b")
    register = commands.add_parser("register")
    register.add_argument("run_id")
    register.add_argument("--model", required=True)
    register.add_argument("--fold", required=True)
    register.add_argument("--alias", required=True)
    register.add_argument("--bundle", type=Path)
    register.add_argument("--neural-result", type=Path)
    rollback = commands.add_parser("rollback")
    rollback.add_argument("--alias", required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("--alias", required=True)
    predict.add_argument("--snapshot", required=True)
    predict.add_argument("--at", required=True)
    score = commands.add_parser("score")
    score.add_argument("--as-of", required=True)
    score.add_argument("--snapshot")
    monitor = commands.add_parser("monitor")
    monitor.add_argument("--alias", required=True)
    monitor.add_argument("--challenger")
    simulate = commands.add_parser("simulate")
    simulate.add_argument("--id", required=True)
    simulate.add_argument("--draws", type=int, default=1_000)
    simulate.add_argument("--seed", type=int, default=42)
    simulate.add_argument("--windows", type=Path)
    bundle = commands.add_parser("bundle")
    bundle_actions = bundle.add_subparsers(dest="bundle_action", required=True)
    bundle_export = bundle_actions.add_parser("export")
    bundle_export.add_argument("run_id")
    bundle_export.add_argument("--out", required=True, type=Path)
    bundle_verify = bundle_actions.add_parser("verify")
    bundle_verify.add_argument("path", type=Path)
    demo = commands.add_parser("demo")
    demo_actions = demo.add_subparsers(dest="demo", required=True)
    demand = demo_actions.add_parser("demand")
    demand.add_argument("--seed", type=int, default=42)
    full_demo = demo_actions.add_parser("all")
    full_demo.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for demand inputs and regulation draws; model fits use the committed configuration seeds",
    )
    recording = commands.add_parser("record")
    recording_actions = recording.add_subparsers(dest="record_action", required=True)
    record_start = recording_actions.add_parser("start")
    record_start.add_argument("--config", type=Path, required=True)
    record_start.add_argument("--date", required=True)
    record_start.add_argument("--id")
    for name in ("status", "stop"):
        recording_actions.add_parser(name).add_argument("--id", required=True)
    record_demo = recording_actions.add_parser("demo")
    record_demo.add_argument(
        "--scenario",
        choices=["saturday", "replay", "paper", "portfolio", "experiment"],
        default="saturday",
    )
    record_demo.add_argument("--id", default="demo01")
    record_seal = recording_actions.add_parser("seal")
    record_seal.add_argument("--id", required=True)
    record_seal.add_argument("--through-seq", type=int)
    record_import = recording_actions.add_parser("import")
    record_import.add_argument("--bucket", required=True)
    record_import.add_argument("--id", required=True)
    recording_replay = commands.add_parser("replay")
    replay_actions = recording_replay.add_subparsers(
        dest="replay_action", required=True
    )
    recording_verify = replay_actions.add_parser("verify")
    recording_verify.add_argument("--recording", required=True)
    recording_verify.add_argument("--snapshot", required=True)
    paper = commands.add_parser("paper")
    paper_actions = paper.add_subparsers(dest="paper_action", required=True)
    paper_run = paper_actions.add_parser("run")
    paper_run.add_argument("--recording", required=True)
    paper_run.add_argument("--snapshot", required=True)
    paper_run.add_argument("--config", type=Path, required=True)
    paper_account = paper_actions.add_parser("account")
    paper_account.add_argument("--id", required=True)
    paper_account.add_argument("--through-seq", type=int)
    paper_account.add_argument("--game")
    paper_account.add_argument("--export", type=Path)
    paper_experiment = paper_actions.add_parser("experiment")
    paper_experiment.add_argument("--config", type=Path, required=True)
    paper_verify = paper_actions.add_parser("verify")
    paper_verify.add_argument("--run", required=True)
    live = commands.add_parser("live")
    live_actions = live.add_subparsers(dest="live_action", required=True)
    inspect = live_actions.add_parser("inspect")
    inspect.add_argument("--recording", required=True)
    inspect.add_argument("--game", required=True)
    inspect.add_argument("--at-seq", type=int, required=True)
    inspect.add_argument("--demo", action="store_true")
    inspect.add_argument("--output", default=Path(".local/batch1"), type=Path)
    football = commands.add_parser("cfb")
    football_actions = football.add_subparsers(dest="action", required=True)
    football_import = football_actions.add_parser("import")
    football_import.add_argument("--plays", type=Path, required=True)
    football_import.add_argument("--schedule", type=Path, required=True)
    football_import.add_argument("--outcomes", type=Path, required=True)
    football_import.add_argument("--aliases", type=Path, required=True)
    football_import.add_argument("--reconstructed", action="store_true")
    football_import.add_argument(
        "--delay-minutes",
        type=int,
        help="Assumed delay from scheduled kickoff to reconstructed outcome availability",
    )
    football_decisions = football_actions.add_parser("decisions")
    football_decisions.add_argument("--id", required=True)
    football_decisions.add_argument("--minutes", type=int, required=True)
    try:
        args = parser.parse_args()
        home = Path(os.environ.get("SATLAB_HOME", ".local"))
        if args.command == "baseline":
            result = baseline(args.path, utc(args.cutoff, "cutoff"))
        elif args.command == "record":
            from datetime import date

            from satlab.core.journal import Journal
            from satlab.core.recording import Recorder, Settings, recording_id
            from satlab.domains.cfb.recording_demo import demo as capture_demo

            if args.record_action == "start":
                try:
                    slate = date.fromisoformat(args.date)
                except ValueError as exc:
                    raise ContractError("invalid_recording_date", "date") from exc
                settings = Settings.load(args.config)
                result = Recorder(home, args.id or slate.isoformat(), settings).run(
                    slate
                )
            elif args.record_action == "demo":
                result = capture_demo(home, args.id, scenario=args.scenario)
            elif args.record_action == "import":
                from satlab.core.cloud_capture import import_capture
                from satlab.core.cloud_storage import GoogleStorage

                result = import_capture(home, args.id, GoogleStorage(args.bucket))
            elif args.record_action == "seal":
                from satlab.core.sealing import seal

                result = seal(home, args.id, args.through_seq)
            else:
                journal = Journal(home, recording_id(args.id))
                result = (
                    journal.request_stop()
                    if args.record_action == "stop"
                    else journal.status()
                )
        elif args.command == "paper":
            if args.paper_action == "account":
                from satlab.markets.ledger import Ledger

                result = Ledger(home, args.id).report(args.through_seq, game=args.game)
                if args.export:
                    with args.export.open("x", encoding="utf-8") as target:
                        target.write(canonical_json(result) + "\n")
            elif args.paper_action == "experiment":
                from satlab.domains.cfb.paper_experiment import experiment
                from satlab.domains.cfb.paper_replay import read_config

                result = experiment(home, read_config(args.config))
            elif args.paper_action == "verify":
                from satlab.domains.cfb.paper_experiment import verify

                result = verify(home, args.run)
            else:
                from satlab.domains.cfb.paper_replay import read_config, run

                result = run(
                    home, args.recording, args.snapshot, read_config(args.config)
                )
        elif args.command == "replay":
            from satlab.core.sealing import verify

            result = verify(home, args.recording, args.snapshot)
        elif args.command == "live":
            from satlab.domains.cfb.live_dashboard import LiveDashboard
            from satlab.domains.cfb.research import verified_tables

            tables = None if args.demo else verified_tables(home)
            result = LiveDashboard(home, args.output, tables, demo=args.demo).detail(
                args.recording,
                args.game,
                cursor=args.at_seq,
            )
        elif args.command == "features":
            from satlab.catalog import materialize_task_features

            result = materialize_task_features(
                home, args.id, args.task, args.groups.split(","), args.minutes
            )
        elif args.command == "split":
            from satlab.catalog import materialize_cfb_folds

            result = materialize_cfb_folds(home, args.id, args.windows)
        elif args.command == "run":
            from satlab.catalog import run_config

            result = run_config(home, args.config, args.snapshot)
        elif args.command == "study":
            from satlab.catalog import study_config

            result = study_config(home, args.config, args.snapshot)
        elif args.command == "compare":
            from satlab.core.tracking import compare_runs

            result = compare_runs(home, args.run_a, args.run_b)
        elif args.command == "register":
            if args.bundle is not None or args.neural_result is not None:
                if (
                    args.model != "mlp"
                    or args.bundle is None
                    or args.neural_result is None
                ):
                    raise ContractError(
                        "invalid_arguments", "bundle/neural-result/model"
                    )
                from satlab.core.registry import register_neural

                result = register_neural(
                    home,
                    args.bundle,
                    args.neural_result,
                    args.fold,
                    args.alias,
                    run_id=args.run_id,
                )
            else:
                from satlab.core.registry import register_model

                result = register_model(
                    home, args.run_id, args.model, args.fold, args.alias
                )
        elif args.command == "rollback":
            from satlab.core.registry import rollback_alias

            result = rollback_alias(home, args.alias)
        elif args.command == "predict":
            from satlab.catalog import predict_shadow

            result = predict_shadow(home, args.alias, args.snapshot, args.at)
        elif args.command == "score":
            from satlab.catalog import score_shadow

            result = score_shadow(home, args.as_of, args.snapshot)
        elif args.command == "monitor":
            from satlab.catalog import monitor_shadow

            result = monitor_shadow(home, args.alias, args.challenger)
        elif args.command == "simulate":
            from satlab.catalog import simulate_cfb

            result = simulate_cfb(home, args.id, args.draws, args.seed, args.windows)
        elif args.command == "bundle":
            from satlab.core.bundle import export_bundle, score_bundle

            if args.bundle_action == "export":
                result = export_bundle(home, args.run_id, args.out)
            else:
                from satlab.models.estimators import fit_model

                result = score_bundle(args.path, estimator_factory=fit_model)
        elif args.command == "demo":
            if args.demo == "demand":
                from satlab.catalog import demo_demand

                result = demo_demand(home, args.seed)
            else:
                from satlab.demo import demo_all

                result = demo_all(home, args.seed)
        elif args.command == "cfb":
            if args.action == "import":
                from satlab.domains.cfb.source import import_cfb

                result = import_cfb(
                    home,
                    plays=args.plays,
                    schedule=args.schedule,
                    outcomes=args.outcomes,
                    aliases=args.aliases,
                    reconstructed=args.reconstructed,
                    delay_minutes=args.delay_minutes,
                )
            else:
                from satlab.domains.cfb.decisions import cfb_decisions

                result = cfb_decisions(home, args.id, args.minutes)
        elif args.action == "import":
            result = import_snapshot(home, args.path)
        else:
            result = replay_snapshot(home, args)
    except ContractError as exc:
        print(json.dumps({"error": exc.code, "key": exc.key}))
        print(exc.code, exc.key, file=sys.stderr)
        return exc.status
    print(canonical_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
