"""Cloud Run job entry point, separate from the local dashboard and model zoo."""

import argparse
import json
import os
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from satlab.core.cloud_capture import (
    Capture,
    dry_run,
    import_capture,
    require_reserved_plan,
    reserve_plan,
    stop_capture,
)
from satlab.core.cloud_storage import GoogleStorage
from satlab.core.recording import Recorder, Settings
from satlab.core.store import canonical_json


def worker():
    plan = json.loads(os.environ["SATLAB_CLOUD_PLAN"])
    bucket = GoogleStorage(os.environ["SATLAB_CLOUD_BUCKET"], cloud=True)
    mode = os.environ["SATLAB_CLOUD_MODE"]
    if mode not in {"synthetic", "provider"}:
        raise ValueError("Choose an explicit cloud recording mode")
    require_reserved_plan(bucket, plan)
    capture = Capture(
        bucket,
        plan,
        os.environ["CLOUD_RUN_EXECUTION"],
        int(os.environ.get("CLOUD_RUN_TASK_ATTEMPT", "0")),
    )

    def record(journal, on_cycle, _checkpoint):
        if mode == "synthetic":
            from satlab.domains.cfb.recording_demo import demo

            demo(journal.home, journal.id, scenario="replay")
        else:
            config = bucket.get(capture.prefix + "/settings.yaml")
            if config is None:
                raise ValueError("Authorized provider settings are missing")
            with TemporaryDirectory() as directory:
                path = Path(directory) / "record.yaml"
                path.write_bytes(config[0])
                settings = Settings.load(path)
            if settings.disk_bytes > 512 * 1024 * 1024 or settings.retain_espn:
                raise ValueError(
                    "Pilot requires normalized data and a 512 MiB response budget"
                )
            Recorder(
                journal.home,
                journal.id,
                settings,
                kalshi_trade_min_ts=int(capture.bounds["start"].timestamp()),
            ).run(date.fromisoformat(plan["slate"]), on_cycle=on_cycle)

    return capture.run(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    dry = subs.add_parser("dry-run")
    dry.add_argument("--plan", type=Path, required=True)
    subs.add_parser("worker")
    reserve = subs.add_parser("reserve")
    reserve.add_argument("--bucket", required=True)
    reserve.add_argument("--plan", type=Path, required=True)
    for name in ("import", "stop"):
        command = subs.add_parser(name)
        command.add_argument("--bucket", required=True)
        command.add_argument("--id", required=True)
        if name == "import":
            command.add_argument("--home", type=Path, default=Path(".local"))
    args = parser.parse_args()
    if args.action == "dry-run":
        result = dry_run(json.loads(args.plan.read_bytes()))
    elif args.action == "worker":
        result = worker()
    elif args.action == "reserve":
        result = reserve_plan(
            GoogleStorage(args.bucket), json.loads(args.plan.read_bytes())
        )
    elif args.action == "import":
        result = import_capture(args.home, args.id, GoogleStorage(args.bucket))
    else:
        stop_capture(GoogleStorage(args.bucket), args.id)
        result = {"recording": args.id, "stop": True}
    print(canonical_json(result))


if __name__ == "__main__":
    main()
