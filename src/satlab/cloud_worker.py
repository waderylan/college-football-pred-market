"""Cloud Run job entry point, separate from the local dashboard and model zoo."""

import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from satlab.core.cloud_capture import (
    Capture,
    add_to_season,
    dry_run,
    import_capture,
    require_reserved_plan,
    reserve_plan,
    run_season,
    season_key,
    stop_capture,
)
from satlab.core.cloud_storage import Changed, GoogleStorage
from satlab.core.recording import Recorder, Settings
from satlab.core.store import canonical_json

BASE_SETTINGS = "provider-settings.yaml"
# Keep recording settlement updates briefly after the final whistle.
LINGER_MINUTES = 20


def _settings(raw):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "record.yaml"
        path.write_bytes(raw)
        settings = Settings.load(path)
    if settings.disk_bytes > 512 * 1024 * 1024 or settings.retain_espn:
        raise ValueError("Pilot requires normalized data and a 512 MiB response budget")
    return settings


def game_settings(bucket, plan):
    """Saved settings for this capture, or base settings plus discovered markets."""
    prefix = f"captures/{plan['recording']}/"
    saved = bucket.get(prefix + "settings.yaml")
    if saved is not None or "game_id" not in plan:
        if saved is None:
            raise ValueError("Authorized provider settings are missing")
        return _settings(saved[0])
    base = bucket.get(BASE_SETTINGS)
    if base is None:
        raise ValueError("Authorized provider settings are missing")
    from satlab.core.recording import http_get
    from satlab.domains.cfb.market_discovery import discover

    config = _settings(base[0])
    wide = Settings(response_bytes=16_777_216, timeout_seconds=30)
    found, skipped = discover(plan["game_id"], lambda url: http_get(url, wide))
    fields = json.loads(canonical_json(config.__dict__))
    fields |= {
        "game_ids": [plan["game_id"]],
        "stop_after_final_minutes": LINGER_MINUTES,
    } | (found or {})
    raw = canonical_json(fields).encode()
    try:
        bucket.put(prefix + "settings.yaml", raw, 0)
        bucket.put(prefix + "markets.json", canonical_json(skipped).encode(), 0)
    except Changed:
        raw = bucket.get(prefix + "settings.yaml")[0]
    return _settings(raw)


def _record(bucket, mode, plan, journal, on_cycle):
    if mode == "synthetic":
        from satlab.domains.cfb.recording_demo import demo

        demo(journal.home, journal.id, scenario="replay")
        return
    start = dry_run(plan)["start"]
    Recorder(
        journal.home,
        journal.id,
        game_settings(bucket, plan),
        kalshi_trade_min_ts=int(start.timestamp()),
    ).run(date.fromisoformat(plan["slate"]), on_cycle=on_cycle)


def worker():
    bucket = GoogleStorage(os.environ["SATLAB_CLOUD_BUCKET"], cloud=True)
    mode = os.environ["SATLAB_CLOUD_MODE"]
    if mode not in {"synthetic", "provider"}:
        raise ValueError("Choose an explicit cloud recording mode")
    execution = os.environ["CLOUD_RUN_EXECUTION"]
    attempt = int(os.environ.get("CLOUD_RUN_TASK_ATTEMPT", "0"))
    if os.environ.get("SATLAB_CLOUD_SEASON") == "1":
        # Tasks of one execution are separate workers.
        execution += "-" + os.environ.get("CLOUD_RUN_TASK_INDEX", "0")
        return run_season(
            bucket,
            execution,
            attempt,
            lambda plan, journal, on_cycle, _checkpoint: _record(
                bucket, mode, plan, journal, on_cycle
            ),
        )
    plan = json.loads(os.environ["SATLAB_CLOUD_PLAN"])
    require_reserved_plan(bucket, plan)
    capture = Capture(bucket, plan, execution, attempt)
    return capture.run(
        lambda journal, on_cycle, _checkpoint: _record(
            bucket, mode, plan, journal, on_cycle
        )
    )


def season_plans(games, *, before, after):
    """One bounded capture per game, from 15 minutes before kickoff."""
    plans = []
    for game_id, kickoff, slate in games:
        start = kickoff - timedelta(minutes=15)
        end = kickoff + timedelta(hours=4, minutes=15)
        if not after <= start or end + timedelta(minutes=5) > before:
            continue
        plans.append(
            {
                "recording": f"{slate.isoformat()}-{game_id}",
                "game_id": game_id,
                "slate": slate.isoformat(),
                "start": start.isoformat(),
                "end": end.isoformat(),
                "expires_at": (end + timedelta(minutes=5)).isoformat(),
                "max_retries": 1,
                "allowance_usd": "1",
            }
        )
    return plans


def schedule(first, last, get):
    """FBS postseason games from ESPN scoreboards, one request per day."""
    from zoneinfo import ZoneInfo

    from satlab.core.store import timestamp
    from satlab.domains.cfb.espn import BASE_URL

    zone = ZoneInfo("America/Denver")
    found = {}
    day = first
    while day <= last:
        url = f"{BASE_URL}/scoreboard?dates={day:%Y%m%d}&groups=80&limit=200"
        for event in json.loads(get(url)).get("events", []):
            if event.get("season", {}).get("type") != 3:
                continue
            kickoff = timestamp(event["date"], "kickoff")
            found[str(event["id"])] = (kickoff, kickoff.astimezone(zone).date())
        day += timedelta(days=1)
    return [(gid, kickoff, slate) for gid, (kickoff, slate) in sorted(found.items())]


def stop_season(bucket):
    stopped = []
    state = bucket.get(season_key())
    for plan in json.loads(state[0])["plans"] if state else []:
        current = bucket.get(f"captures/{plan['recording']}/state.json")
        if current and json.loads(current[0]).get("status") == "recording":
            stop_capture(bucket, plan["recording"])
            stopped.append(plan["recording"])
    return stopped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    dry = subs.add_parser("dry-run")
    dry.add_argument("--plan", type=Path, required=True)
    subs.add_parser("worker")
    reserve = subs.add_parser("reserve")
    reserve.add_argument("--bucket", required=True)
    reserve.add_argument("--plan", type=Path, required=True)
    season = subs.add_parser("plan-season")
    season.add_argument("--bucket", required=True)
    season.add_argument("--first", type=date.fromisoformat, required=True)
    season.add_argument("--last", type=date.fromisoformat, required=True)
    season.add_argument("--cutoff", required=True)
    season.add_argument("--skip", action="append", default=[])
    season.add_argument("--settings", type=Path)
    season.add_argument("--dry-run", action="store_true")
    halt = subs.add_parser("stop-season")
    halt.add_argument("--bucket", required=True)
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
    elif args.action == "plan-season":
        from satlab.core.recording import http_get, utc_now
        from satlab.core.store import timestamp

        wide = Settings(response_bytes=16_777_216, timeout_seconds=30)
        games = [
            game
            for game in schedule(args.first, args.last, lambda u: http_get(u, wide))
            if game[0] not in args.skip
        ]
        plans = season_plans(
            games, before=timestamp(args.cutoff, "cutoff"), after=utc_now()
        )
        for plan in plans:
            dry_run(plan)
        if args.dry_run:
            result = {"plans": plans}
        else:
            bucket = GoogleStorage(args.bucket)
            if args.settings:
                raw = args.settings.read_bytes()
                if not _settings(raw).espn_permission.strip():
                    raise ValueError("Base settings need the ESPN permission note")
                current = bucket.get(BASE_SETTINGS)
                bucket.put(BASE_SETTINGS, raw, current[1] if current else 0)
            result = {"plans": add_to_season(bucket, plans)}
            allowance = bucket.get("postseason-allowance.json")
            result["planned_gross_usd"] = json.loads(allowance[0])["planned_gross_usd"]
    elif args.action == "stop-season":
        result = {"stopped": stop_season(GoogleStorage(args.bucket))}
    elif args.action == "import":
        result = import_capture(args.home, args.id, GoogleStorage(args.bucket))
    else:
        stop_capture(GoogleStorage(args.bucket), args.id)
        result = {"recording": args.id, "stop": True}
    print(canonical_json(result))


if __name__ == "__main__":
    main()
