"""Lease, checkpoint, and import bounded Cloud Run recordings."""

import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from satlab.core.cloud_storage import Changed
from satlab.core.journal import Journal
from satlab.core.recording import recording_id, utc_now
from satlab.core.sealing import load, seal
from satlab.core.store import canonical_json, timestamp

CHECKPOINT_LIMIT = 128 * 1024 * 1024
SEGMENT_LIMIT = 128 * 1024 * 1024
CHECKPOINT_INTERVAL = timedelta(minutes=15)
# 1 vCPU and 1 GiB in us-central1, before credits.
USD_PER_SECOND = Decimal("0.000020")
# Per capture: checkpoint and snapshot storage, requests and one download.
CAPTURE_OVERHEAD_USD = Decimal("0.05")
# Once: image registry, logs, scheduler and short dispatcher runs with no due game.
SHARED_OVERHEAD_USD = Decimal("1.50")
PLAN_FIELDS = {
    "recording",
    "slate",
    "start",
    "end",
    "expires_at",
    "max_retries",
    "allowance_usd",
}


def _json(value):
    return canonical_json(value).encode()


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _read(store, name):
    item = store.get(name)
    return (json.loads(item[0]), item[1]) if item else ({}, 0)


def _immutable(store, key, data):
    try:
        store.put(key, data, 0)
    except Changed:
        previous = store.get(key)
        if not previous or previous[0] != data:
            raise ValueError("Immutable capture object conflict") from None


def _entry(plan):
    limits = dry_run(plan)
    entry = {
        "sha256": _sha(_json(plan)),
        "gross_usd": str(
            Decimal(limits["compute_estimate_usd"]) + CAPTURE_OVERHEAD_USD
        ),
        "start": limits["start"].isoformat(),
        "end": (limits["end"] + timedelta(minutes=5)).isoformat(),
    }
    return limits["recording"], entry | (
        {"game_id": plan["game_id"]} if "game_id" in plan else {}
    )


def reserve_plans(store, plans):
    """Reserve gross usage for plans in one write against the project allowance."""
    entries = [_entry(plan) for plan in plans]
    key = "postseason-allowance.json"
    for _ in range(4):
        state, generation = _read(store, key)
        planned = dict(state.get("slates", {}))
        for recording, entry in entries:
            existing = planned.get(recording)
            if existing is not None:
                if existing != entry:
                    raise ValueError(
                        "This slate already has a different reserved window"
                    )
                continue
            # A whole-slate capture owns its window; single-game captures may overlap.
            if any(
                entry["start"] < row["end"]
                and row["start"] < entry["end"]
                and not ("game_id" in entry and "game_id" in row)
                for row in planned.values()
            ):
                raise ValueError("This capture window overlaps a reserved slate")
            planned[recording] = entry
        if planned == state.get("slates", {}) and state:
            return state
        gross = sum(
            (Decimal(row["gross_usd"]) for row in planned.values()),
            SHARED_OVERHEAD_USD,
        )
        if gross > 20:
            raise ValueError("The postseason schedule exceeds the $20 gross allowance")
        result = {"slates": planned, "planned_gross_usd": str(gross)}
        try:
            store.put(key, _json(result), generation)
        except Changed:
            continue
        return result
    raise ValueError("Postseason allowance changed concurrently")


def reserve_plan(store, plan):
    return reserve_plans(store, [plan])


def require_reserved_plan(store, plan):
    state, _ = _read(store, "postseason-allowance.json")
    if state.get("slates", {}).get(plan["recording"], {}).get("sha256") != _sha(
        _json(plan)
    ):
        raise ValueError("This cloud capture has no approved budget reservation")


def dry_run(plan):
    """Gross USD estimate for a bounded us-central1 pilot, before credits."""
    if set(plan) - {"game_id"} != PLAN_FIELDS or not (
        str(plan.get("game_id", "0")).isdecimal()
    ):
        raise ValueError("Invalid capture plan fields")
    recording_id(plan["recording"])
    slate = date.fromisoformat(plan["slate"])
    start = timestamp(plan["start"], "capture start")
    end = timestamp(plan["end"], "capture end")
    expiry = timestamp(plan["expires_at"], "credit expiry")
    seconds = int((end - start).total_seconds())
    retries = plan["max_retries"]
    allowance = Decimal(str(plan["allowance_usd"]))
    if (
        type(retries) is not int
        or not 0 <= retries <= 1
        or not 60 <= seconds <= 21_600
        or start.date() not in {slate, slate + timedelta(days=1)}
        or end + timedelta(minutes=5) > expiry
        or not allowance.is_finite()
        or not 0 < allowance <= 20
    ):
        raise ValueError(
            "Capture window, expiry, retry count, or allowance exceeds pilot bounds"
        )
    timeout = seconds + 300
    attempts = 1 + retries
    # A retry resumes the same window, so attempts add startup time, not a window.
    compute = Decimal(seconds + 300 * attempts) * USD_PER_SECOND
    total = compute + CAPTURE_OVERHEAD_USD
    if total > allowance:
        raise ValueError("Capture estimate exceeds the configured gross allowance")
    return {
        "recording": plan["recording"],
        "slate": slate.isoformat(),
        "start": start,
        "end": end,
        "expires_at": expiry,
        "scheduled_starts": 1,
        "max_attempts": attempts,
        "timeout_seconds": timeout,
        "cpu": 1,
        "memory_gib": 1,
        "checkpoint_interval_minutes": 15,
        "checkpoint_limit_mib": CHECKPOINT_LIMIT // (1024 * 1024),
        "storage_gib_month_budget": 2,
        "storage_requests_budget": 1000,
        "download_gib_budget": 1,
        "log_gib_budget": "0.1",
        "registry_gib_month_budget": 1,
        "compute_estimate_usd": str(compute),
        "other_cost_budget_usd": str(CAPTURE_OVERHEAD_USD),
        "estimated_gross_usd": str(total),
        "allowance_usd": str(allowance),
    }


class Capture:
    def __init__(self, store, plan, execution, attempt, *, now=utc_now):
        self.store = store
        self.plan = plan
        self.bounds = dry_run(plan)
        self.execution = execution
        self.attempt = attempt
        self.now = now
        self.key = self.bounds["recording"]
        self.prefix = "captures/" + self.key
        self.state_key = self.prefix + "/state.json"
        self.plan_digest = _sha(_json(plan))
        self.state, self.generation = {}, 0

    def stopped(self):
        return self.store.get(self.prefix + "/stop.json") is not None

    def _update(self, **fields):
        state = self.state | fields
        self.generation = self.store.put(self.state_key, _json(state), self.generation)
        self.state = state

    def acquire(self):
        state, generation = _read(self.store, self.state_key)
        retry = bool(
            state
            and state.get("owner") == self.execution
            and state["attempt"] < self.attempt
        )
        finalizing = retry and state.get("finalizing")
        deadline = self.bounds["end"] + timedelta(minutes=5 if finalizing else 0)
        if (
            not self.bounds["start"] <= self.now() < deadline
            or type(self.attempt) is not int
            or not 0 <= self.attempt < self.bounds["max_attempts"]
            or (not finalizing and self.stopped())
        ):
            return False
        if state and state.get("plan_sha256") != self.plan_digest:
            raise ValueError("Cloud capture plan changed for this recording")
        if state.get("sealed") or (state and not retry):
            return False
        self.state, self.generation = state, generation
        try:
            self._update(
                plan_sha256=self.plan_digest,
                owner=self.execution,
                attempt=self.attempt,
                started_at=state.get("started_at") or self.now(),
                status="recording",
            )
        except Changed:
            return False
        return True

    def restore(self, journal):
        checkpoint = self.state.get("checkpoint")
        if checkpoint is None:
            return
        key = self.prefix + "/checkpoints/" + checkpoint["sha256"] + ".sqlite3"
        remote = self.store.get(key)
        if (
            remote is None
            or len(remote[0]) > CHECKPOINT_LIMIT
            or _sha(remote[0]) != checkpoint["sha256"]
        ):
            raise ValueError("Cloud checkpoint checksum mismatch")
        journal.directory.mkdir(parents=True, exist_ok=True)
        journal.path.write_bytes(remote[0])
        with journal._connect() as db:
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Cloud checkpoint SQLite integrity check failed")
        if journal.status()["last_seq"] != checkpoint["last_seq"]:
            raise ValueError("Cloud checkpoint sequence mismatch")

    def checkpoint(self, journal):
        if not journal.path.is_file():
            return
        with TemporaryDirectory() as directory:
            path = Path(directory) / "backup.sqlite3"
            with journal._connect() as source, closing(sqlite3.connect(path)) as target:
                source.backup(target)
                last_seq = target.execute(
                    "SELECT coalesce(max(seq),0) FROM events"
                ).fetchone()[0]
            if path.stat().st_size > CHECKPOINT_LIMIT:
                raise ValueError("Cloud checkpoint exceeds the pilot size limit")
            content = path.read_bytes()
        sha = _sha(content)
        if self.state.get("checkpoint", {}).get("sha256") == sha:
            return
        _immutable(
            self.store, self.prefix + "/checkpoints/" + sha + ".sqlite3", content
        )
        previous = self.state.get("checkpoint", {}).get("sha256")
        self._update(
            checkpoint={"sha256": sha, "last_seq": last_seq},
            latest_receipt=journal.status()["latest_receipt"],
        )
        delete = getattr(self.store, "delete", None)
        if previous and delete is not None:
            # The state now names the newer checkpoint; the old one cannot be restored.
            delete(self.prefix + "/checkpoints/" + previous + ".sqlite3")

    def publish(self, journal):
        manifest = seal(journal.home, self.key)
        snapshot = manifest["snapshot"]
        folder = journal.directory / "snapshots" / snapshot
        prefix = self.prefix + "/snapshots/" + snapshot
        for name in manifest["files"]:
            path = folder / name
            if path.stat().st_size > SEGMENT_LIMIT:
                raise ValueError("Cloud capture segment exceeds the 64 MiB pilot limit")
            _immutable(self.store, prefix + "/" + name, path.read_bytes())
        _immutable(
            self.store,
            prefix + "/manifest.json",
            (folder / "manifest.json").read_bytes(),
        )
        finished = self.now()
        status = journal.status()
        self._update(
            sealed=snapshot,
            status="sealed",
            finished_at=finished,
            resource={
                "bucket": getattr(self.store, "bucket", None),
                "job": os.environ.get("CLOUD_RUN_JOB"),
                "execution": self.execution,
            },
            usage={
                "elapsed_seconds": (
                    finished - timestamp(self.state["started_at"], "started at")
                ).total_seconds(),
                "packets": status["packet_count"],
                "provider_bytes": status["bytes"],
                "provider_issues": status["reason_counts"],
            },
            latest_receipt=status["latest_receipt"],
            last_seq=manifest["last_seq"],
        )
        return snapshot

    def run(self, record):
        if not self.acquire():
            return {"status": "skipped", "recording": self.key}
        with TemporaryDirectory() as directory:
            journal = Journal(directory, self.key)
            self.restore(journal)
            next_checkpoint = self.now() + CHECKPOINT_INTERVAL
            next_stop_check = self.now()
            stopping = False

            def on_cycle():
                nonlocal next_checkpoint, next_stop_check, stopping
                at = self.now()
                if at >= next_stop_check:
                    stopping = self.stopped()
                    next_stop_check = at + timedelta(minutes=1)
                if (
                    journal.path.is_file()
                    and journal.path.stat().st_size >= CHECKPOINT_LIMIT * 3 // 4
                ):
                    self._update(stop_reason="journal size limit")
                    return False
                if at >= next_checkpoint:
                    self.checkpoint(journal)
                    next_checkpoint = at + CHECKPOINT_INTERVAL
                return at < self.bounds["end"] and not stopping

            if not self.state.get("finalizing"):
                if not on_cycle():
                    return {"status": "skipped", "recording": self.key}
                record(journal, on_cycle, lambda: self.checkpoint(journal))
                if not journal.status()["last_seq"]:
                    raise ValueError("Capture ended without any observations")
                self.checkpoint(journal)
                self._update(finalizing=True)
            return {
                "status": "sealed",
                "recording": self.key,
                "snapshot": self.publish(journal),
            }


def stop_capture(store, key):
    key = recording_id(key)
    _immutable(store, f"captures/{key}/stop.json", _json({"stop": True}))


def _sync_status(root, key, state, **fields):
    folder = root / "cloud-captures"
    folder.mkdir(parents=True, exist_ok=True)
    status = {
        "id": key,
        "source": "Cloud capture",
        "status": state.get("status", "waiting"),
        "last_receipt": state.get("latest_receipt"),
        "last_segment": state.get("last_seq"),
        "checked_at": utc_now(),
        **fields,
    }
    with TemporaryDirectory(dir=folder) as directory:
        stage = Path(directory) / "status.json"
        stage.write_bytes(_json(status))
        os.replace(stage, folder / (key + ".json"))
    return status


def import_capture(home, key, store):
    journal = Journal(home, recording_id(key))
    root = journal.home
    prefix = f"captures/{key}"
    state, _ = _read(store, prefix + "/state.json")
    snapshot = state.get("sealed")
    if not snapshot:
        return _sync_status(
            root, key, state, status="waiting for a completed recording"
        )
    if not isinstance(snapshot, str) or not re.fullmatch("[0-9a-f]{64}", snapshot):
        raise ValueError("Invalid cloud snapshot ID")
    try:
        target = journal.directory / "snapshots" / snapshot
        if not target.exists():
            # Validate in a separate home so a failed download never appears in Replay.
            journal.directory.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=root, prefix=".import-") as directory:
                stage = Journal(directory, key).directory / "snapshots" / snapshot
                stage.mkdir(parents=True)
                remote = f"{prefix}/snapshots/{snapshot}"
                stored = store.get(remote + "/manifest.json")
                if not stored:
                    raise ValueError("Missing cloud snapshot manifest")
                manifest = json.loads(stored[0])
                for name, expected in manifest["files"].items():
                    if not re.fullmatch(r"(?:[a-z]+-\d{5}|raw)\.parquet", name):
                        raise ValueError("Invalid cloud segment name")
                    item = store.get(f"{remote}/{name}")
                    if (
                        not item
                        or len(item[0]) > SEGMENT_LIMIT
                        or _sha(item[0]) != expected
                    ):
                        raise ValueError(f"Cloud segment checksum mismatch: {name}")
                    (stage / name).write_bytes(item[0])
                (stage / "manifest.json").write_bytes(stored[0])
                load(directory, key, snapshot)
                target.parent.mkdir(exist_ok=True)
                if target.parent.is_symlink():
                    raise ValueError("Invalid local snapshot folder")
                try:
                    stage.rename(target)
                except OSError:
                    if not target.is_dir():
                        raise
        manifest, _ = load(root, key, snapshot)
        return _sync_status(
            root,
            key,
            state,
            snapshot=snapshot,
            last_segment=manifest["last_seq"],
            synced_at=utc_now(),
        )
    except (OSError, ValueError, KeyError) as error:
        _sync_status(root, key, state, status="import failed", error=str(error))
        raise


def cloud_status(home):
    folder = Path(home) / "cloud-captures"
    return [
        json.loads(path.read_bytes())
        for path in sorted(folder.glob("*.json"))
        if not path.is_symlink()
    ]


def season_key():
    return "season-plan.json"


def due_plans(plans, now, execution):
    """Plans open at now, with any capture this execution already owns first."""
    open_plans = [
        plan
        for plan in plans
        if timestamp(plan["start"], "start") <= now < timestamp(plan["end"], "end")
    ]
    return sorted(open_plans, key=lambda plan: plan.get("_owner") != execution)


def run_season(store, execution, attempt, record, *, now=utc_now):
    """Run the first open, reserved capture this worker can lease."""
    state, _ = _read(store, season_key())
    plans = state.get("plans", [])
    at = now()
    for plan in plans:
        owner, _ = _read(store, f"captures/{plan['recording']}/state.json")
        plan["_owner"] = owner.get("owner")
    for plan in due_plans(plans, at, execution):
        plan = {key: value for key, value in plan.items() if key != "_owner"}
        require_reserved_plan(store, plan)
        result = Capture(store, plan, execution, attempt, now=now).run(
            lambda journal, on_cycle, checkpoint, plan=plan: record(
                plan, journal, on_cycle, checkpoint
            )
        )
        if result["status"] != "skipped":
            return result
    return {"status": "idle", "checked_at": at.isoformat()}


def add_to_season(store, new_plans):
    """Reserve each new plan, then publish the season list with it."""
    reserve_plans(store, new_plans)
    for _ in range(4):
        state, generation = _read(store, season_key())
        known = {plan["recording"] for plan in state.get("plans", [])}
        plans = state.get("plans", []) + [
            json.loads(canonical_json(plan))
            for plan in new_plans
            if plan["recording"] not in known
        ]
        try:
            store.put(season_key(), _json({"plans": plans}), generation)
        except Changed:
            continue
        return plans
    raise ValueError("Season plan changed concurrently")
