"""Local, bounded worker for sealed paper replays."""

from datetime import timedelta
from threading import Event, Lock, Thread
from uuid import uuid4

from satlab.core.sealing import load
from satlab.core.store import timestamp
from satlab.domains.cfb.paper_replay import config_spec, model_cards, run


class PaperJobs:
    def __init__(self, home):
        self.home = home
        self.lock = Lock()
        self.jobs = {}

    def models(self, recording, snapshot):
        manifest, data = load(self.home, recording, snapshot)
        games = {}
        for event in data["events"]:
            if (
                event["kind"] in ("game", "game_state")
                and not event["tombstone"]
                and event["payload"].get("kickoff")
            ):
                games.setdefault(
                    event["game_id"],
                    timestamp(event["payload"]["kickoff"], "kickoff").date(),
                )
        return {
            "models": model_cards(data),
            "provenance": manifest["provenance"],
            "games": len(games),
            "test_start": min(games.values()).isoformat() if games else None,
            "test_end": (max(games.values()) + timedelta(days=1)).isoformat()
            if games
            else None,
        }

    def start(self, spec):
        if set(spec) != {"recording", "snapshot", "config"}:
            raise ValueError("Select a sealed recording and simulation settings")
        pins = config_spec(spec["config"])
        return self._queue(self._work, spec, pins)

    def start_experiment(self, spec):
        return self._queue(self._experiment, spec, None)

    def _queue(self, worker, spec, pins):
        cancel = Event()
        key = uuid4().hex
        with self.lock:
            if any(row["status"] == "running" for row, _ in self.jobs.values()):
                raise ValueError("A simulation is already running")
            if len(self.jobs) >= 64:
                del self.jobs[next(iter(self.jobs))]
            self.jobs[key] = (
                {"status": "running", "pins": pins, "simulated": True},
                cancel,
            )
        Thread(target=worker, args=(key, spec, pins, cancel), daemon=True).start()
        return {"job": key}

    def _experiment(self, key, spec, _pins, cancel):
        import duckdb

        from satlab.domains.cfb.paper_experiment import experiment

        try:
            result = experiment(self.home, spec, cancel=cancel, paced=True)
            status = {"status": result["status"], "result": result}
        except (OSError, ValueError, KeyError, duckdb.Error) as error:
            status = {"status": "failed", "error": str(error)}
        with self.lock:
            self.jobs[key][0].update(status)

    def _work(self, key, spec, pins, cancel):
        try:
            result = run(
                self.home,
                spec["recording"],
                spec["snapshot"],
                pins,
                cancel=cancel,
                paced=True,
                account_id=key,
            )
            status = {
                "status": "stopped" if result["cancelled"] else "complete",
                "result": result,
            }
        except (ValueError, KeyError, OSError) as error:
            status = {"status": "failed", "error": str(error)}
        with self.lock:
            self.jobs[key][0].update(status)

    def status(self, key):
        with self.lock:
            return dict(self.jobs[key][0])

    def stop(self, key):
        with self.lock:
            row, cancel = self.jobs[key]
            if row["status"] == "running":
                cancel.set()
            return dict(row)
