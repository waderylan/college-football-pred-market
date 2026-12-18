"""Loopback-only dashboard and serialized local research jobs."""

import argparse
import json
import re
import secrets
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from urllib.parse import parse_qs, urlsplit

from satlab.core import zoo
from satlab.core.store import canonical_json
from satlab.domains.cfb import batch, custom, research
from satlab.domains.cfb.explorer import Explorer
from satlab.domains.cfb.live_dashboard import LiveDashboard
from satlab.domains.cfb.replay import Forecast

STATIC = Path(__file__).parent / "static"
ASSETS = {
    "index.html": "text/html",
    "dashboard.js": "text/javascript",
    "dashboard.css": "text/css",
    "lab.js": "text/javascript",
    "lab.css": "text/css",
    "metadata.js": "text/javascript",
    "recording.js": "text/javascript",
    "replay.js": "text/javascript",
    "paper.js": "text/javascript",
    "experiments.js": "text/javascript",
    "learn.js": "text/javascript",
}


class Jobs:
    def __init__(self, path, trainer):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        self.trainer = trainer
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.lock = Lock()
        self.pending = 0

    def _file(self, key):
        if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{24}", key):
            raise ValueError("Invalid job ID")
        return self.path / (key + ".json")

    def _save(self, job):
        path = self._file(job["id"])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(canonical_json(job), encoding="utf8")
        tmp.replace(path)

    def submit(self, spec):
        spec = custom.validate(spec)
        job = {
            "id": secrets.token_hex(12),
            "status": "queued",
            "created_at": datetime.now(UTC).isoformat(),
            "spec": spec,
        }
        with self.lock:
            if self.pending >= 4:
                raise ValueError("Training queue is full")
            self._save(job)
            self.pending += 1
            self.worker.submit(self._train, job.copy())
        return job

    def _train(self, job):
        try:
            job["status"] = "running"
            self._save(job)
            folder = self.path / job["id"]
            folder.mkdir()
            result = self.trainer(job["spec"], folder)
            zoo.verify(folder)
            job.update(status="completed", result=result)
            self._save(job)
        except Exception as exc:  # noqa: BLE001 - worker must persist failures for the client
            job.pop("result", None)
            job.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:240]}")
            self._save(job)
        finally:
            with self.lock:
                self.pending -= 1

    def get(self, key):
        path = self._file(key)
        if not path.is_file():
            raise ValueError("Unknown job")
        return json.loads(path.read_bytes())

    def history(self):
        rows = []
        for path in self.path.glob("*.json"):
            job = self.get(path.stem)
            job.pop("result", None)
            rows.append(job)
        return sorted(rows, key=lambda row: row["created_at"], reverse=True)


class LocalZoo:
    """Publish immutable, independently loadable copies of selected local jobs."""

    def __init__(self, root, snapshot):
        self.root = root
        self.snapshot = snapshot
        self.lock = Lock()
        self.custom = root / "custom"
        self.custom.mkdir(parents=True, exist_ok=True)

    def read(self, key):
        if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{24}", key):
            raise ValueError("Invalid local version")
        directory = self.custom / key
        if not directory.is_dir():
            raise ValueError("Unknown local version")
        catalog = zoo.verify(directory)
        if catalog["snapshot"] != self.snapshot or zoo.checksum(
            (directory / "custom.parquet").read_bytes()
        ) != (directory / "predictions.sha256").read_text(encoding="ascii"):
            raise ValueError("Inconsistent saved model data")
        run = next(r for r in catalog["runs"] if r["model"] == "custom")
        return {
            **run,
            "model": "local_" + key,
            "saved_id": key,
            "importance": catalog["importance"],
        }

    def list_runs(self):
        return [
            self.read(p.name)
            for p in sorted(self.custom.iterdir())
            if p.is_dir() and re.fullmatch("[a-f0-9]{24}", p.name)
        ]

    def save(self, jobs, key):
        job = jobs.get(key)
        if job["status"] != "completed":
            raise ValueError("Only completed models can be saved")
        source = jobs.path / key
        dest = self.custom / key
        with self.lock:
            if not dest.exists():
                with TemporaryDirectory(dir=self.custom) as tmp:
                    stage = Path(tmp) / "version"
                    stage.mkdir()
                    for name in ("catalog.js", "models.zip", "custom.parquet"):
                        shutil.copyfile(source / name, stage / name)
                    catalog = zoo.verify(stage)
                    if (
                        catalog["snapshot"] != self.snapshot
                        or catalog["spec"] != job["spec"]
                    ):
                        raise ValueError("Job does not match the local zoo")
                    (stage / "predictions.sha256").write_text(
                        zoo.checksum((stage / "custom.parquet").read_bytes()),
                        encoding="ascii",
                    )
                    stage.rename(dest)
            return {"run": self.read(key), "path": dest.as_posix()}

    def export(self, csv):
        if not isinstance(csv, str) or not csv.strip():
            raise ValueError("Missing CSV data")
        folder = self.root / "exports"
        folder.mkdir(exist_ok=True)
        path = folder / ("scores-" + secrets.token_hex(8) + ".csv")
        with path.open("xb") as handle:
            handle.write(csv.encode("utf8"))
        return {"path": path.as_posix()}


class Lab:
    def __init__(self, base, output, record_config=None):
        self.output = output
        self.recordings = Recordings(base, config=record_config)
        self.catalog = zoo.verify(output / "zoo")
        batch.verify_inputs(output, self.catalog)
        tables = research.verified_tables(base)
        if tables.parent.name != self.catalog["snapshot"]:
            raise ValueError(
                "Catalog and football data versions differ. Rebuild the batch."
            )
        self.explorer = Explorer(tables, base / "data", output)
        self.live = LiveDashboard(base, output, tables)
        self.token = secrets.token_hex(24)
        self.saved = LocalZoo(output / "zoo", self.catalog["snapshot"])
        self.jobs = Jobs(
            output / "jobs", lambda spec, dest: self._train(tables, spec, dest)
        )
        for job in self.jobs.history():
            if job["status"] in ("queued", "running"):
                self.jobs._save(
                    {
                        **job,
                        "status": "failed",
                        "error": "Interrupted before server restart",
                    }
                )

    def _train(self, tables, spec, dest):
        batch.verify_inputs(self.output, self.catalog)
        return custom.train(self.output, tables, spec, dest)

    def _forecast(self, season, params):
        fields = ("task", "model", "pool")
        if "saved" in params:
            run = self.saved.read(params["saved"])
            if run["season"] != season or any(k in params for k in (*fields, "job")):
                raise ValueError("Unavailable saved version for this season")
            return Forecast(
                self.saved.custom / run["saved_id"] / "custom.parquet",
                run["name"],
                run["task"],
            )
        if "job" in params:
            job = self.jobs.get(params["job"])
            spec = job["spec"]
            if (
                job["status"] != "completed"
                or spec["season"] != season
                or any(k in params for k in fields)
            ):
                raise ValueError("Unavailable model for this season")
            return Forecast(
                self.jobs.path / job["id"] / "custom.parquet",
                spec["name"],
                spec["task"],
            )
        if not any(k in params for k in fields):
            return None
        for run in self.catalog["runs"]:
            if run["season"] == season and all(run[k] == params.get(k) for k in fields):
                folder = (
                    self.output
                    / "predictions"
                    / run["task"]
                    / str(season)
                    / run["pool"]
                )
                return Forecast(folder / run["predictions"], run["model"], run["task"])
        raise ValueError("Unknown model or holdout")

    def query(self, path, params):
        def number(key, required=False):
            if required or params.get(key):
                return int(params[key])
            return None

        if path == "/api/meta":
            return {
                "teams": self.explorer.teams(),
                "seasons": list(range(2004, 2027)),
                "holdouts": sorted((*research.EVALUATION, research.STRESS)),
                "tasks": custom.options(),
                "token": self.token,
                "jobs": self.jobs.history(),
                "saved": self.saved.list_runs(),
            }
        if path == "/api/batch2":
            folder = self.recordings.base / "batch2/zoo"
            if not (folder / "catalog.js").is_file():
                return {"runs": [], "summary": []}
            return zoo.read_catalog(folder)
        if path == "/api/learn":
            from satlab.domains.cfb.learn import lessons

            return lessons(self.recordings.base)
        if path == "/api/batch2/game":
            from satlab.domains.cfb.batch2 import game_predictions

            return game_predictions(
                self.recordings.base, params["run"], number("game_id", True)
            )
        if path == "/api/job":
            return self.jobs.get(params["id"])
        if path == "/api/profile":
            return self.explorer.profile(
                params["task"], params["feature"], number("season"), number("team")
            )
        if path == "/api/games":
            season = number("season", True)
            forecast = self._forecast(season, params)
            games = self.explorer.games(season, number("team"))
            return forecast.games(games) if forecast else games
        if path == "/api/plays":
            record = self.explorer.record(number("game_id", True))
            return self.explorer.plays(
                record, self._forecast(record["season"], params), self.saved.list_runs()
            )
        if path == "/api/game":
            return self.explorer.game(number("game_id", True))
        raise KeyError(path)


class Recordings:
    def __init__(self, base, *, config=None, demo=False):
        self.base = Path(base)
        self.config = config
        self.demo = demo
        self.lock = Lock()
        self.worker = None
        self.failure = None

    def start(self):
        from satlab.core.contracts import ContractError
        from satlab.core.recording import Settings, listings, offline

        with self.lock:
            if self.worker is not None or any(
                s["running"] for s in listings(self.base)
            ):
                raise ValueError("A recorder is already running")
            self.failure = None
            if self.demo:
                from time import sleep

                from satlab.domains.cfb.recording_demo import demo

                key = "dashboard-demo-" + secrets.token_hex(4)

                def run():
                    try:
                        demo(self.base, key, hold=True, wait=sleep)
                    except (ContractError, ValueError, OSError) as exc:
                        self.failure = getattr(exc, "code", type(exc).__name__)
                    finally:
                        with self.lock:
                            self.worker = None

                self.worker = Thread(target=run, daemon=True)
                self.worker.start()
            else:
                import os
                from zoneinfo import ZoneInfo

                if self.config is None:
                    raise ValueError(
                        "Start the dashboard with --record-config to record"
                    )
                if offline():
                    raise ValueError("External recording is disabled in offline mode")
                settings = Settings.load(self.config)
                if not settings.espn_permission.strip():
                    raise ValueError(
                        "Record ESPN source permission in the capture config first"
                    )
                slate = datetime.now(ZoneInfo(settings.timezone)).date().isoformat()
                key = slate
                logs = self.base / "recording_logs"
                logs.mkdir(parents=True, exist_ok=True)
                with (logs / (key + ".log")).open("ab") as log:
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "satlab.cli",
                            "record",
                            "start",
                            "--id",
                            key,
                            "--date",
                            slate,
                            "--config",
                            str(self.config.resolve()),
                        ],
                        env=os.environ | {"SATLAB_HOME": str(self.base.resolve())},
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        creationflags=subprocess.CREATE_NO_WINDOW
                        if os.name == "nt"
                        else 0,
                        start_new_session=os.name != "nt",
                    )
                self.worker = process

                def reap():
                    status = process.wait()
                    with self.lock:
                        if status:
                            self.failure = "recorder_exit_" + str(status)
                        self.worker = None

                Thread(target=reap, daemon=True).start()
            return {"id": key}

    def status(self):
        from satlab.core.cloud_capture import cloud_status
        from satlab.core.recording import listings

        return {
            "sessions": listings(self.base)[-30:],
            "enabled": self.demo or self.config is not None,
            "demo": self.demo,
            "failure": self.failure,
            "cloud": cloud_status(self.base)[-30:],
        }

    def stop(self, key):
        from satlab.core.journal import Journal
        from satlab.core.recording import recording_id

        return Journal(self.base, recording_id(key)).request_stop()


class DemoLab:
    def __init__(self, base):
        self.output = None
        self.token = secrets.token_hex(24)
        self.recordings = Recordings(base, demo=True)
        self.live = LiveDashboard(base, demo=True)

    def query(self, path, params):
        if path == "/api/meta":
            return {
                "teams": [],
                "seasons": [],
                "holdouts": [],
                "tasks": {},
                "token": self.token,
                "jobs": [],
                "saved": [],
                "demo": True,
            }
        if path == "/api/learn":
            from satlab.domains.cfb.learn import lessons

            return lessons(self.recordings.base)
        raise ValueError("Historical games and model tools require the local archive")


def serve(lab, port):
    from satlab.domains.cfb.paper_jobs import PaperJobs

    paper = PaperJobs(lab.recordings.base) if hasattr(lab, "recordings") else None

    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def _reject(self, message):
            # Drain a small request before the HTTP/1.0 connection closes.
            # Windows can reset a socket with unread input and discard the 403.
            if self.command == "POST":
                length = self.headers.get("Content-Length", "")
                if length.isascii() and length.isdecimal() and len(length) <= 7:
                    size = int(length)
                    if 0 < size <= 16384:
                        self.rfile.read(size)
            self._json({"error": message}, 403)

        def _send(self, data, kind="application/json", status=200):
            self.send_response(status)
            self.send_header(
                "Content-Type",
                kind + "; charset=utf-8",
            )
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def _json(self, value, status=200):
            self._send(canonical_json(value).encode(), status=status)

        def _request(self):
            host = f"127.0.0.1:{self.server.server_port}"
            origin = self.headers.get("Origin")
            if self.headers.get("Host") != host or origin not in (
                None,
                "http://" + host,
            ):
                return self._reject("Use the dashboard's loopback address")
            url = urlsplit(self.path)
            path = url.path
            params = {
                k: v[0] for k, v in parse_qs(url.query, max_num_fields=10).items()
            }
            if self.command == "POST":
                if path not in (
                    "/api/train",
                    "/api/save",
                    "/api/export",
                    "/api/recordings/start",
                    "/api/recordings/stop",
                    "/api/paper/start",
                    "/api/paper/stop",
                    "/api/paper/experiment/preview",
                    "/api/paper/experiment/start",
                ) or not secrets.compare_digest(
                    self.headers.get("X-Lab-Token", ""), lab.token
                ):
                    return self._reject("Refresh the dashboard and try again")
                size = int(self.headers.get("Content-Length", "0"))
                if (
                    self.headers.get_content_type() != "application/json"
                    or not 0 < size <= (1048576 if path == "/api/export" else 16384)
                ):
                    raise ValueError("Expected a small JSON model specification")
                spec = json.loads(self.rfile.read(size))
                if not isinstance(spec, dict):
                    raise ValueError("Invalid model specification")
                if path == "/api/paper/start":
                    return self._json(paper.start(spec), 202)
                if path == "/api/paper/stop" and spec.keys() == {"job"}:
                    return self._json(paper.stop(spec["job"]))
                if path == "/api/paper/experiment/preview":
                    from satlab.domains.cfb.paper_experiment import inspect

                    return self._json(inspect(lab.recordings.base, spec))
                if path == "/api/paper/experiment/start":
                    return self._json(paper.start_experiment(spec), 202)
                if path.startswith("/api/paper/"):
                    raise ValueError("Invalid simulation command")
                if path == "/api/recordings/start" and not spec:
                    return self._json(lab.recordings.start(), 202)
                if path == "/api/recordings/stop" and spec.keys() == {"id"}:
                    return self._json(lab.recordings.stop(spec["id"]))
                if path.startswith("/api/recordings/"):
                    raise ValueError("Invalid recorder command")
                if isinstance(lab, DemoLab):
                    raise ValueError("Training requires the local archive")
                if path == "/api/save":
                    return self._json(lab.saved.save(lab.jobs, spec["id"]))
                if path == "/api/export":
                    return self._json(lab.saved.export(spec["csv"]))
                return self._json(lab.jobs.submit(spec), 202)
            if path == "/catalog.js":
                if lab.output is None:
                    return self._send(b"window.ZOO = null;", "text/javascript")
                return self._send(
                    (lab.output / "zoo" / "catalog.js").read_bytes(), "text/javascript"
                )
            if path == "/api/recordings":
                return self._json(lab.recordings.status())
            if path == "/api/paper/models":
                return self._json(paper.models(params["recording"], params["snapshot"]))
            if path == "/api/paper/status":
                return self._json(paper.status(params["job"]))
            if path == "/api/paper/experiments":
                from satlab.domains.cfb.paper_experiment import comparison_history

                return self._json(comparison_history(lab.recordings.base))
            if path == "/api/paper/experiment":
                from satlab.domains.cfb.paper_experiment import saved_comparison

                return self._json(saved_comparison(lab.recordings.base, params["id"]))
            if path == "/api/paper/account":
                from satlab.markets.ledger import Ledger

                through = int(params["through"]) if "through" in params else None
                return self._json(
                    Ledger(lab.recordings.base, params["account"]).report(
                        through, game=params.get("game")
                    )
                )
            if path == "/api/paper/proof":
                from satlab.core.sealing import load

                _, data = load(
                    lab.recordings.base, params["recording"], params["snapshot"]
                )
                seq = int(params["seq"])
                row = next(
                    (event for event in data["events"] if event["seq"] == seq), None
                )
                if row is None:
                    raise KeyError("Unknown sealed observation")
                return self._json(row)
            if path.startswith("/api/replay/"):
                from satlab.domains.cfb.replay_dashboard import (
                    FootballReplay,
                    recordings,
                )

                home = lab.recordings.base
                if path == "/api/replay/recordings":
                    return self._json({"recordings": recordings(home)})
                playback = FootballReplay(
                    home, params["recording"], params["snapshot"], lab.live
                )
                if path == "/api/replay/games":
                    return self._json({"games": playback.games()})
                if path == "/api/replay/frames":
                    return self._json({"frames": playback.frames(params["game"])})
                if path == "/api/replay/view":
                    return self._json(
                        playback.view(
                            params["game"],
                            int(params["seq"]),
                            mode=params.get("mode", "recorded"),
                            model=params.get("model") or None,
                            at=params.get("at"),
                        )
                    )
                raise KeyError(path)
            if path == "/api/live/games":
                return self._json(lab.live.games())
            if path == "/api/live/game":
                return self._json(
                    lab.live.detail(
                        params["recording"],
                        params["game"],
                        model_id=params.get("model"),
                        after=int(params["after"]) if params.get("after") else None,
                    )
                )
            asset = path.removeprefix("/") or "index.html"
            if asset in ASSETS:
                return self._send((STATIC / asset).read_bytes(), ASSETS[asset])
            self._json(lab.query(path, params))

        def do_GET(self):
            try:
                self._request()
            except KeyError:
                self._json({"error": "Unknown route or missing parameter"}, 404)
            except (ValueError, TypeError, OverflowError) as exc:
                self._json({"error": str(exc)[:240]}, HTTPStatus.BAD_REQUEST)
            except (
                BrokenPipeError,
                ConnectionResetError,
                ConnectionAbortedError,
                TimeoutError,
            ):
                pass
            except Exception:
                self._json({"error": "Query failed. Check local data integrity."}, 500)
                raise

        do_POST = do_GET

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(".local"))
    parser.add_argument("--output", type=Path, default=Path(".local/batch1"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--record-config", type=Path)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    app = (
        DemoLab(args.base)
        if args.demo
        else Lab(args.base, args.output, args.record_config)
    )
    server = serve(app, args.port)
    print(f"Saturday Labs http://127.0.0.1:{server.server_port}/", flush=True)
    with server:
        server.serve_forever()


if __name__ == "__main__":
    main()
