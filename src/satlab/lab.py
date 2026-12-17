"""Loopback-only dashboard and serialized local research jobs."""

import argparse
import json
import re
import secrets
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from satlab.core import zoo
from satlab.core.store import canonical_json
from satlab.domains.cfb import batch, custom, research
from satlab.domains.cfb.explorer import Explorer
from satlab.domains.cfb.replay import Forecast

STATIC = Path(__file__).parent / "static"
ASSETS = {
    "index.html": "text/html",
    "dashboard.js": "text/javascript",
    "dashboard.css": "text/css",
    "lab.js": "text/javascript",
    "lab.css": "text/css",
    "metadata.js": "text/javascript",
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
    def __init__(self, base, output):
        self.output = output
        self.catalog = zoo.verify(output / "zoo")
        batch.verify_inputs(output, self.catalog)
        tables = research.verified_tables(base)
        if tables.parent.name != self.catalog["snapshot"]:
            raise ValueError(
                "Catalog and football data versions differ. Rebuild the batch."
            )
        self.explorer = Explorer(tables, base / "data", output)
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


def serve(lab, port):
    class Handler(BaseHTTPRequestHandler):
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
                return self._json(
                    {"error": "Use the dashboard's loopback address"}, 403
                )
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
                ) or not secrets.compare_digest(
                    self.headers.get("X-Lab-Token", ""), lab.token
                ):
                    return self._json(
                        {"error": "Refresh the dashboard and try again"}, 403
                    )
                size = int(self.headers.get("Content-Length", "0"))
                if (
                    self.headers.get_content_type() != "application/json"
                    or not 0 < size <= (1048576 if path == "/api/export" else 16384)
                ):
                    raise ValueError("Expected a small JSON model specification")
                spec = json.loads(self.rfile.read(size))
                if not isinstance(spec, dict):
                    raise ValueError("Invalid model specification")
                if path == "/api/save":
                    return self._json(lab.saved.save(lab.jobs, spec["id"]))
                if path == "/api/export":
                    return self._json(lab.saved.export(spec["csv"]))
                return self._json(lab.jobs.submit(spec), 202)
            if path == "/catalog.js":
                return self._send(
                    (lab.output / "zoo" / "catalog.js").read_bytes(), "text/javascript"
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
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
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
    args = parser.parse_args()
    server = serve(Lab(args.base, args.output), args.port)
    print(f"Saturday Labs http://127.0.0.1:{server.server_port}/", flush=True)
    with server:
        server.serve_forever()


if __name__ == "__main__":
    main()
